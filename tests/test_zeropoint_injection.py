"""Injection/recovery validation of the zeropoint calibration chain.

The adversarial review's central demand, applied to calibration: generate
calibrators with known truth, run the fit, and measure (a) bias of the
recovered zeropoint and (b) coverage of the reported error bar - the
fraction of trials where |ZP_true - ZP_fit| < ZP_err, which for a
correctly calibrated 1-sigma error must be near 68%.

These tests drive _odr_slope1_fit (the deterministic central estimator)
and the full fit_zeropoint path on synthetic data.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autophot.calibration.zeropoint import Zeropoint


def _make_zp_instance():
    return Zeropoint({"imageFilter": "g", "zeropoint": {}})


def _simulate_calibrators(
    rng,
    n=30,
    zp_true=25.0,
    snr_range=(5.0, 100.0),
    catmag_err=0.01,
    contamination_frac=0.0,
    contamination_offset=0.5,
):
    """Simulate a calibrator sample in flux space with selection.

    Returns x, y, x_err, y_err arrays (instrumental mag, catalog mag and
    symmetric-errors) for the SURVIVING calibrators after the flux>0
    truncation the pipeline applies, plus the number lost to truncation.
    """
    cat_mag = rng.uniform(15.0, 19.0, n)
    # True flux in instrumental system: inst_mag = cat_mag - zp_true
    inst_true = cat_mag - zp_true
    flux_true = 10 ** (-0.4 * inst_true)
    snr = rng.uniform(*snr_range, n)
    flux_err = flux_true / snr
    flux_obs = flux_true + rng.normal(0.0, 1.0, n) * flux_err
    # The pipeline truncates non-positive measured flux
    survive = flux_obs > 0
    n_lost = int((~survive).sum())
    flux_obs = flux_obs[survive]
    flux_err = flux_err[survive]
    cat_mag = cat_mag[survive]
    inst_mag = -2.5 * np.log10(flux_obs)
    inst_mag_err = 1.0857 * flux_err / flux_obs
    x = inst_mag
    y = cat_mag
    x_err = inst_mag_err
    y_err = np.full_like(x, catmag_err)
    # Contamination: variables/artifacts offset in delta_mag
    if contamination_frac > 0:
        ncont = int(len(x) * contamination_frac)
        if ncont > 0:
            idx = rng.choice(len(x), ncont, replace=False)
            y[idx] += rng.choice([-1, 1], ncont) * contamination_offset
    return x, y, x_err, y_err, n_lost


def _run_trials(n_trials, seed0, **sim_kwargs):
    zp = _make_zp_instance()
    zps, errs, biases = [], [], []
    for t in range(n_trials):
        rng = np.random.default_rng(seed0 + t)
        x, y, xe, ye, _lost = _simulate_calibrators(rng, **sim_kwargs)
        z, ze, mask = zp._odr_slope1_fit(x, y, xe, ye)
        zps.append(z)
        errs.append(ze)
        biases.append(z - sim_kwargs.get("zp_true", 25.0))
    return np.asarray(zps), np.asarray(errs), np.asarray(biases)


class TestZPHighSNRRecovery:
    """Baseline: high-S/N calibrators, no contamination.  Bias must be
    negligible and the error bar must cover truth at ~the 1-sigma rate."""

    def test_bias_and_coverage(self):
        zps, errs, biases = _run_trials(
            200, 1000, n=30, snr_range=(20.0, 100.0)
        )
        med_bias = float(np.median(biases))
        assert abs(med_bias) < 0.005, f"median ZP bias {med_bias:+.4f} mag"
        # Coverage of the 1-sigma error bar: correctly calibrated errors
        # cover truth ~68% of the time.  Wide tolerance for finite trials
        # (binomial sigma ~3.3% at 200 trials) - but a pinned or broken
        # error model misses this range by a lot.
        cov = float(np.mean(np.abs(biases) < errs))
        assert 0.55 < cov < 0.85, f"1-sigma coverage {cov:.2f}"


class TestZPLowSNRSelectionBias:
    """The review's selection-bias claim, confirmed by measurement:
    calibrators near the detection floor enter preferentially on positive
    noise fluctuations, so their measured flux is biased high, so the
    recovered ZP is biased.  Measured dose response (this harness,
    150 trials/point): +0.093 mag at S/N 2-5, +0.026 at 5-8, +0.009 at
    8-12, +0.004 at 10-20, ~0 at 20+.  These tests pin that evidence -
    they document the uncorrected bias magnitude and verify the S/N floor
    that removes it."""

    def test_unfloored_bias_is_large_at_low_snr(self):
        """Without the floor, driving the estimator directly on S/N 2-5
        calibrators must reproduce the measured bias - the evidence that
        justifies the floor.  If this ever passes trivially the simulation
        no longer captures the selection effect."""
        zps, errs, biases = _run_trials(
            150, 2000, n=30, snr_range=(2.0, 5.0)
        )
        med_bias = float(np.median(biases))
        assert med_bias > 0.05, (
            f"expected positive-flux selection bias at S/N 2-5 not seen "
            f"(measured {med_bias:+.4f} mag) - is the harness still "
            "simulating truncation correctly?"
        )

    def test_floor_removes_bias_in_vmask(self):
        """End-to-end through _finite_vmask: calibrators below the floor
        must be excluded, and the surviving fit must be unbiased."""
        import pandas as pd
        zp = Zeropoint(
            {"imageFilter": "g", "zeropoint": {"min_calibrator_snr": 10.0}}
        )
        biases = []
        for t in range(100):
            rng = np.random.default_rng(6000 + t)
            n = 60  # extra calibrators so enough survive the floor
            cat_mag = rng.uniform(15.0, 19.0, n)
            inst_true = cat_mag - 25.0
            flux_true = 10 ** (-0.4 * inst_true)
            snr = rng.uniform(2.0, 40.0, n)  # mix spanning the floor
            flux_err = flux_true / snr
            flux_obs = flux_true + rng.normal(0, 1, n) * flux_err
            pos = flux_obs > 0
            cat = pd.DataFrame(
                {
                    "flux_AP": flux_obs[pos],
                    "flux_AP_err": flux_err[pos],
                    "flux_PSF": np.full(pos.sum(), np.nan),
                    "flux_PSF_err": np.full(pos.sum(), np.nan),
                    "g": cat_mag[pos],
                    "g_err": np.full(pos.sum(), 0.01),
                }
            )
            pack = zp._finite_vmask(cat, "AP", "g")
            if pack is None:
                continue
            flux, fe, cm, ce, vm = pack
            # every survivor must pass the floor
            assert np.all(flux / fe >= 10.0 - 1e-9)
            inst = -2.5 * np.log10(flux)
            inst_err = 1.0857 * fe / flux
            z, ze, mask = zp._odr_slope1_fit(inst, cm, inst_err, ce)
            biases.append(z - 25.0)
        med_bias = float(np.median(biases))
        assert abs(med_bias) < 0.01, (
            f"ZP bias with S/N floor 10 applied: {med_bias:+.4f} mag - "
            "the floor is not removing the selection bias"
        )


class TestZPContaminationRejection:
    """20% of calibrators offset by 0.5 mag (variables, mismatches): the
    mode-seeded clipping must reject them and recover truth."""

    def test_contaminated_recovery(self):
        zps, errs, biases = _run_trials(
            200, 3000, n=30, snr_range=(20.0, 100.0),
            contamination_frac=0.2, contamination_offset=0.5,
        )
        med_bias = float(np.median(biases))
        assert abs(med_bias) < 0.02, (
            f"median ZP bias with 20% contamination: {med_bias:+.4f} mag"
        )


class TestZPErrorHonesty:
    """The chi2 inflation circularity: with HONEST per-source errors the
    coverage must be ~68%; with 2x UNDERESTIMATED input errors the
    machinery must detect the misestimate through coverage, not merely
    through the self-consistently floored chi2."""

    def test_coverage_with_underestimated_errors(self):
        """Input errors claimed 2x too small: a correct error-inflation
        mechanism widens zp_err and coverage stays reasonable; a circular
        one cannot."""
        zp = _make_zp_instance()
        covers = []
        for t in range(200):
            rng = np.random.default_rng(4000 + t)
            x, y, xe, ye, _ = _simulate_calibrators(
                rng, n=30, snr_range=(20.0, 100.0)
            )
            # Lie about the errors: claim half the true uncertainty
            z, ze, mask = zp._odr_slope1_fit(x, y, xe * 0.5, ye * 0.5)
            covers.append(abs(z - 25.0) < ze)
        cov = float(np.mean(covers))
        # Perfect inflation keeps coverage near 68%; the concern is if
        # coverage collapses far below (errors not inflated enough)
        assert cov > 0.5, (
            f"coverage with 2x underestimated input errors: {cov:.2f} - "
            "error inflation is not correcting miscalibrated inputs"
        )
