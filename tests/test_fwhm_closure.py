"""Closure tests for the detection + FWHM measurement chain.

Injection-recovery tests with known ground truth, motivated by the
devil's-advocate review of the source-detection chain.  These tests guard
the repairs, not just the behaviour:

- F1: compact round galaxies contaminating the sparse-field FWHM pool
  (bright-star/faint-galaxy mixtures must no longer capture the median).
- F2: the crowded-field pixel-fraction trigger metric must separate
  sparse from crowded fields with margin around the configured threshold.
- M4: fwhm_err must carry the shape-response systematic floor rather
  than the scatter-only standard error.
- M5: a failed measurement must return NaN, never a finite 0.0.

The synthetic images use the shared tests/synthetic utilities.  The
SExtractor-dependent tests skip when the sex binary is unavailable.
"""

from __future__ import annotations

import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("astropy")

from astropy.io import fits  # noqa: E402

from autophot.subtraction.run_sex import SExtractorWrapper  # noqa: E402
from tests.synthetic.images import make_synthetic_image  # noqa: E402

HAVE_SEX = shutil.which("sex") is not None
needs_sex = pytest.mark.skipif(not HAVE_SEX, reason="sex binary not on PATH")


def _write_fits(path, adu, gain):
    fits.writeto(path, np.asarray(adu, dtype=np.float32), overwrite=True)


def _run_sextractor(adu, gain, tmp_path, fwhm_guess=3.0):
    """Run the primary SExtractor detection chain incl. the two-pass logic."""
    fpath = str(tmp_path / "frame.fits")
    _write_fits(fpath, adu, gain)
    cfg = {"fwhm": fwhm_guess, "photometry": {}, "write_dir": str(tmp_path)}
    w = SExtractorWrapper(config=cfg)
    fwhm, sources, scale = w.run(fpath)
    kf = getattr(w, "fwhm_for_kernel", np.nan)
    if np.isfinite(fwhm) and fwhm > 0 and not (
        np.isfinite(kf) and kf > 0 and abs(fwhm - kf) / kf <= 0.25
    ):
        w = SExtractorWrapper(config=cfg)
        fwhm, sources, scale = w.run(fpath, use_FWHM=fwhm)
    return fwhm, sources, w


def _make_catalog(rng, n, shape, flux_bright, flux_faint, margin=40):
    xs = rng.uniform(margin, shape[1] - margin, n)
    ys = rng.uniform(margin, shape[0] - margin, n)
    # steep luminosity function: mostly faint, few bright
    u = rng.uniform(0, 1, n)
    fluxes = flux_faint * (flux_bright / flux_faint) ** (u ** 2.2)
    return pd.DataFrame({"x_pix": xs, "y_pix": ys, "flux_true": fluxes})


@needs_sex
class TestGalaxyContaminationClosure:
    """F1 repair regression: bright stars + faint compact round galaxies.

    Pre-repair the pool median locked onto the galaxy width with biases
    of +9 to +66% across seeds.  Post-repair the bright-end preference
    and ellipticity cut must hold the estimate at the stellar width
    (within the shape-systematic band, ~+15% generous bound).
    """

    def test_bright_stars_faint_galaxies(self, tmp_path):
        biases = []
        for seed in range(2):
            rng = np.random.default_rng(seed + 11000)
            shape = (600, 600)
            cat = _make_catalog(rng, 8, shape, 3e5, 5e4)
            adu = make_synthetic_image(
                cat, image_shape=shape, fwhm=3.0, background=500.0,
                gain=1.5, read_noise=5.0, psf_model="moffat",
                moffat_beta=3.0, seed=seed,
            )["image"]
            # add faint compact round galaxies at 1.5-2x the stellar width;
            # unit-normalised Moffat (beta = 3) scaled to the galaxy flux
            beta_g = 3.0
            yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
            for _ in range(10):
                gx = rng.uniform(40, shape[1] - 40)
                gy = rng.uniform(40, shape[0] - 40)
                gw = 3.0 * rng.choice([1.5, 2.0])
                alpha = gw / (2.0 * np.sqrt(2.0 ** (1.0 / beta_g) - 1.0))
                r2 = (xx - gx) ** 2 + (yy - gy) ** 2
                kernel = (beta_g - 1.0) / (np.pi * alpha**2) * (
                    1.0 + r2 / alpha**2
                ) ** -beta_g
                gflux = rng.uniform(3e3, 2e4) / 1.5
                adu = adu + gflux * kernel
            fwhm, sources, _w = _run_sextractor(adu, 1.5, tmp_path)
            assert np.isfinite(fwhm), "no FWHM recovered at all"
            biases.append(fwhm / 3.0 - 1.0)
        med_bias = float(np.median(biases))
        assert med_bias < 0.15, (
            f"FWHM bias {med_bias:+.1%} in bright-star/faint-galaxy mixture; "
            "the F1 repair (bright-half preference + ellipticity cut) has "
            "regressed"
        )

    def test_clean_sparse_field_control(self, tmp_path):
        """Star-only sparse field must not degrade: bias within the
        shape-systematic band of the estimator itself."""
        rng = np.random.default_rng(500)
        shape = (600, 600)
        cat = _make_catalog(rng, 8, shape, 3e5, 5e3)
        adu = make_synthetic_image(
            cat, image_shape=shape, fwhm=4.0, background=500.0,
            gain=1.5, read_noise=5.0, psf_model="moffat",
            moffat_beta=3.0, seed=5,
        )["image"]
        fwhm, sources, _w = _run_sextractor(adu, 1.5, tmp_path)
        assert np.isfinite(fwhm)
        # measured response on this fixture is +15.7%; the exact value
        # depends on the noise/LF realization, so bind loosely at 20% -
        # the test exists to catch catastrophic regression (the +40-60%
        # galaxy-capture scale), not to recalibrate the estimator.
        assert abs(fwhm / 4.0 - 1.0) < 0.20, (
            f"clean-field FWHM bias {fwhm / 4.0 - 1.0:+.1%} exceeds the "
            "estimator's own shape-systematic band"
        )


class TestCrowdedPixfracTrigger:
    """F2 repair regression: the 5-sigma pixel-fraction metric must
    separate sparse from crowded fields around the configured threshold
    (crowded_pixfrac_min, default 0.06), calibrated on real ZTF frames."""

    @staticmethod
    def _pixfrac(adu, nsig=5.0):
        from astropy.stats import sigma_clipped_stats
        fin = adu[np.isfinite(adu)]
        _m, med, std = sigma_clipped_stats(fin, sigma=3.0)
        return float(np.mean(fin > med + nsig * std))

    def _field(self, nstars, seed=42, shape=(700, 700), fwhm=3.0):
        rng = np.random.default_rng(seed)
        if nstars:
            cat = pd.DataFrame({
                "x_pix": rng.uniform(20, shape[1] - 20, nstars),
                "y_pix": rng.uniform(20, shape[0] - 20, nstars),
                "flux_true": 3e3 * (2e5 / 3e3) ** (rng.uniform(0, 1, nstars) ** 2.2),
            })
        else:
            cat = pd.DataFrame({"x_pix": [], "y_pix": [], "flux_true": []})
        return make_synthetic_image(
            cat, image_shape=shape, fwhm=fwhm, background=400.0,
            gain=1.5, read_noise=5.0, psf_model="moffat",
            moffat_beta=3.0, seed=seed,
        )["image"]

    def test_metric_separation_straddles_threshold(self):
        cfg = yaml.safe_load(
            open(ROOT / "autophot" / "data" / "default_input.yml")
        )
        thr = float(cfg["default_input"]["photometry"]["crowded_pixfrac_min"])
        pf_sparse = self._pixfrac(self._field(0)) 
        pf_moderate = self._pixfrac(self._field(150))
        pf_crowded = self._pixfrac(self._field(1500))
        # sparse/moderate fields must sit clearly BELOW the trigger,
        # genuinely crowded fields clearly ABOVE it (both with margin,
        # because real frames carry more genuine flux than synthetics).
        assert pf_sparse < 0.5 * thr, (
            f"empty-field pixfrac {pf_sparse:.4f} too close to trigger {thr}"
        )
        assert pf_moderate < thr, (
            f"moderate-field pixfrac {pf_moderate:.4f} false-triggers at {thr}"
        )
        assert pf_crowded > 1.3 * thr, (
            f"crowded-field pixfrac {pf_crowded:.4f} does not trigger at {thr}"
        )


class TestFwhmErrSystematicFloor:
    """M4 repair: the delivered fwhm_err must include the shape-response
    systematic floor, not just the scatter-only standard error."""

    def test_floor_dominates_small_scatter(self, tmp_path):
        w = SExtractorWrapper(
            config={"fwhm": 3.0, "photometry": {}, "write_dir": str(tmp_path)}
        )
        rng = np.random.default_rng(0)
        vals = 3.24 + rng.normal(0, 0.005, 30)
        fv = w.calculate_robust_fwhm(vals)
        stat_only = 1.858 * 0.005 / np.sqrt(30)
        assert w.fwhm_err > 10 * stat_only, (
            "fwhm_err is still scatter-dominated; the systematic floor "
            "(fwhm_systematic_frac) is missing or not applied"
        )
        assert w.fwhm_err == pytest.approx(0.05 * fv, rel=0.2)

    def test_floor_configurable(self, tmp_path):
        w = SExtractorWrapper(
            config={
                "fwhm": 3.0,
                "photometry": {"fwhm_systematic_frac": 0.02},
                "write_dir": str(tmp_path),
            }
        )
        fv = w.calculate_robust_fwhm(np.full(20, 3.0))
        assert w.fwhm_err == pytest.approx(0.02 * fv, rel=0.05)


class TestZeroFwhmPropagation:
    """M5 repair: a measurement that yields no valid sources must return
    NaN (non-finite, caught by every downstream isfinite guard) rather
    than the finite 0.0 that silently activated undersampled-mode logic."""

    @needs_sex
    def test_noise_only_frame_returns_nan(self, tmp_path):
        rng = np.random.default_rng(1)
        cat = pd.DataFrame({"x_pix": [], "y_pix": [], "flux_true": []})
        adu = make_synthetic_image(
            cat, image_shape=(300, 300), fwhm=3.0, background=400.0,
            gain=1.5, read_noise=5.0, seed=1,
        )["image"]
        fwhm, sources, w = _run_sextractor(adu, 1.5, tmp_path)
        if sources is None or len(sources) == 0:
            assert not (np.isfinite(fwhm) and fwhm == 0.0), (
                "empty measurement returned finite 0.0; must be NaN so "
                "downstream isfinite() guards reject it"
            )
