"""Tests for the advisory primary-target verification
(analysis/target_verification.py).

The check re-samples the production matched-filter map at the requested
sky position and cross-checks the calibrated PSF and aperture
magnitudes.  It is advisory: verdicts are reported in dedicated columns
without mutating the row.  Stored ``mf_map_snr``/``mf_map_zcal`` are
already sign-corrected for inverted fits (production samples ``-map``);
the raw maps keep their native sign.
"""

import copy

import numpy as np
import pytest

from autophot.analysis import target_verification as tv
from autophot.analysis.target_verification import (
    RESULT_FIELDS,
    plot_target_verification,
    run_target_verification,
    verify_target,
)

SIDE = 61
CENTRE = 30.0


def _gauss(shape, amp, cx, cy, sigma):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))


def _maps(seed=421, mf_sigma=4.0):
    rng = np.random.default_rng(seed)
    diff = _gauss((SIDE, SIDE), 50.0, CENTRE, CENTRE, 2.0)
    diff += rng.normal(0.0, 0.05, diff.shape)
    mf = _gauss((SIDE, SIDE), 12.0, CENTRE, CENTRE, mf_sigma)
    scorr = _gauss((SIDE, SIDE), 4.0, CENTRE, CENTRE, 2.0)
    scorr += rng.normal(0.0, 0.2, scorr.shape)
    return diff, mf, scorr


def _row(**kw):
    row = dict(
        filename="testimg",
        telescope="T",
        filter="g",
        mjd=60576.0,
        sub_backend="sfft",
        xpix=CENTRE,
        ypix=CENTRE,
        mf_map_snr=12.0,
        mf_map_zcal=6.0,
        mf_map_pfalse=0.02,
        mf_map_pfalse_lo=0.01,
        mf_map_pfalse_hi=0.026,
        mf_map_nvalid=1571,
        mf_map_neff=67.0,
        is_detection=True,
        detection_unvalidated=False,
        epoch_verdict="ok",
        diff_quality="pass",
        photometry_flags="",
        flux_psf=1000.0,
        flux_psf_err=25.0,
        flux_ap=980.0,
        flux_ap_err=30.0,
        mag_psf=20.10,
        mag_psf_err=0.05,
        mag_ap=20.12,
        mag_ap_err=0.08,
        reduced_chi2=1.1,
        zp_psf=25.0,
        zp_psf_err=0.02,
        _inverted_fit=False,
    )
    row.update(kw)
    return row


_SENTINEL = object()


def _verify(row=None, diff=_SENTINEL, mf=_SENTINEL,
            xy=(CENTRE, CENTRE), **kw):
    d, m, _ = _maps()
    if diff is _SENTINEL:
        diff = d
    if mf is _SENTINEL:
        mf = m
    if row is None:
        row = _row()
    return verify_target(row, diff, mf, xy, {}, **kw)


class TestDetectionCheck:
    def test_supported(self):
        res = _verify()
        assert res["detection_check"] == "supported"
        assert res["mf_local_width"] == pytest.approx(2.0)
        assert res["mf_expected_zcal"] == pytest.approx(6.0)
        assert res["verification_reasons"] == ""

    def test_offset_expected_weak(self):
        # Strong fitted z, but the requested position sits on the map
        # skirt - the check must not inherit the fit's significance.
        res = _verify(xy=(36.0, CENTRE))
        assert res["detection_check"] == "review"
        assert "expected_mf_weak" in res["verification_reasons"]
        assert res["mf_expected_zcal"] < 5.0

    def test_diff_sign_inconsistent(self):
        diff, mf, _ = _maps()
        res = _verify(diff=-diff, mf=mf)
        assert res["detection_check"] == "review"
        assert "expected_diff_negative" in res["verification_reasons"]

    def test_missing_diff_unavailable(self):
        _, mf, _ = _maps()
        res = _verify(diff=None, mf=mf)
        assert res["detection_check"] == "unavailable"
        assert "difference_missing" in res["verification_reasons"]

    def test_nonfinite_expected_diff_unavailable(self):
        diff, mf, _ = _maps()
        diff[30, 30] = np.nan
        res = _verify(diff=diff, mf=mf)
        assert res["detection_check"] == "unavailable"
        assert "expected_diff_unsampled" in res["verification_reasons"]

    def test_high_pfalse_hi(self):
        res = _verify(row=_row(mf_map_pfalse_hi=0.5))
        assert res["detection_check"] == "review"
        assert "pfalse_hi_above_cap" in res["verification_reasons"]

    def test_missing_map(self):
        res = verify_target(
            _row(), _maps()[0], None, (CENTRE, CENTRE), {}
        )
        assert res["detection_check"] == "unavailable"
        assert "mf_map_missing" in res["verification_reasons"]

    def test_insufficient_nvalid(self):
        res = _verify(row=_row(mf_map_nvalid=50))
        assert res["detection_check"] == "unavailable"
        assert "insufficient_nvalid" in res["verification_reasons"]

    def test_low_neff(self):
        res = _verify(row=_row(mf_map_neff=0.5))
        assert res["detection_check"] == "unavailable"
        assert "low_neff" in res["verification_reasons"]

    def test_invalid_pfalse_hi(self):
        res = _verify(row=_row(mf_map_pfalse_hi=np.nan))
        assert res["detection_check"] == "unavailable"
        assert "invalid_pfalse_hi" in res["verification_reasons"]

    def test_zero_map_no_support(self):
        diff, mf, _ = _maps()
        mf = np.where(mf > 0.01, mf, 0.0)
        res = _verify(diff=diff, mf=mf, xy=(10.0, 10.0))
        assert res["detection_check"] == "unavailable"
        assert "no_mf_support" in res["verification_reasons"]

    def test_masked_expected(self):
        diff, mf, _ = _maps()
        mask = np.zeros_like(mf, dtype=bool)
        mask[30, 30] = True
        res = _verify(diff=diff, mf=mf, mask=mask)
        assert res["detection_check"] == "unavailable"
        assert "expected_off_support" in res["verification_reasons"]
        assert "fit_masked" in res["verification_reasons"]

    def test_mask_shape_mismatch(self):
        diff, mf, _ = _maps()
        mask = np.zeros((10, 10), dtype=bool)
        res = _verify(diff=diff, mf=mf, mask=mask)
        assert res["detection_check"] == "unavailable"
        assert "mask_shape_mismatch" in res["verification_reasons"]

    def test_edge_no_wrapping(self):
        # Out-of-bounds interpolation must not wrap around the frame.
        res = _verify(xy=(-0.5, CENTRE))
        assert res["detection_check"] == "unavailable"
        assert "expected_off_support" in res["verification_reasons"]

    def test_shape_mismatch(self):
        diff, mf, _ = _maps()
        res = _verify(diff=diff, mf=mf[:50, :50])
        assert res["detection_check"] == "unavailable"
        assert "mf_map_shape_mismatch" in res["verification_reasons"]

    def test_stale_coords(self):
        # Fit pixel sits far from the map peak while the stored
        # mf_map_snr claims 12 - the row's map stats are stale.
        res = _verify(row=_row(xpix=45.0, ypix=45.0))
        assert res["detection_check"] == "unavailable"
        assert "stale_coords" in res["verification_reasons"]

    def test_inverted_sign_adjusted(self):
        # Inverted fit: the raw map/diff dips are negative while the
        # stored row values are already sign-corrected (+12/+6).  The
        # sign-adjusted sample matches them, and the magnitude check
        # still reviews the inverted fit.
        diff, mf, _ = _maps()
        res = _verify(
            row=_row(_inverted_fit=True),
            diff=-diff,
            mf=-mf,
        )
        assert res["detection_check"] == "supported"
        assert res["mf_expected_zcal"] == pytest.approx(6.0)
        assert res["magnitude_check"] == "review"
        assert "inverted_fit" in res["verification_reasons"]

    def test_inverted_stale_uses_signed_sample(self):
        # The sign-adjusted sample (+12) is compared against the stored
        # sign-corrected mf_map_snr; a wrong stored value still trips the
        # stale-coordinate guard.
        diff, mf, _ = _maps()
        res = _verify(
            row=_row(_inverted_fit=True, mf_map_snr=5.0),
            diff=-diff,
            mf=-mf,
        )
        assert "stale_coords" in res["verification_reasons"]
        assert res["detection_check"] == "unavailable"

    def test_non_detection_never_promoted(self):
        res = _verify(row=_row(is_detection=False))
        assert res["detection_check"] == "not_detected"
        assert "map_supported" in res["verification_reasons"]
        assert res["magnitude_check"] == "not_detected"

    def test_non_detection_map_not_supported(self):
        # map_supported is asserted only when every gate - including
        # p_hi and the diff sign - passes.
        res = _verify(row=_row(is_detection=False, mf_map_pfalse_hi=0.5))
        assert res["detection_check"] == "not_detected"
        assert "map_supported" not in res["verification_reasons"]
        assert "pfalse_hi_above_cap" in res["verification_reasons"]

    def test_string_inputs(self):
        row = {k: str(v) for k, v in _row().items()}
        res = _verify(row=row)
        assert res["detection_check"] == "supported"
        assert res["magnitude_check"] == "consistent"

    def test_no_mutation_and_result_fields(self):
        row = _row()
        before = copy.deepcopy(row)
        res = _verify(row=row)
        assert row == before
        for k in RESULT_FIELDS:
            assert k in res

    def test_bad_config_fails_closed(self):
        # Non-finite/negative thresholds must not disable the gates.
        diff, mf, _ = _maps()
        bad_cfg = {
            "detection_mf_map_snr_min": -1.0,
            "detection_empirical_max_pfalse": np.nan,
        }
        res = verify_target(_row(), diff, mf, (CENTRE, CENTRE), bad_cfg)
        assert res["detection_check"] == "supported"  # defaults used
        res = verify_target(
            _row(mf_map_zcal=4.0), diff, mf, (CENTRE, CENTRE), bad_cfg,
        )
        assert res["detection_check"] == "review"


class TestMagnitudeCheck:
    def test_consistent(self):
        res = _verify()
        assert res["magnitude_check"] == "consistent"
        assert res["verification_dmag"] == pytest.approx(-0.02)
        assert res["verification_dmag_ratio"] == pytest.approx(
            0.02 / np.hypot(0.05, 0.08), rel=1e-6
        )

    def test_degraded_epoch(self):
        res = _verify(row=_row(epoch_verdict="degraded"))
        assert res["magnitude_check"] == "review"
        assert "epoch_degraded" in res["verification_reasons"]

    def test_no_result(self):
        res = _verify(row=_row(epoch_verdict="no_result"))
        assert res["magnitude_check"] == "no_result"
        assert "epoch_no_result" in res["verification_reasons"]

    def test_ap_psf_disagree(self):
        res = _verify(row=_row(mag_ap=19.5))
        assert res["magnitude_check"] == "review"
        assert "ap_psf_disagree" in res["verification_reasons"]
        assert res["verification_dmag_ratio"] > 3.0

    def test_no_useful_psf_mag(self):
        res = _verify(row=_row(mag_psf=np.nan))
        assert res["magnitude_check"] == "unavailable"
        assert "psf_mag_unavailable" in res["verification_reasons"]

    def test_nan_unvalidated_not_true_pass(self):
        # A missing detection_unvalidated must not silently count as a
        # validated detection.
        res = _verify(row=_row(detection_unvalidated=np.nan))
        assert res["magnitude_check"] == "review"
        assert "detection_unvalidated" in res["verification_reasons"]

    def test_high_chi2(self):
        res = _verify(row=_row(reduced_chi2=15.0))
        assert res["magnitude_check"] == "review"
        assert "chi2_high" in res["verification_reasons"]

    def test_negative_flux(self):
        res = _verify(row=_row(flux_psf=-100.0))
        assert res["magnitude_check"] == "review"
        assert "psf_flux_invalid" in res["verification_reasons"]

    def test_diff_quality_not_pass(self):
        res = _verify(row=_row(diff_quality="downgrade"))
        assert res["magnitude_check"] == "review"
        assert "diff_quality_flagged" in res["verification_reasons"]


class TestPlot:
    def test_writes_figure(self, tmp_path):
        diff, mf, scorr = _maps()
        check = _verify()
        out = tmp_path / "Target_Verification_testimg.png"
        plot_target_verification(
            out, _row(), diff, scorr, mf, (CENTRE, CENTRE), check,
        )
        assert out.exists() and out.stat().st_size > 0

    def test_missing_scorr_and_edge(self, tmp_path):
        diff, mf, _ = _maps()
        check = verify_target(_row(), diff, mf, (2.0, 2.0), {})
        out = tmp_path / "edge.png"
        plot_target_verification(
            out, _row(), diff, None, mf, (2.0, 2.0), check,
            scormeth="zogy",
        )
        assert out.exists() and out.stat().st_size > 0

    def test_missing_maps(self, tmp_path):
        check = verify_target(_row(), None, None, (CENTRE, CENTRE), {})
        out = tmp_path / "nomaps.png"
        plot_target_verification(
            out, _row(), None, None, None, (CENTRE, CENTRE), check,
        )
        assert out.exists() and out.stat().st_size > 0

    def test_bad_expected_xy_blank_panels(self, tmp_path):
        # A non-finite expected position must not silently draw an
        # unrelated sky patch.
        diff, mf, scorr = _maps()
        check = verify_target(_row(), diff, mf, (np.nan, np.nan), {})
        out = tmp_path / "badxy.png"
        plot_target_verification(
            out, _row(), diff, scorr, mf, (np.nan, np.nan), check,
        )
        assert out.exists() and out.stat().st_size > 0


class TestRunTargetVerification:
    def _yaml(self, **kw):
        y = {"base": "img1", "photometry": {}}
        y.update(kw)
        return y

    def test_wrapper_metrics_and_plot(self, tmp_path):
        diff, mf, _ = _maps()
        # DIFFSCOR points at a nonexistent file: the figure must still
        # be produced (without the Scorr panel) and metrics returned.
        header = {
            "DIFFSCOR": str(tmp_path / "missing_scorr.fits"),
            "SCORMETH": "direct-diff",
        }
        res = run_target_verification(
            _row(), diff, mf, (CENTRE, CENTRE), self._yaml(), header,
            str(tmp_path / "Output_img1.csv"),
        )
        assert res["detection_check"] == "supported"
        assert res["magnitude_check"] == "consistent"
        assert (tmp_path / "Target_Verification_img1.png").exists()

    def test_wrapper_plot_disabled(self, tmp_path):
        diff, mf, _ = _maps()
        res = run_target_verification(
            _row(), diff, mf, (CENTRE, CENTRE),
            self._yaml(save_cutout_plot=False), {},
            str(tmp_path / "Output_img1.csv"),
        )
        assert res["detection_check"] == "supported"
        assert res["magnitude_check"] == "consistent"
        assert not (tmp_path / "Target_Verification_img1.png").exists()

    def test_wrapper_plot_failure_keeps_verdicts(self, tmp_path,
                                                 monkeypatch):
        diff, mf, _ = _maps()

        def _boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(tv, "plot_target_verification", _boom)
        res = run_target_verification(
            _row(), diff, mf, (CENTRE, CENTRE), self._yaml(), {},
            str(tmp_path / "Output_img1.csv"),
        )
        assert res["detection_check"] == "supported"
        assert res["magnitude_check"] == "consistent"
        assert res["verification_reasons"] == ""

    def test_wrapper_verify_failure_safe(self, tmp_path, monkeypatch):
        diff, mf, _ = _maps()

        def _boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(tv, "verify_target", _boom)
        res = run_target_verification(
            _row(), diff, mf, (CENTRE, CENTRE),
            self._yaml(save_cutout_plot=False), {},
            str(tmp_path / "Output_img1.csv"),
        )
        assert res["detection_check"] == "unavailable"
        assert res["magnitude_check"] == "unavailable"
        assert "verification_error" in res["verification_reasons"]
