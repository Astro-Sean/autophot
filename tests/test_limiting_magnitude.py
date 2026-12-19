"""Regression tests for the limiting-magnitude machinery (limits.py).

Covers the post-search calibrated S/N gate, the flux<->magnitude injection
convention, and the per-trial detection-flag reconstruction used to re-solve
the completeness crossing without rerunning photometry.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from autophot.analysis.limits import (
    Limits,
    _analytic_psf_for_injection,
    _flux_for_mag_cached,
    _injection_worker,
    _recovered_detection_flags,
    _render_epsf_on_cutout,
)


def _lim_cfg(**overrides):
    cfg = {
        "fwhm": 5.0,
        "scale": 25.0,
        "gain": 1.0,
        "exposure_time": 60.0,
        "read_noise": 0.0,
        "imageFilter": "w",
        "target_x_pix": 80.0,
        "target_y_pix": 80.0,
        "rng_seed": 42,
        "photometry": {
            "aperture_radius": 8.0,
            "crowded_field": False,
            "enforce_nonnegative_local_background": False,
            "psf_fit_shape_vfaint_scale_fwhm": 2.0,
        },
        "limiting_magnitude": {
            "recovery_method": "PSF",
            "completeness_target": 0.5,
            "inject_source_location": 3,
            "inject_min_radius_fwhm": 2.0,
            "inject_max_radius_fwhm": 5.5,
            "inject_use_quiet_sites": False,
            "inject_max_variance_ratio": 0.0,
            "inject_max_abs_mean_sigma": 0.0,
            "inject_avoid_zero_pixels": True,
            "inject_final_n_sites": 20,
            "inject_candidate_n_sites": 0,
            "injection_jitter_repetitions": 1,
            "m50_bootstrap_n": 0,
            "completeness_solver": "bisect",
            "uncal_from_injections": True,
            "uncal_apply": True,
            "uncal_min_sources": 10,
            "uncal_factor_clip": [0.5, 2.0],
            "recovery_calibrate_snr": True,
            "plot_injection_recovery": False,
        },
    }
    lim = overrides.pop("limiting_magnitude", None)
    phot = overrides.pop("photometry", None)
    cfg.update(overrides)
    if lim:
        cfg["limiting_magnitude"].update(lim)
    if phot:
        cfg["photometry"].update(phot)
    return cfg


def _noise_image(sigma=20.0, shape=(160, 160), seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, size=shape)


class TestRecoveredDetectionFlags:
    """The rebuilt gate must reproduce _injection_worker's decision exactly."""

    def test_signed_snr_gate_and_error_scale(self):
        flux = np.array([100.0, 50.0, -50.0, np.nan, 40.0])
        err = np.array([25.0, 20.0, 10.0, 5.0, np.nan])
        cfg = {}
        # Raw gate at S/N >= 3: only flux=100/25=4 passes (50/20=2.5 fails,
        # negative flux fails, nans fail).
        got = _recovered_detection_flags(flux, err, 100.0, 3.0, cfg)
        assert got.tolist() == [True, False, False, False, False]
        # Errors inflated x1.5: 100/37.5=2.67 now fails too.
        got2 = _recovered_detection_flags(flux, err * 1.5, 100.0, 3.0, cfg)
        assert got2.tolist() == [False, False, False, False, False]

    def test_zero_or_negative_error_never_detects(self):
        flux = np.array([100.0, 100.0])
        err = np.array([0.0, -3.0])
        got = _recovered_detection_flags(flux, err, 100.0, 3.0, {})
        assert got.tolist() == [False, False]

    def test_require_positive_flux_toggle(self):
        flux = np.array([-100.0])
        err = np.array([10.0])
        on = _recovered_detection_flags(
            flux, err, 100.0, 3.0, {"recovery_require_positive_flux": True}
        )
        off = _recovered_detection_flags(
            flux,
            err,
            100.0,
            3.0,
            {
                "recovery_require_positive_flux": False,
                "recovery_use_absolute_snr": True,
            },
        )
        assert not on[0]
        assert off[0]

    def test_absolute_snr_still_requires_positive_by_default(self):
        # |S/N| >= 3 with a negative flux: passes the S/N half but not the
        # default positive-flux half -- matches the worker's separate gates.
        flux = np.array([-100.0])
        err = np.array([10.0])
        got = _recovered_detection_flags(
            flux, err, 100.0, 3.0, {"recovery_use_absolute_snr": True}
        )
        assert not got[0]

    def test_flux_ratio_gate(self):
        flux = np.array([500.0, 80.0])
        err = np.array([10.0, 10.0])
        cfg = {"recovery_max_flux_ratio": 2.0}
        got = _recovered_detection_flags(flux, err, 100.0, 3.0, cfg)
        # 500 > 2x injected 100 -> rejected; 80 passes.
        assert got.tolist() == [False, True]


class TestScaleErrorWithSystematics:
    """The calibrated-gate rescaling must inflate only the exercised
    statistical error component; systematic terms folded into the gate
    error were never exercised by the injections and must pass through
    unchanged."""

    def test_preserves_systematic_component(self):
        from autophot.analysis.limits import _scale_error_with_systematics

        # total=10, stat=8 -> systematic residual sqrt(100-64)=6.
        total = np.array([10.0, 10.0])
        stat = np.array([8.0, 8.0])
        out = _scale_error_with_systematics(total, stat, 1.5)
        expected = np.sqrt((8.0 * 1.5) ** 2 + 6.0**2)
        np.testing.assert_allclose(out, expected)
        # Old behaviour (total * 1.5 = 15) over-scaled the systematic.
        assert out[0] < 15.0

    def test_no_systematic_reduces_to_linear(self):
        from autophot.analysis.limits import _scale_error_with_systematics

        total = stat = np.array([10.0, 5.0])
        out = _scale_error_with_systematics(total, stat, 2.0)
        np.testing.assert_allclose(out, [20.0, 10.0])

    def test_stat_above_total_clips_at_zero(self):
        from autophot.analysis.limits import _scale_error_with_systematics

        # Degenerate ordering (stat > total): systematic variance clips
        # at 0 rather than going negative.
        out = _scale_error_with_systematics(
            np.array([5.0]), np.array([8.0]), 1.5
        )
        assert out[0] == pytest.approx(12.0)

    def test_nonfinite_passthrough(self):
        from autophot.analysis.limits import _scale_error_with_systematics

        total = np.array([np.nan, 10.0])
        stat = np.array([8.0, np.nan])
        out = _scale_error_with_systematics(total, stat, 1.5)
        np.testing.assert_array_equal(out, total)

    def test_worker_gate_extras_split_stat_and_sys(self):
        """Regression: the detection gate needs the systematic-inclusive
        error but the uncertainty calibration needs the pre-systematic
        statistical error.  _injection_worker must report both."""
        rng = np.random.default_rng(3)
        fwhm, osamp = 5.0, 2
        model = _analytic_psf_for_injection(fwhm, oversampling=osamp)
        assert model is not None
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            flux_scale_discrep_frac=0.25,
            limiting_magnitude={"inject_source_poisson_noise": False},
        )
        rms = np.full((60, 60), 10.0)
        F_amp = 5.0e3
        det, beta, f_hat, f_err, err_str, gates = _injection_worker(
            (
                30.0,
                30.0,
                F_amp,
                cutout,
                osamp,
                model,
                yaml,
                rms,
                3.0,
                3.0,
                "PSF",
            )
        )
        assert err_str is None
        assert np.isfinite(f_err) and f_err > 0
        assert isinstance(gates, dict)
        stat_err = gates["flux_err_stat"]
        sys_err = gates["flux_err_sys"]
        # The returned error is sys-inclusive: hypot(stat, sys).
        assert stat_err == pytest.approx(
            np.sqrt(max(f_err**2 - sys_err**2, 0.0)), rel=1e-6
        )
        # And the systematic term is actually present (25% of flux >> noise).
        assert sys_err == pytest.approx(0.25 * abs(f_hat), rel=0.05)
        assert stat_err < f_err


class TestFluxForMag:
    def test_unit_flux_round_trip(self):
        counts_ref = 1000.0  # e- per unit flux
        exptime = 60.0
        f_rate = counts_ref / exptime
        m = -2.5 * np.log10(f_rate)
        assert _flux_for_mag_cached(m, counts_ref, exptime) == pytest.approx(1.0)

    def test_scales_tenfold_per_2p5_mag(self):
        f1 = _flux_for_mag_cached(-5.0, 1000.0, 60.0)
        f2 = _flux_for_mag_cached(-7.5, 1000.0, 60.0)
        assert f2 / f1 == pytest.approx(10.0)

    def test_bad_reference_returns_nan(self):
        assert np.isnan(_flux_for_mag_cached(-5.0, 0.0, 60.0))
        assert np.isnan(_flux_for_mag_cached(-5.0, np.nan, 60.0))


class TestWorkerFluxScale:
    """PSF recovery must round-trip the injected amplitude on the same scale
    the magnitude calibration uses (the model flux parameter)."""

    def test_psf_worker_recovers_injected_amplitude(self):
        rng = np.random.default_rng(3)
        fwhm, osamp = 5.0, 2
        model = _analytic_psf_for_injection(fwhm, oversampling=osamp)
        assert model is not None
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        # Poisson off: the round-trip check is about the flux scale, not
        # the (now correctly propagated) source shot-noise scatter.
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": False}
        )
        rms = np.full((60, 60), 10.0)
        F_amp = 5.0e3
        det, beta, f_hat, f_err, err_str, gates = _injection_worker(
            (
                30.0,
                30.0,
                F_amp,
                cutout,
                osamp,
                model,
                yaml,
                rms,
                3.0,
                3.0,
                "PSF",
            )
        )
        assert err_str is None
        assert det
        assert np.isfinite(f_hat) and np.isfinite(f_err) and f_err > 0
        # WLS recovers the injected amplitude within a few percent.
        assert f_hat == pytest.approx(F_amp, rel=0.05)

    def test_total_vs_aperture_reference_flux(self):
        # The PSF-mode reference must be the TOTAL unit-render integral, not
        # the aperture integral: for a finite PSF the two differ by the
        # encircled fraction, and picking the wrong one injects every source
        # ~1/EE too bright (spuriously deep limit).
        fwhm = 5.0
        model = _analytic_psf_for_injection(fwhm, oversampling=1)
        H = W = 101
        gridy, gridx = np.indices((H, W))
        unit = model.evaluate(x=gridx, y=gridy, flux=1.0, x_0=50.0, y_0=50.0)
        total = float(np.nansum(unit))
        r = 5.0
        yy, xx = np.mgrid[0:H, 0:W]
        ap = (xx - 50.0) ** 2 + (yy - 50.0) ** 2 <= r * r
        ap_int = float(np.nansum(unit[ap]))
        ee = ap_int / total
        assert 0.3 < ee < 0.95  # sanity: aperture misses real wing flux
        # flux_for_mag on the total scale puts 10^-0.4m*exptime in the whole
        # profile; on the aperture scale it would carry only EE of that.
        exptime = 60.0
        m = -5.0
        F_total = _flux_for_mag_cached(m, total, exptime)
        F_ap = _flux_for_mag_cached(m, ap_int, exptime)
        rendered_total = F_total * total
        assert rendered_total == pytest.approx(10.0 ** (-0.4 * m) * exptime)
        # aperture-scaled injection would over-brighten by 1/EE.
        assert F_ap * total == pytest.approx(rendered_total / ee)


class TestInjectedLimitEndToEnd:
    def _run(self, yaml, sigma=20.0, **kwargs):
        lim = Limits(yaml)
        img = kwargs.pop("image", _noise_image(sigma=sigma))
        return lim.get_injected_limit(
            full_image=img,
            position=(80.0, 80.0),
            epsf_model=kwargs.pop("epsf_model", None),
            initialGuess=kwargs.pop("initialGuess", -3.5),
            detection_limit=kwargs.pop("detection_limit", 3.0),
            plot=False,
            background_rms=kwargs.pop(
                "background_rms", np.full_like(img, sigma)
            ),
            n_jobs=1,
            _return_details=True,
            **kwargs,
        )

    def test_finite_limit_and_details(self):
        yaml = _lim_cfg()
        det = self._run(yaml)
        assert np.isfinite(det["inject_lmag"])
        # photutils dev1329 reports tighter flux_err than dev1232: the
        # empirical calibration lands ~1.33 (boxcar stamp) / ~1.36
        # (MoffatPRF stamp).  The band asserts "roughly calibrated",
        # not exact parity with the old build.
        assert det["snr_gate_factor"] == pytest.approx(1.0, abs=0.45)
        assert "inject_lmag_raw" in det

    def test_noise_scaling_shifts_limit(self):
        det_hi = self._run(_lim_cfg(), sigma=60.0)
        det_lo = self._run(_lim_cfg())
        assert np.isfinite(det_hi["inject_lmag"])
        # Higher sky noise -> shallower (brighter, smaller m) limit.
        assert det_hi["inject_lmag"] < det_lo["inject_lmag"]

    def test_calibrated_gate_shallows_limit(self, monkeypatch):
        """A factor-k error inflation must move the reported limit brighter
        by ~2.5*log10(k): the same trials no longer pass S/N >= threshold
        once errors carry the calibrated scale."""
        k_fake = 1.6
        fake_res = SimpleNamespace(
            calibration_factor=k_fake,
            n_sources=9999,
            z_mad_std=k_fake,
            bias_frac=0.0,
            fraction_within_1sigma=0.68,
            fraction_within_2sigma=0.95,
            to_dict=lambda: {},
        )
        import autophot.analysis.uncertainty_calibration as uc

        monkeypatch.setattr(uc, "calibrate_uncertainties", lambda *a, **k: fake_res)
        det = self._run(_lim_cfg())
        assert np.isfinite(det["inject_lmag"])
        assert det["snr_gate_factor"] == pytest.approx(k_fake)
        assert np.isfinite(det["inject_lmag_raw"])
        # Corrected limit must be shallower (brighter) than the raw crossing,
        # by roughly 2.5*log10(k) in the linear-noise regime.
        assert det["inject_lmag"] < det["inject_lmag_raw"]
        shift = det["inject_lmag_raw"] - det["inject_lmag"]
        assert 0.2 < shift < 1.2

    def test_calibrate_gate_disabled_keeps_raw(self, monkeypatch):
        k_fake = 1.6
        fake_res = SimpleNamespace(
            calibration_factor=k_fake,
            n_sources=9999,
            z_mad_std=k_fake,
            bias_frac=0.0,
            fraction_within_1sigma=0.68,
            fraction_within_2sigma=0.95,
            to_dict=lambda: {},
        )
        import autophot.analysis.uncertainty_calibration as uc

        monkeypatch.setattr(uc, "calibrate_uncertainties", lambda *a, **k: fake_res)
        yaml = _lim_cfg(limiting_magnitude={"recovery_calibrate_snr": False})
        det = self._run(yaml)
        assert np.isfinite(det["inject_lmag"])
        assert det["snr_gate_factor"] == pytest.approx(1.0)
        assert not np.isfinite(det["inject_lmag_raw"])

    def test_mask_covering_annulus_vetoes_all_sites(self):
        # A mask that blankets the injection annulus (e.g. a host-galaxy
        # source footprint inherited from the science frame) leaves no
        # valid sites, so the search must bail out instead of fitting an
        # empty completeness curve.
        img = _noise_image()
        mask = np.zeros_like(img, dtype=bool)
        yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
        mask[(xx - 80.0) ** 2 + (yy - 80.0) ** 2 <= 40.0**2] = True
        det = self._run(_lim_cfg(), image=img, mask=mask)
        assert not np.isfinite(det["inject_lmag"])

    def test_sparse_mask_keeps_sites(self):
        # Masked pixels elsewhere in the frame must not veto annulus
        # sites: masked_sites only rejects sites whose aperture disk
        # overlaps a masked pixel.
        img = _noise_image()
        mask = np.zeros_like(img, dtype=bool)
        yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
        mask[(xx - 15.0) ** 2 + (yy - 15.0) ** 2 <= 25.0**2] = True
        det = self._run(_lim_cfg(), image=img, mask=mask)
        assert np.isfinite(det["inject_lmag"])

    def test_target_stream_reports_dual_depth(self):
        # A non-detection is told it may inject at the target pixel: the
        # target stream must run, produce a crossing, and be adopted as
        # the reported limit (inject_prefer_target_depth default).  The
        # adopted value is the total-flux bound (conditional crossing +
        # residual); on pure noise the residual is ~0 so bound ~=
        # conditional crossing, and field and target depths agree loosely.
        yaml = _lim_cfg(limiting_magnitude={"inject_target_n_reps": 12})
        det = self._run(yaml, target_is_nondetection=True)
        assert det["target_stream_on"]
        assert np.isfinite(det["inject_lmag_target"])
        assert np.isfinite(det["inject_lmag_field"])
        assert np.isfinite(det["inject_lmag_target_total"])
        assert det["inject_lmag"] == pytest.approx(
            det["inject_lmag_target_total"], abs=1e-6
        )
        assert abs(det["inject_lmag"] - det["inject_lmag_field"]) < 0.6

    def test_target_stream_off_for_detection(self):
        # A detected target cannot host a clean injection at its own
        # pixel: the stream must stay off and report only the field depth.
        det = self._run(_lim_cfg(), target_is_nondetection=False)
        assert not det["target_stream_on"]
        assert not np.isfinite(det["inject_lmag_target"])
        assert np.isfinite(det["inject_lmag"])

    def test_prefer_field_depth_keeps_annulus_semantics(self):
        # inject_prefer_target_depth=false: the target stream still runs
        # and reports its diagnostic crossing, but inject_lmag keeps the
        # annulus-median value.
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_prefer_target_depth": False,
                "inject_target_n_reps": 12,
            }
        )
        det = self._run(yaml, target_is_nondetection=True)
        assert det["target_stream_on"]
        assert np.isfinite(det["inject_lmag_target"])
        assert det["inject_lmag"] == pytest.approx(det["inject_lmag_field"])


class TestRenderPointSampleConvention:
    """Injected pixels must be the model evaluated at detector-pixel
    centres.  An ePSF is the effective PSF: e(pixel centre) equals the
    observed pixel value, so the pixel response is already inside the
    model.  Integrating the model over each pixel applies the response a
    second time and makes injected stars measurably broader than the model
    the fitter uses (peak ~14% low at effective FWHM 1.5 px) - every
    production fit path point-samples the model, so the trial must too."""

    def test_render_equals_center_evaluation(self):
        model = _analytic_psf_for_injection(1.5, oversampling=4)
        assert model is not None
        img = _render_epsf_on_cutout(model, 41, 41, 20.0, 20.0, 1.0)
        gy, gx = np.indices(img.shape)
        ref = np.asarray(
            model.evaluate(x=gx, y=gy, flux=1.0, x_0=20.0, y_0=20.0),
            dtype=float,
        )
        np.testing.assert_allclose(img, ref, rtol=1e-10, atol=1e-12)

    def test_render_not_pixel_integrated(self):
        # Regression pin for the review finding: a render that integrates
        # the effective PSF over each pixel depresses the core peak ~14%
        # at FWHM 1.5.  The integrated render must NOT silently come back.
        model = _analytic_psf_for_injection(1.5, oversampling=4)
        img = _render_epsf_on_cutout(model, 41, 41, 20.0, 20.0, 1.0)
        peak = float(np.nanmax(img))
        assert peak > 0.22, (
            f"render peak {peak:.3f} is pixel-integrated-level low "
            "(~0.21 for the integrated convention at FWHM 1.5); "
            "the point-sample ePSF convention regressed"
        )

    def test_detector_flux_conserved(self):
        model = _analytic_psf_for_injection(5.0, oversampling=4)
        assert model is not None
        img = _render_epsf_on_cutout(model, 41, 41, 20.0, 20.0, 1.0)
        assert np.nansum(img) == pytest.approx(1.0, rel=1e-3)

    def test_flux_scales_linearly(self):
        model = _analytic_psf_for_injection(5.0, oversampling=4)
        img = _render_epsf_on_cutout(model, 41, 41, 20.0, 20.0, 2.5)
        assert np.nansum(img) == pytest.approx(2.5, rel=1e-3)

    def test_subpixel_phase_preserved(self):
        model = _analytic_psf_for_injection(5.0, oversampling=4)
        x0, y0 = 20.37, 19.62
        img = _render_epsf_on_cutout(model, 41, 41, x0, y0, 1.0)
        yy, xx = np.indices(img.shape)
        w = np.clip(img, 0.0, None)
        cx = np.sum(xx * w) / np.sum(w)
        cy = np.sum(yy * w) / np.sum(w)
        assert cx == pytest.approx(x0, abs=0.05)
        assert cy == pytest.approx(y0, abs=0.05)

    def test_matches_native_render(self):
        m1 = _analytic_psf_for_injection(5.0, oversampling=1)
        m4 = _analytic_psf_for_injection(5.0, oversampling=4)
        a = _render_epsf_on_cutout(m1, 41, 41, 20.0, 20.0, 1.0)
        b = _render_epsf_on_cutout(m4, 41, 41, 20.0, 20.0, 1.0)
        assert np.nansum(a) == pytest.approx(np.nansum(b), rel=0.05)
        np.testing.assert_allclose(a, b, rtol=0.05, atol=2e-3)


class TestExpectedFluxGate:
    """The worker's flux-ratio gate must compare the recovered quantity
    against the recovery-method scale (args[11]), not the model amplitude."""

    def _worker_args(self, expected_flux, seed=None):
        rng = np.random.default_rng(3)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            limiting_magnitude={
                "recovery_max_flux_ratio": 2.0,
                "inject_source_poisson_noise": False,
            }
        )
        rms = np.full((60, 60), 10.0)
        return (
            30.0,
            30.0,
            1.0e3,
            cutout,
            2,
            model,
            yaml,
            rms,
            3.0,
            3.0,
            "PSF",
            expected_flux,
            seed,
        )

    def test_gate_uses_expected_flux_not_amp(self):
        # recovered ~= 1e3; expected 10 -> 100x over-ratio -> rejected even
        # though it matches the injected amplitude itself.
        det, _, f_hat, _, err_str, _ = _injection_worker(self._worker_args(10.0))
        assert err_str is None
        assert np.isfinite(f_hat) and f_hat > 0
        assert not det
        det2, _, _, _, _, _ = _injection_worker(self._worker_args(1.0e3))
        assert det2


class TestSystematicErrBudget:
    """The injection S/N gate must carry the same systematic error terms the
    real target photometry does, otherwise the reported limit is deeper than
    a real source could reach (main.py folds the kernel-model fraction,
    flux-scale discrepancy, and LPI floor into the measured errors)."""

    def _worker_args(self, **yaml_overrides):
        rng = np.random.default_rng(3)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": False}
        )
        yaml.update(yaml_overrides)
        rms = np.full((60, 60), 10.0)
        return (30.0, 30.0, 5.0e4, cutout, 2, model, yaml, rms, 3.0, 3.0, "PSF")

    def test_kernel_err_frac_demotes_trial(self):
        # Bright source with S/N >> 3 on photon noise alone; a 50% kernel
        # model term pushes the effective S/N to ~2, below the gate.
        det, _, f_hat, f_err, err_str, _ = _injection_worker(
            self._worker_args(psf_kernel_model_err_frac=0.5)
        )
        assert err_str is None
        assert np.isfinite(f_hat) and f_hat > 0
        assert not det
        assert f_err == pytest.approx(abs(f_hat) * 0.5, rel=0.1)

    def test_flux_scale_frac_demotes_trial(self):
        det, _, f_hat, _, err_str, _ = _injection_worker(
            self._worker_args(flux_scale_discrep_frac=0.5)
        )
        assert err_str is None
        assert np.isfinite(f_hat)
        assert not det

    def test_lpi_floor_demotes_trial(self):
        det, _, f_hat, f_err, err_str, _ = _injection_worker(
            self._worker_args(_lpi_extra_flux_err_for_limits=3.0e4)
        )
        assert err_str is None
        assert np.isfinite(f_hat)
        assert not det
        assert f_err >= 3.0e4 - 1.0

    def test_zero_budget_detects(self):
        det, _, _, _, err_str, _ = _injection_worker(self._worker_args())
        assert err_str is None
        assert det


class TestSourcePoissonInjection:
    """inject_source_poisson_noise adds shot noise on the injected source so
    the completeness transition is not artificially sharp; seeds make each
    trial a reproducible independent draw."""

    def _run(self, seed):
        rng = np.random.default_rng(11)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": True}
        )
        rms = np.full((60, 60), 10.0)
        return _injection_worker(
            (
                30.0,
                30.0,
                5.0e4,
                cutout,
                2,
                model,
                yaml,
                rms,
                3.0,
                3.0,
                "PSF",
                5.0e4,
                seed,
            )
        )

    def test_same_seed_reproducible(self):
        _, _, f1, _, _, _ = self._run(123)
        _, _, f2, _, _, _ = self._run(123)
        assert f1 == f2

    def test_seeds_scatter_around_amplitude(self):
        f = np.array([self._run(s)[2] for s in range(10)])
        assert np.isfinite(f).all()
        assert np.std(f) > 0
        # Zero-mean increment: the recovered amplitude averages to the
        # injected value.
        assert np.mean(f) == pytest.approx(5.0e4, rel=0.1)

    def test_disabled_is_deterministic(self):
        rng = np.random.default_rng(11)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": False}
        )
        rms = np.full((60, 60), 10.0)

        def run(seed):
            return _injection_worker(
                (
                    30.0,
                    30.0,
                    5.0e4,
                    cutout,
                    2,
                    model,
                    yaml,
                    rms,
                    3.0,
                    3.0,
                    "PSF",
                    5.0e4,
                    seed,
                )
            )[2]

        assert run(1) == run(2)


class TestJointSiteBootstrap:
    """Bootstrap resamples must share one site-index draw across magnitudes;
    hard sites stay hard at every magnitude."""

    def _flags(self, n_sites=20):
        rng = np.random.default_rng(0)
        mags = np.array([-3.0, -4.0, -5.0])
        site_skill = rng.random(n_sites)
        flags = {}
        for i, m in enumerate(mags):
            p = np.clip(0.9 - 0.35 * i + (site_skill - 0.5), 0.05, 0.95)
            flags[float(m)] = rng.random(n_sites) < p
        return flags

    def test_finite_on_smooth_transition(self):
        yaml = _lim_cfg(limiting_magnitude={"m50_bootstrap_n": 100})
        lim = Limits(yaml)
        err = lim._bootstrap_m50_uncertainty(self._flags(), 0.5)
        assert np.isfinite(err) and err >= 0.0

    def test_unequal_flag_counts_returns_nan(self):
        yaml = _lim_cfg(limiting_magnitude={"m50_bootstrap_n": 50})
        lim = Limits(yaml)
        flags = self._flags()
        flags[-5.0] = flags[-5.0][:-1]
        assert np.isnan(lim._bootstrap_m50_uncertainty(flags, 0.5))

    def test_deterministic_with_rng_seed(self):
        yaml = _lim_cfg(limiting_magnitude={"m50_bootstrap_n": 80})
        flags = self._flags()
        a = Limits(yaml)._bootstrap_m50_uncertainty(flags, 0.5)
        b = Limits(yaml)._bootstrap_m50_uncertainty(flags, 0.5)
        assert a == b


class TestRedoHonored:
    """injection_jitter_repetitions must change the number of trials per
    magnitude (previously accepted but ignored)."""

    def test_repetitions_multiply_trials(self, monkeypatch):
        import autophot.analysis.limits as limits_mod

        counts = {}
        real_worker = limits_mod._injection_worker

        def spy(args):
            counts.setdefault(round(float(args[2]), 3), 0)
            counts[round(float(args[2]), 3)] += 1
            return real_worker(args)

        monkeypatch.setattr(limits_mod, "_injection_worker", spy)
        n_sites = 10
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_final_n_sites": n_sites,
                "injection_jitter_repetitions": 4,
                "inject_source_poisson_noise": False,
            }
        )
        lim = Limits(yaml)
        det = lim.get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        assert counts, "injection worker was never called"
        for f_amp, n_calls in counts.items():
            if f_amp == 0.0:
                # Zero-flux controls measure the false-detection floor;
                # they are single-shot per site, not jitter-repeated.
                continue
            assert n_calls % 4 == 0, (
                f"mag with F={f_amp} ran {n_calls} trials, "
                "not a multiple of 4 repetitions"
            )
        assert np.isfinite(det["inject_lmag"])


class TestInjectionSiteFloor:
    """inject_final_n_sites is floored at 6: the completeness fit needs
    a handful of distinct sites to stay honest on spatially varying
    backgrounds - fewer measures a single spot rather than a field
    limit."""

    def test_requested_below_floor_still_gets_six(self):
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_final_n_sites": 2,
                "injection_jitter_repetitions": 1,
                "inject_source_poisson_noise": False,
            }
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        sites = det.get("injection_df")
        assert sites is not None and len(sites) >= 6

    def test_shipped_default_at_or_above_floor(self):
        import yaml as yaml_mod
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        cfg = yaml_mod.safe_load(
            (root / "autophot" / "data" / "default_input.yml").read_text()
        )
        n = cfg["default_input"]["limiting_magnitude"][
            "inject_final_n_sites"
        ]
        assert int(n) >= 6


class TestBrightNeighbourSiteVeto:
    """Sites near a bright source must be rejected: masked-source PSF
    wings (distance veto) and compact neighbours the mask missed (peak
    veto) both bias every recovered flux high, faking detections."""

    def _run(self, yaml, img, mask=None):
        return Limits(yaml).get_injected_limit(
            full_image=img,
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            mask=mask,
            _return_details=True,
        )

    def test_wing_veto_clears_masked_star(self):
        # Bright masked star inside the injection annulus at (100, 80):
        # sites must keep aperture edge + wing_fwhm*FWHM (= 8 + 3*5 = 23)
        # clear of its masked footprint.
        rng = np.random.default_rng(7)
        img = rng.normal(0.0, 20.0, size=(160, 160))
        yy, xx = np.mgrid[0:160, 0:160]
        img = img + 5e4 * np.exp(
            -((xx - 100.0) ** 2 + (yy - 80.0) ** 2) / (2 * (5.0 / 2.355) ** 2)
        )
        mask = (xx - 100.0) ** 2 + (yy - 80.0) ** 2 <= 8.0**2
        det = self._run(_lim_cfg(), img, mask=mask)
        sites = det["injection_df"]
        assert sites is not None and len(sites) > 0
        from scipy import ndimage

        dist_map = ndimage.distance_transform_edt(~mask)
        xs = np.round(sites["x_pix"].to_numpy()).astype(int)
        ys = np.round(sites["y_pix"].to_numpy()).astype(int)
        assert dist_map[ys, xs].min() >= 8.0 + 3.0 * 5.0

    def test_compact_peak_veto_clears_unmasked_source(self):
        # Same star but unmasked: the peak veto must reject sites whose
        # aperture + 1-FWHM guard ring (r = 8 + 5 = 13) contains it.
        rng = np.random.default_rng(7)
        img = rng.normal(0.0, 20.0, size=(160, 160))
        yy, xx = np.mgrid[0:160, 0:160]
        img = img + 3e3 * np.exp(
            -((xx - 100.0) ** 2 + (yy - 80.0) ** 2) / (2 * (5.0 / 2.355) ** 2)
        )
        det = self._run(_lim_cfg(), img, mask=None)
        sites = det["injection_df"]
        assert sites is not None and len(sites) > 0
        d = np.hypot(sites["x_pix"] - 100.0, sites["y_pix"] - 80.0)
        assert d.min() >= 13.0

    def test_veto_disabled_allows_wing_sites(self):
        # With both vetoes off, the same field must admit sites inside
        # what the wing veto would have rejected (dist to star < 31,
        # outside the masked-footprint zone at 16).
        rng = np.random.default_rng(7)
        img = rng.normal(0.0, 20.0, size=(160, 160))
        yy, xx = np.mgrid[0:160, 0:160]
        img = img + 5e4 * np.exp(
            -((xx - 100.0) ** 2 + (yy - 80.0) ** 2) / (2 * (5.0 / 2.355) ** 2)
        )
        mask = (xx - 100.0) ** 2 + (yy - 80.0) ** 2 <= 8.0**2
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_bright_wing_fwhm": 0.0,
                "inject_neighbour_peak_sigma": 0.0,
            }
        )
        det = self._run(yaml, img, mask=mask)
        sites = det["injection_df"]
        assert sites is not None and len(sites) > 0
        d = np.hypot(sites["x_pix"] - 100.0, sites["y_pix"] - 80.0)
        assert d.min() < 25.0

    def test_starvation_floor_restores_least_contaminated(self, caplog):
        # A large masked footprint in the annulus starves the vetoed
        # pool below inject_final_n_sites: the floor must restore the
        # least-contaminated sites rather than abort to NaN.
        rng = np.random.default_rng(7)
        img = rng.normal(0.0, 20.0, size=(160, 160))
        yy, xx = np.mgrid[0:160, 0:160]
        mask = (xx - 100.0) ** 2 + (yy - 80.0) ** 2 <= 25.0**2
        with caplog.at_level(logging.WARNING, logger="limits"):
            det = self._run(_lim_cfg(), img, mask=mask)
        sites = det["injection_df"]
        assert sites is not None and len(sites) >= 20
        assert np.isfinite(det["inject_lmag"])
        assert any(
            "restoring" in r.getMessage().lower() for r in caplog.records
        )


class TestCompletenessPlotLayout:
    """The completeness figure must keep its legends inside the axes:
    a figure-level legend above the upper panel overlapped the
    apparent-magnitude axis label (user-reported)."""

    def test_no_figure_level_legend(self, tmp_path, monkeypatch):
        pytest.importorskip("photutils")
        import matplotlib.figure

        cfg = _lim_cfg(
            fpath=str(tmp_path / "x.fits"),
            write_dir=str(tmp_path),
        )
        lim = Limits(cfg)
        bracket = [
            (-4.0, 1.0, 10.0, 1.0),
            (-3.0, 0.9, 10.0, 1.0),
            (-2.0, 0.5, 10.0, 1.0),
            (-1.0, 0.1, 10.0, 1.0),
        ]
        saved = []
        real_savefig = matplotlib.figure.Figure.savefig
        monkeypatch.setattr(
            matplotlib.figure.Figure,
            "savefig",
            lambda self, *a, **k: (
                saved.append(self),
                real_savefig(self, *a, **k),
            )[-1],
        )
        lim._plot_completeness(
            bracket,
            [],
            -2.0,
            0.5,
            3.0,
            "PSF",
            position=(80.0, 80.0),
        )
        assert saved, "completeness figure was never saved"
        fig = saved[0]
        assert not fig.legends, (
            "figure-level legend reappeared above the axes - it "
            "overlaps the apparent-magnitude axis label"
        )
        labels = [
            lbl
            for a in fig.axes
            for leg in [a.get_legend()]
            if leg is not None
            for lbl in [t.get_text() for t in leg.get_texts()]
        ]
        assert "Bracket search" in labels


class TestLogisticEmceeGuards:
    """_solve_m50_logistic_emcee must refuse degenerate/prior-dominated
    inputs instead of returning a plausible-looking m50."""

    @staticmethod
    def _lim(tmp_path):
        return Limits(
            {"rng_seed": 0, "write_dir": str(tmp_path), "fpath": "x.fits"}
        )

    @staticmethod
    def _trials_fn(func):
        # run_trials_at_mag(m, redo, pool, return_flags) -> 5-tuple, flags last
        def _fn(m, redo=1, pool=None, return_flags=True):
            flags = np.asarray(func(float(m), int(redo)), dtype=bool)
            return None, None, None, None, flags

        return _fn

    @staticmethod
    def _cfg():
        return {
            "logistic_emcee_nmags": 5,
            "logistic_emcee_nwalkers": 16,
            "logistic_emcee_nsteps": 2000,
            "logistic_emcee_span_mag": 1.5,
        }

    def test_all_detections_rejected(self, tmp_path):
        lim = self._lim(tmp_path)
        fn = self._trials_fn(lambda m, r: np.ones(r))
        with pytest.raises(RuntimeError, match="one-sided"):
            lim._solve_m50_logistic_emcee(
                run_trials_at_mag=fn,
                pool=None,
                m_guess=0.0,
                redo=8,
                completeness_target=0.5,
                lim_cfg=self._cfg(),
            )

    def test_all_misses_rejected(self, tmp_path):
        lim = self._lim(tmp_path)
        fn = self._trials_fn(lambda m, r: np.zeros(r))
        with pytest.raises(RuntimeError, match="one-sided"):
            lim._solve_m50_logistic_emcee(
                run_trials_at_mag=fn,
                pool=None,
                m_guess=0.0,
                redo=8,
                completeness_target=0.5,
                lim_cfg=self._cfg(),
            )

    def test_unbracketed_target_rejected(self, tmp_path):
        # Grid never reaches the 50% crossing: everything detects except a
        # token miss at the faintest point, so the fit is not degenerate
        # but the target is not bracketed by the grid ends.
        lim = self._lim(tmp_path)

        def _outcomes(m, r):
            f = np.ones(r)
            if m > 1.4:  # faintest grid point
                f[0] = 0
            return f

        with pytest.raises(RuntimeError, match="not bracketed"):
            lim._solve_m50_logistic_emcee(
                run_trials_at_mag=self._trials_fn(_outcomes),
                pool=None,
                m_guess=0.0,
                redo=8,
                completeness_target=0.5,
                lim_cfg=self._cfg(),
            )

    def test_clean_transition_succeeds(self, tmp_path):
        emcee = pytest.importorskip("emcee")
        lim = self._lim(tmp_path)
        rng = np.random.default_rng(1)
        m50_true, s_true = 0.0, 0.3

        def _outcomes(m, r):
            p = 1.0 / (1.0 + np.exp((m - m50_true) / s_true))
            return rng.random(r) < p

        m50, m50_err = lim._solve_m50_logistic_emcee(
            run_trials_at_mag=self._trials_fn(_outcomes),
            pool=None,
            m_guess=0.0,
            redo=10,
            completeness_target=0.5,
            lim_cfg=self._cfg(),
        )
        assert np.isfinite(m50) and np.isfinite(m50_err)
        assert m50 == pytest.approx(m50_true, abs=0.4)


class TestCleanRecoveryTemplate:
    """Regression pin for the noisy-template defect: the WLS fit template
    must be the CLEAN ePSF re-rendered at the injected position, never the
    injected stamp.  inject_source_poisson_noise realizes the source's own
    shot noise inside psf_img; a template cut from that stamp is
    correlated with the data and absorbs the noise the trial measures,
    inflating the recovered S/N (~5-25% near the gate) and making the
    recovered-flux scatter insensitive to the injected Poisson term.
    With the clean template the source-Poisson term must reach the
    recovered-flux scatter."""

    def _flux_scatter(self, poisson_on, n_seeds=40, F_amp=5.0e3):
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": poisson_on}
        )
        rms = np.full((60, 60), 10.0)
        out = []
        for s in range(n_seeds):
            # Fresh sky realization per seed so the off-case also scatters.
            rng_s = np.random.default_rng(2000 + s)
            cutout = rng_s.normal(0.0, 10.0, size=(60, 60))
            det, _, f_hat, _, err_str, _ = _injection_worker(
                (
                    30.0,
                    30.0,
                    F_amp,
                    cutout,
                    2,
                    model,
                    yaml,
                    rms,
                    3.0,
                    3.0,
                    "PSF",
                    F_amp,
                    s,
                )
            )
            assert err_str is None
            out.append(f_hat)
        return np.asarray(out)

    def test_source_poisson_reaches_flux_scatter(self):
        f_on = self._flux_scatter(True)
        f_off = self._flux_scatter(False)
        assert np.isfinite(f_on).all() and np.isfinite(f_off).all()
        # Clean template: poisson-on scatter = hypot(sky, source-shot) >
        # sky-only scatter.  With the absorbed-noise bug the two were
        # statistically indistinguishable (ratio ~1).
        assert np.std(f_on) > 1.15 * np.std(f_off)
        # The injected amplitude is still recovered on average.
        assert np.mean(f_on) == pytest.approx(5.0e3, rel=0.15)


class TestZeroFluxControls:
    """F=0 control trials measure the gate's empirical false-detection
    rate on this image -- the trial-level analogue of the production
    empirical-FAP veto, which structurally cannot fire inside trials."""

    def test_controls_reported_and_small_on_clean_noise(self):
        yaml = _lim_cfg()
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        assert det["n_zero_flux_trials"] >= 6
        # Pure Gaussian noise with a 3-sigma gate: essentially no false
        # positives (P ~ 1e-3), so a large rate would mean the gate is
        # broken, not that the image is contaminated.
        assert np.isfinite(det["inject_fap"])
        assert 0.0 <= det["inject_fap"] < 0.3

    def test_controls_can_be_disabled(self):
        yaml = _lim_cfg(
            limiting_magnitude={"inject_zero_flux_controls": False}
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        assert det["n_zero_flux_trials"] == 0
        assert np.isfinite(det["inject_lmag"])


class TestAnalyticDepthCheck:
    """The zero-Monte-Carlo noise depth must agree with the injection
    result on a controlled frame; disagreement flags trial/production
    mismatch, not real depth."""

    def test_injection_matches_analytic_on_uniform_noise(self):
        # Calibration off so the comparison is unscaled: injected m50 vs
        # the analytic crossing of the same WLS gate on iid noise.
        yaml = _lim_cfg(
            limiting_magnitude={"recovery_calibrate_snr": False}
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        assert np.isfinite(det["inject_lmag"])
        assert np.isfinite(det["inject_lmag_analytic"])
        assert abs(det["inject_lmag"] - det["inject_lmag_analytic"]) < 0.35


class TestTargetTotalFluxBound:
    """A pre-existing residual at the target pixel makes the conditional
    crossing measure `gate*sigma - F_resid`, which diverges as the
    residual approaches the gate.  The adopted depth must be the
    total-flux bound (crossing + residual), which stays near the noise
    depth instead of running arbitrarily deep."""

    def test_positive_residual_adopts_total_bound(self):
        rng = np.random.default_rng(7)
        sigma = 20.0
        img = rng.normal(0.0, sigma, size=(160, 160))
        model = _analytic_psf_for_injection(5.0)
        # ~2-sigma PSF-shaped residual at the target pixel (total-flux
        # units of the ePSF model): enough to inflate every conditional
        # crossing, not enough to be a detection.
        resid_amp = 200.0
        img = img + _render_epsf_on_cutout(
            model, 160, 160, 80.0, 80.0, resid_amp
        )
        yaml = _lim_cfg(limiting_magnitude={"inject_target_n_reps": 12})
        det = Limits(yaml).get_injected_limit(
            full_image=img,
            position=(80.0, 80.0),
            epsf_model=model,
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), sigma),
            n_jobs=1,
            target_is_nondetection=True,
            target_flux=resid_amp / 60.0,  # e-/s (gain=1, exptime=60)
            target_snr=resid_amp / 95.0,   # ~2 sigma of the WLS statistic
            _return_details=True,
        )
        assert det["target_stream_on"]
        assert np.isfinite(det["inject_lmag_target_total"])
        # The conditional crossing counts the residual toward detection,
        # so it runs substantially deeper than the noise depth.
        assert (
            det["inject_lmag_target"] - det["inject_lmag_target_total"]
            > 0.4
        )
        # The adopted limit is the total-flux bound, which reconstructs
        # the gate*sigma noise depth at the pixel -- near the field depth
        # on this uniform-noise frame.
        assert det["inject_lmag"] == pytest.approx(
            det["inject_lmag_target_total"], abs=1e-6
        )
        assert abs(det["inject_lmag"] - det["inject_lmag_field"]) < 0.6


class TestPsfMismatchKnob:
    """inject_psf_mismatch_fwhm_frac convolves the injected stamp with a
    small Gaussian so the 'true' star differs from the ePSF the recovery
    template assumes -- the completeness then measured is the
    mismatched-PSF completeness, which is what real stars see."""

    def _run_worker(self, frac, F_amp=5.0e4):
        rng = np.random.default_rng(3)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_source_poisson_noise": False,
                "inject_psf_mismatch_fwhm_frac": frac,
            }
        )
        rms = np.full((60, 60), 10.0)
        return _injection_worker(
            (
                30.0,
                30.0,
                F_amp,
                cutout,
                2,
                model,
                yaml,
                rms,
                3.0,
                3.0,
                "PSF",
                F_amp,
                None,
            )
        )

    def test_mismatch_preserves_flux_scale(self):
        # The convolution renormalizes to conserve total flux; the
        # recovered amplitude must stay near the injected value (the
        # broadened star still carries the same total flux).
        det, _, f_hat, _, err_str, _ = self._run_worker(0.1)
        assert err_str is None
        assert np.isfinite(f_hat)
        assert f_hat == pytest.approx(5.0e4, rel=0.2)

    def test_zero_frac_is_legacy(self):
        det0, _, f0, _, _, _ = self._run_worker(0.0)
        assert np.isfinite(f0)


class TestAbsoluteDepthFalsification:
    """The absolute-depth check the suite was missing: the reported m50
    must match the 50% completeness crossing derived WITHOUT the
    module's depth machinery.  On iid Gaussian noise with the source
    Poisson term and gate calibration disabled, the fixed-centroid WLS
    flux variance is the textbook two-parameter weighted-fit result
        Var(F) = sigma^2 * N / (N*Sum(p^2) - (Sum p)^2)
    over the worker's stamp window (half = ceil(scale*FWHM), +1px
    trailing edge), so the true crossing is F* = t*sqrt(Var(F)).  This
    test computes F* itself and compares mag(F*) with the reported
    limit.  Tolerance is dominated by Monte-Carlo interpolation error
    (~24 reps/mag) plus small residual terms the formula does not model
    (jitter-shifted windows, occasional chi2-veto firings); 0.3 mag is
    the honest bound, and it still kills order-unity bugs: a missing
    background term, a broken gate scale, or a factor-of-two sigma_F
    error all move m50 by more than that."""

    def test_reported_m50_matches_independent_wls_crossing(self):
        sigma = 20.0
        fwhm = 5.0
        model = _analytic_psf_for_injection(fwhm, oversampling=2)
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_source_poisson_noise": False,
                "recovery_calibrate_snr": False,
                "uncal_apply": False,
                "inject_target_n_reps": 24,
            }
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            epsf_model=model,
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=np.full((160, 160), sigma),
            n_jobs=1,
            target_is_nondetection=True,
            # Pin the residual to exactly zero so the adopted total-flux
            # bound equals the conditional crossing the formula predicts.
            target_flux=0.0,
            target_flux_err=0.0,
            _return_details=True,
        )
        assert np.isfinite(det["inject_lmag"])

        # Independent crossing: textbook WLS variance on the worker's
        # stamp window at the target pixel (interior, no clipping).
        scale = float(
            yaml["photometry"].get("psf_fit_shape_vfaint_scale_fwhm", 2.0)
        )
        half = int(np.ceil(scale * fwhm))
        x1, x2 = 80 - half, 80 + half + 2
        y1, y2 = 80 - half, 80 + half + 2
        p = _render_epsf_on_cutout(
            model, y2 - y1, x2 - x1, 80.0 - x1, 80.0 - y1, 1.0
        )
        n_pix = p.size
        var_f = (
            sigma * sigma * n_pix
            / (n_pix * float(np.sum(p * p)) - float(np.sum(p)) ** 2)
        )
        f_star = 3.0 * float(np.sqrt(var_f))
        # e-/s on the test config's scale (gain=1, exptime=60);
        # mag() in the module is -2.5*log10 of the e-/s flux.
        m50_true = -2.5 * np.log10(f_star / 60.0)
        assert abs(det["inject_lmag"] - m50_true) < 0.3


class TestPlottedLimitMatchesReported:
    """The completeness figure is drawn after target-stream adoption, so
    the 'adopted limit' line must carry the value actually reported - not
    the pre-adoption annulus crossing.  Previously the figure was saved
    inside the search, before inject_lmag was overwritten by the target
    depth, so the figure and the returned value disagreed."""

    def test_plot_adopted_value_equals_reported(self, tmp_path, monkeypatch):
        captured = {}

        def spy(
            self,
            bracket_steps,
            bisect_steps,
            inject_lmag,
            completeness_target,
            zeropoint,
            recovery_method,
            **kwargs,
        ):
            captured["inject_lmag"] = inject_lmag
            captured["inject_lmag_err"] = kwargs.get("inject_lmag_err")
            captured["adopted_stream"] = kwargs.get("adopted_stream")

        monkeypatch.setattr(Limits, "_plot_completeness", spy)
        yaml = _lim_cfg(
            fpath=str(tmp_path / "x.fits"),
            write_dir=str(tmp_path),
            limiting_magnitude={"inject_target_n_reps": 12},
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=True,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            target_is_nondetection=True,
            target_flux=0.0,
            _return_details=True,
        )
        assert captured, "_plot_completeness was never invoked"
        assert captured["inject_lmag"] == pytest.approx(det["inject_lmag"])
        # The adopted stream tag must be set exactly when adoption happened.
        if np.isfinite(det["inject_lmag_field"]) and (
            det["inject_lmag_field"] != det["inject_lmag"]
        ):
            assert captured["adopted_stream"] == "target"


class TestTargetBoundFlagging:
    """When the target-pixel completeness curve never straddles the target
    on the evaluated grid, the reported target depth is a grid-edge bound
    and must be flagged as such - never a silent interpolated crossing."""

    def test_faint_edge_bound_flagged(self, tmp_path):
        # A quiet patch around the target pixel makes the target stream
        # detect at every evaluated magnitude down to the grid edge: the
        # reported target depth is then a flagged faint-side bound.  The
        # patch must carry genuinely reduced pixel noise, not just a low
        # rms entry: the WLS chi2 veto rejects trials whose realized
        # residuals are inconsistent with the passed noise model.
        rms = np.full((160, 160), 20.0)
        rms[70:91, 70:91] = 5.0
        img = _noise_image()
        img[70:91, 70:91] = np.random.default_rng(8).normal(
            0.0, 5.0, size=(21, 21)
        )
        yaml = _lim_cfg(
            fpath=str(tmp_path / "x.fits"),
            write_dir=str(tmp_path),
            limiting_magnitude={"inject_target_n_reps": 12},
        )
        det = Limits(yaml).get_injected_limit(
            full_image=img,
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=rms,
            n_jobs=1,
            target_is_nondetection=True,
            target_flux=0.0,
            _return_details=True,
        )
        assert det["inject_lmag_target_bounded"] == "faint"
        # The adopted depth is a lower bound on the true target crossing,
        # and inject_lmag_bounded says so.
        assert det["inject_lmag_bounded"] is True

    def test_bright_edge_bound_refused(self, tmp_path):
        # A noisy patch at the target pixel makes the target stream miss
        # at every evaluated magnitude: a "bright" bound is a shallower
        # field edge, not a target depth, and must not be adopted.
        rms = np.full((160, 160), 20.0)
        rms[70:91, 70:91] = 120.0
        yaml = _lim_cfg(
            fpath=str(tmp_path / "x.fits"),
            write_dir=str(tmp_path),
            limiting_magnitude={"inject_target_n_reps": 12},
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=rms,
            n_jobs=1,
            target_is_nondetection=True,
            target_flux=0.0,
            _return_details=True,
        )
        if det["inject_lmag_target_bounded"] == "bright":
            # Adoption refused: the reported limit is the annulus crossing.
            assert not np.isfinite(det["inject_lmag_field"]) or (
                det["inject_lmag"] == pytest.approx(det["inject_lmag_field"])
            )
        assert det["inject_lmag_bounded"] is False


class TestInjectionRecoveryMask:
    """det_rates are classified against completeness_target (not a
    hardcoded 0.5), and non-detections are drawn as limit arrows on the
    1:1 line rather than median points that cannot fail visibly."""

    def _run_plot(self, tmp_path, monkeypatch, completeness_target):
        import matplotlib.figure
        import matplotlib.text

        cfg = _lim_cfg(
            fpath=str(tmp_path / "x.fits"), write_dir=str(tmp_path)
        )
        lim = Limits(cfg)
        bracket = [(-3.0, 0.95, 1.0e3, 1.0e2)]
        bisect = [(-2.0, 0.7, 5.0e2, 8.0e1)]
        saved = []
        real_savefig = matplotlib.figure.Figure.savefig
        monkeypatch.setattr(
            matplotlib.figure.Figure,
            "savefig",
            lambda self, *a, **k: (
                saved.append(self),
                real_savefig(self, *a, **k),
            )[-1],
        )
        lim._plot_injection_recovery(
            bracket,
            bisect,
            -2.2,
            25.0,
            25.0,
            str(tmp_path),
            "x",
            (80.0, 80.0),
            counts_ref=1.0,
            exposure_time=60.0,
            recovery_method="PSF",
            completeness_target=completeness_target,
        )
        fig = saved[0]
        ax = fig.axes[0]
        arrows = [
            t
            for t in ax.texts
            if isinstance(t, matplotlib.text.Annotation) and t.arrow_patch
        ]
        return arrows

    def test_mask_honors_completeness_target(self, tmp_path, monkeypatch):
        # 0.95 and 0.70 recovery fractions: at target 0.5 both are
        # "detected"; at 0.9 the 0.70 magnitude becomes a non-detection
        # and must render as a limit arrow.
        arrows_50 = self._run_plot(tmp_path, monkeypatch, 0.5)
        arrows_90 = self._run_plot(tmp_path, monkeypatch, 0.9)
        assert len(arrows_50) == 0
        assert len(arrows_90) == 1


class TestNoiseModelZScores:
    """The worker's formal flux error must track the realized scatter:
    z = (f_hat - F)/f_err over many trials should have MAD-std ~ 1 when
    the injected noise model matches the error model.  This is the
    decisive check on whether a measured gate-calibration factor below 1
    reflects a real error-model overestimate or a sample-composition
    artifact."""

    @staticmethod
    def _z_scores(poisson, F, n=200):
        yaml = _lim_cfg(
            limiting_magnitude={
                "inject_source_poisson_noise": poisson,
                "recovery_method": "PSF",
            }
        )
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        rms = np.full((60, 60), 10.0)
        zs = []
        for s in range(n):
            rng = np.random.default_rng(2000 + s)
            cutout = rng.normal(0.0, 10.0, size=(60, 60))
            det, _, f_hat, f_err, err_str, _ = _injection_worker(
                (
                    30.0,
                    30.0,
                    F,
                    cutout,
                    2,
                    model,
                    yaml,
                    rms,
                    3.0,
                    3.0,
                    "PSF",
                    F,
                    s,
                )
            )
            assert err_str is None
            if np.isfinite(f_hat) and np.isfinite(f_err) and f_err > 0:
                zs.append((f_hat - F) / f_err)
        return np.asarray(zs)

    @staticmethod
    def _mad_std(z):
        return 1.4826 * float(np.median(np.abs(z - np.median(z))))

    def test_bright_source_with_poisson(self):
        z = self._z_scores(True, 5.0e3)
        assert 0.7 < self._mad_std(z) < 1.3

    def test_faint_source_with_poisson(self):
        z = self._z_scores(True, 5.0e2)
        assert 0.7 < self._mad_std(z) < 1.3


class TestConfigDetectionLimit:
    """limiting_magnitude.detection_limit in the YAML must be honored by
    direct callers that do not pass the detection_limit argument
    (previously the config key was silently ignored - only the function
    argument counted)."""

    def test_config_value_used_when_arg_missing(self, tmp_path):
        yaml = _lim_cfg(
            fpath=str(tmp_path / "x.fits"),
            write_dir=str(tmp_path),
            limiting_magnitude={"detection_limit": 5.0},
        )
        det = Limits(yaml).get_injected_limit(
            full_image=_noise_image(),
            position=(80.0, 80.0),
            initialGuess=-3.5,
            detection_limit=None,
            plot=False,
            background_rms=np.full((160, 160), 20.0),
            n_jobs=1,
            _return_details=True,
        )
        assert det["snr_limit"] == pytest.approx(5.0)


class TestMultiSnrCalibrationPreservation:
    """The multi-S/N driver must keep ONE error convention across all
    thresholds.  Only the primary (first) run draws fresh trials and can
    measure the empirical uncertainty factor; later primed runs reuse
    those trials.  Regression pin for a real-frame defect (SN2024pba
    2025-02-09): the last primed run reset ``self.last_uncal`` to None,
    so main.py never scaled the delivered error columns, and the
    secondary threshold was gated on raw (uncalibrated) S/N, producing
    ``limiting_mag_3s2n == limiting_mag_5s2n`` on frames with a strong
    calibration factor."""

    @staticmethod
    def _fake_result(k):
        return SimpleNamespace(
            calibration_factor=k,
            n_sources=9999,
            z_mad_std=k,
            bias_frac=0.0,
            fraction_within_1sigma=0.68,
            fraction_within_2sigma=0.95,
            shrink_safe=True,
            to_dict=lambda: {"calibration_factor": k},
        )

    def _run_multi(self, monkeypatch, k_fake=1.3, scorr=False):
        import autophot.analysis.uncertainty_calibration as uc

        monkeypatch.setattr(
            uc,
            "calibrate_uncertainties",
            lambda *a, **k: self._fake_result(k_fake),
        )
        yaml = _lim_cfg(
            limiting_magnitude={
                "snr_thresholds": [3.0, 5.0],
                "report_all_limits": True,
                "uncal_min_sources": 10,
                "uncal_factor_clip": [0.5, 2.0],
            }
        )
        lim = Limits(yaml)
        lim.target_uses_scorr_variance = scorr
        img = _noise_image()
        res = lim.get_injected_limits_multi_snr(
            full_image=img,
            position=(80.0, 80.0),
            initialGuess=-3.5,
            snr_thresholds=[3.0, 5.0],
            plot=False,
            background_rms=np.full_like(img, 20.0),
            n_jobs=1,
        )
        return lim, res

    def test_primary_calibration_survives_primed_runs(self, monkeypatch):
        k_fake = 1.3
        lim, res = self._run_multi(monkeypatch, k_fake)
        # The primary run's calibration must survive the later primed run:
        # previously the last run reset last_uncal to None and main.py
        # could no longer scale the delivered error columns.
        assert lim.last_uncal is not None
        assert float(lim.last_uncal["result"].calibration_factor) == pytest.approx(
            k_fake
        )
        # Both thresholds share the primary's gate factor: the secondary
        # (primed) run must inherit the calibration instead of re-gating
        # the same trials on raw S/N.
        assert res["snr_3.0"]["snr_gate_factor"] == pytest.approx(k_fake)
        assert res["snr_5.0"]["snr_gate_factor"] == pytest.approx(k_fake)
        # One error convention: a stricter S/N threshold cannot give a
        # deeper (fainter) limit than a looser one.
        assert res["snr_3.0"]["valid"] and res["snr_5.0"]["valid"]
        assert res["snr_5.0"]["limiting_mag"] <= res["snr_3.0"]["limiting_mag"]

    def test_no_calibration_keeps_raw_gates(self, monkeypatch):
        # When the primary measures no usable factor, all thresholds stay
        # on the raw gate and the driver must not fabricate a calibration.
        import autophot.analysis.uncertainty_calibration as uc

        monkeypatch.setattr(
            uc,
            "calibrate_uncertainties",
            lambda *a, **k: self._fake_result(3.5),  # outside the [0.5, 2.0] clip
        )
        yaml = _lim_cfg(
            limiting_magnitude={
                "snr_thresholds": [3.0, 5.0],
                "report_all_limits": True,
                "uncal_min_sources": 10,
                "uncal_factor_clip": [0.5, 2.0],
            }
        )
        lim = Limits(yaml)
        img = _noise_image()
        res = lim.get_injected_limits_multi_snr(
            full_image=img,
            position=(80.0, 80.0),
            initialGuess=-3.5,
            snr_thresholds=[3.0, 5.0],
            plot=False,
            background_rms=np.full_like(img, 20.0),
            n_jobs=1,
        )
        # The out-of-clip factor was refused for the gate, and the driver
        # must not restore a factor that was never applied.
        assert res["snr_3.0"]["snr_gate_factor"] == pytest.approx(1.0)
        assert res["snr_5.0"]["snr_gate_factor"] == pytest.approx(1.0)
        assert lim.last_uncal is not None  # measured but refused
        assert float(lim.last_uncal["result"].calibration_factor) == pytest.approx(
            3.5
        )

    @pytest.mark.parametrize('scorr, factor, expected', [(True, 0.9, 0.9), (False, 0.9, 0.9), (True, 1.3, 1.3)])
    def test_scorr_target_calibration(self, monkeypatch, scorr, factor, expected):
        lim, res = self._run_multi(monkeypatch, factor, scorr=scorr)
        assert lim.last_uncal['result'].calibration_factor == pytest.approx(factor)
        for key in ('snr_3.0', 'snr_5.0'):
            assert res[key]['snr_gate_factor'] == pytest.approx(expected)


class TestRejectReasonTags:
    """Pre-gate rejections must carry a ``_reject`` reason in the extras
    slot so callers can separate unusable sites (masked/invalid pixels)
    from true fitter failures -- the two used to be reported identically
    as "no photometry result"."""

    def _worker_args(self, cutout):
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        yaml = _lim_cfg(
            limiting_magnitude={"inject_source_poisson_noise": False}
        )
        rms = np.full_like(cutout, 10.0)
        return (
            30.0,
            30.0,
            1.0e3,
            cutout,
            2,
            model,
            yaml,
            rms,
            3.0,
            3.0,
            "PSF",
            1.0e3,
            7,
        )

    def test_masked_psf_support_tags_invalid_psf_support(self):
        # >10% of the PSF support on NaN pixels -> site rejection tag.
        rng = np.random.default_rng(3)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        cutout[:, 20:42] = np.nan  # masked band crossing the center
        det, _, f_hat, _, err_str, gates = _injection_worker(
            self._worker_args(cutout)
        )
        assert not det and err_str is None
        assert gates == {"_reject": "invalid_psf_support"}

    def test_all_nan_cutout_tags_invalid_psf_support(self):
        # The support check runs before the all-NaN-stamp check, so a
        # fully NaN cutout still reports the support reason.
        cutout = np.full((60, 60), np.nan)
        det, _, _, _, err_str, gates = _injection_worker(
            self._worker_args(cutout)
        )
        assert not det and err_str is None
        assert gates == {"_reject": "invalid_psf_support"}

    def test_clean_site_has_no_reject_tag(self):
        rng = np.random.default_rng(3)
        cutout = rng.normal(0.0, 10.0, size=(60, 60))
        det, _, f_hat, _, err_str, gates = _injection_worker(
            self._worker_args(cutout)
        )
        assert err_str is None
        assert isinstance(gates, dict) and "_reject" not in gates
        assert det and np.isfinite(f_hat)
