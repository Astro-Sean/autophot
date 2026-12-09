"""Unit tests for the matched-filter significance map (photometry/mf_map.py).

The MF map is the backend-agnostic S_corr-equivalent detection product:
a PSF-correlated, variance-weighted scan statistic that must be ~N(0,1)
on white noise.  These tests cover the map's noise calibration,
injected-source recovery, NaN/mask handling (including the FFT-ringing
support floor), the astrometric-noise variance term, dipole
cancellation, and the tail-fraction helpers that feed ``mf_map_pfalse``.
"""

from __future__ import annotations

import numpy as np
import pytest

from autophot.photometry.mf_map import (
    kernel_resel_area,
    matched_filter_snr_map,
    map_tail_fraction,
    map_target_stats,
    map_value_at,
)


def _gaussian_kernel(sigma_pix=1.5, half=7):
    k = np.arange(-half, half + 1)
    yy, xx = np.meshgrid(k, k, indexing="ij")
    p = np.exp(-0.5 * (yy**2 + xx**2) / sigma_pix**2)
    return p / p.sum()


def _stamp(data, y0, x0, amp, p):
    """Add amp * kernel p centred at (y0, x0)."""
    h = (p.shape[0] - 1) // 2
    data[y0 - h : y0 + h + 1, x0 - h : x0 + h + 1] += amp * p


class TestNoiseCalibration:
    def test_white_noise_is_unit_normal(self):
        rng = np.random.default_rng(11)
        sigma = 2.5
        data = rng.normal(0.0, sigma, (101, 101))
        snr, amp, kh = matched_filter_snr_map(data, sigma, _gaussian_kernel())
        assert np.isfinite(snr).all()
        interior = snr[kh:-kh, kh:-kh]
        # Neighbouring pixels are ~0.9-correlated through the kernel, so
        # the effective sample size is ~30x smaller than the pixel count;
        # tolerances use that correlated-sample standard error.
        assert abs(np.mean(interior)) < 0.2
        assert 0.85 < np.std(interior) < 1.15

    def test_scalar_and_map_sigma_equivalent(self):
        rng = np.random.default_rng(12)
        sigma = 1.7
        data = rng.normal(0.0, sigma, (61, 61))
        p = _gaussian_kernel()
        s1, a1, _ = matched_filter_snr_map(data, sigma, p)
        s2, a2, _ = matched_filter_snr_map(
            data, np.full_like(data, sigma), p
        )
        np.testing.assert_allclose(s1, s2, equal_nan=True)
        np.testing.assert_allclose(a1, a2, equal_nan=True)


class TestSourceRecovery:
    def test_injected_point_source_recovered(self):
        rng = np.random.default_rng(22)
        sigma = 1.0
        data = rng.normal(0.0, sigma, (101, 101))
        p = _gaussian_kernel()
        y0, x0 = 50, 50
        # For a PSF-shaped injection the MF significance at the source
        # pixel is A*sqrt(sum p^2)/sigma with unit variance.
        expected = 12.0
        p2 = np.sqrt(np.sum(p**2))
        amp = expected * sigma / p2
        _stamp(data, y0, x0, amp, p)
        snr, amp_map, kh = matched_filter_snr_map(data, sigma, p)
        assert abs(snr[y0, x0] - expected) < 1.5
        peak = np.unravel_index(np.argmax(snr), snr.shape)
        assert abs(peak[0] - y0) <= 1 and abs(peak[1] - x0) <= 1
        # amp error at the source pixel is 1/sqrt(den2) = sigma/sqrt(sum p^2).
        assert abs(amp_map[y0, x0] - amp) < 5.0 * sigma / p2


class TestMaskHandling:
    def test_nan_hole_does_not_propagate(self):
        rng = np.random.default_rng(33)
        sigma = 1.0
        data = rng.normal(0.0, sigma, (101, 101))
        yy, xx = np.mgrid[0:101, 0:101]
        hole = (yy - 30) ** 2 + (xx - 30) ** 2 <= 15.0**2
        data[hole] = np.nan
        p = _gaussian_kernel()
        snr, amp, kh = matched_filter_snr_map(data, sigma, p)
        assert np.isfinite(snr).all()
        # Deep inside the hole (every kernel tap masked) the filter has
        # no support; FFT ringing must not manufacture a spike there --
        # the relative den2 floor forces an exact 0.
        inner = (yy - 30) ** 2 + (xx - 30) ** 2 <= 5.0**2
        assert np.all(snr[inner] == 0.0)
        assert np.isnan(amp[inner]).all()

    def test_explicit_mask_same_support_semantics(self):
        rng = np.random.default_rng(44)
        sigma = 1.0
        data = rng.normal(0.0, sigma, (101, 101))
        yy, xx = np.mgrid[0:101, 0:101]
        hole = (yy - 70) ** 2 + (xx - 70) ** 2 <= 15.0**2
        p = _gaussian_kernel()
        snr, amp, kh = matched_filter_snr_map(data, sigma, p, mask=hole)
        assert np.isfinite(snr).all()
        inner = (yy - 70) ** 2 + (xx - 70) ** 2 <= 5.0**2
        assert np.all(snr[inner] == 0.0)
        assert np.isnan(amp[inner]).all()

    def test_nonpositive_sigma_masked(self):
        rng = np.random.default_rng(45)
        data = rng.normal(0.0, 1.0, (41, 41))
        sigma = np.ones_like(data)
        sigma[10:20, 10:20] = 0.0
        sigma[30, 30] = np.nan
        snr, amp, kh = matched_filter_snr_map(data, sigma, _gaussian_kernel())
        assert np.isfinite(snr).all()


class TestAstrometricNoise:
    def test_gradient_term_deweights_source(self):
        rng = np.random.default_rng(55)
        sigma = 1.0
        data = rng.normal(0.0, sigma, (101, 101))
        p = _gaussian_kernel()
        y0, x0 = 50, 50
        _stamp(data, y0, x0, 20.0 * sigma / np.sqrt(np.sum(p**2)), p)
        snr0, _, _ = matched_filter_snr_map(data, sigma, p)
        assert snr0[y0, x0] > 10.0
        # Reference image whose steep intensity gradient covers the
        # source: sigma_ast^2 |grad I|^2 inflates the variance over the
        # source's core and the statistic must drop.
        gradient_image = np.zeros_like(data)
        _stamp(gradient_image, y0, x0 + 2, 3000.0, p)
        snr_ast, _, _ = matched_filter_snr_map(
            data,
            sigma,
            p,
            sigma_ast_xy=(0.5, 0.5),
            gradient_image=gradient_image,
        )
        assert np.isfinite(snr_ast).all()
        assert snr_ast[y0, x0] < 0.5 * snr0[y0, x0]

    def test_isolated_nan_in_gradient_keeps_neighbours(self):
        # A NaN in gradient_image propagates through the central
        # difference into gx/gy at its neighbours; those pixels must
        # lose the variance inflation, not their weight (the old code
        # let the NaN reach var and masked them).
        sigma = 1.0
        data = np.zeros((51, 51))
        y0, x0 = 25, 25
        data[y0, x0] = 20.0  # delta-function source next to the NaN
        p = _gaussian_kernel()
        gradient_image = np.zeros_like(data)
        gradient_image[y0, x0 + 1] = np.nan
        snr, amp, _ = matched_filter_snr_map(
            data,
            sigma,
            p,
            sigma_ast_xy=(0.5, 0.5),
            gradient_image=gradient_image,
        )
        assert np.isfinite(snr).all()
        # If the delta's pixel had been masked the statistic at the
        # source position would be exactly 0.
        assert snr[y0, x0] > 1.0


class TestDipole:
    def test_symmetric_dipole_cancels_at_centre(self):
        # A +/- misregistration dipole is antisymmetric about its
        # centre; the symmetric matched filter cancels it there while
        # the lobes stay significant off-centre.
        sigma = 1.0
        data = np.zeros((51, 51))
        p = _gaussian_kernel()
        y0, x0 = 25, 25
        amp = 30.0 * sigma / np.sqrt(np.sum(p**2))
        _stamp(data, y0, x0 - 2, amp, p)
        _stamp(data, y0, x0 + 2, -amp, p)
        snr, _, _ = matched_filter_snr_map(data, sigma, p)
        assert abs(snr[y0, x0]) < 1.0
        assert max(abs(snr[y0, x0 - 2]), abs(snr[y0, x0 + 2])) > 5.0


class TestTailFraction:
    def test_nan_value_returns_nan_not_small_fraction(self):
        # The old code compared v >= nan (all False) and returned
        # 1/(n+1) -- a spuriously tiny FAP for a missing value.
        m = np.random.default_rng(5).normal(size=(51, 51))
        valid = np.ones_like(m, dtype=bool)
        p_false, n = map_tail_fraction(m, np.nan, valid)
        assert not np.isfinite(p_false)
        assert n == m.size

    def test_no_valid_pixels(self):
        m = np.full((11, 11), np.nan)
        valid = np.ones_like(m, dtype=bool)
        p_false, n = map_tail_fraction(m, 5.0, valid)
        assert not np.isfinite(p_false)
        assert n == 0

    def test_dominant_value_gives_minimum_fraction(self):
        m = np.zeros((21, 21))
        valid = np.ones_like(m, dtype=bool)
        p_false, n = map_tail_fraction(m, 50.0, valid)
        assert n == 441
        assert p_false == pytest.approx(1.0 / 442.0)


class TestTargetStats:
    def test_out_of_bounds_position(self):
        m = np.random.default_rng(6).normal(size=(101, 101))
        stats = map_target_stats(
            m, -5.0, 50.0, r_in=5.0, r_out=40.0, min_valid=1
        )
        assert not np.isfinite(stats["value"])
        assert not np.isfinite(stats["p_false"])
        assert not np.isfinite(stats["pfalse_lo"])
        assert not np.isfinite(stats["pfalse_hi"])
        assert stats["n_valid"] > 0
        assert np.isfinite(stats["null_width"])

    def test_annulus_tail_fraction_measured(self):
        rng = np.random.default_rng(7)
        m = rng.normal(size=(121, 121))
        m[60, 60] = 30.0  # target pixel far above the null
        stats = map_target_stats(
            m, 60.0, 60.0, r_in=15.0, r_out=45.0, edge=7, min_valid=50
        )
        assert stats["value"] == pytest.approx(30.0)
        assert np.isfinite(stats["p_false"])
        assert stats["p_false"] < 0.01
        assert stats["n_valid"] > 1000

    def test_sparse_null_keeps_diagnostics_but_not_tail_fraction(self):
        rng = np.random.default_rng(9)
        m = rng.normal(size=(101, 101))
        stats = map_target_stats(
            m,
            50.0,
            50.0,
            r_in=10.0,
            r_out=35.0,
            min_valid=10**9,
        )
        assert stats["n_valid"] > 0
        assert stats["n_eff"] > 0
        assert np.isfinite(stats["null_width"])
        assert np.isfinite(stats["z_cal"])
        assert not np.isfinite(stats["p_false"])
        assert not np.isfinite(stats["pfalse_lo"])
        assert not np.isfinite(stats["pfalse_hi"])

    def test_scan_symmetric_null_inflates_noise_peak_tail_fraction(self):
        # A noise-only MF scan map contains occasional z~4 local maxima.
        # At a fixed position this peak is rare in the annulus, but the
        # target fit is itself a local scan maximum; the null must be
        # given the same positional freedom.  The maximum-filtered null
        # dilates the other noise peaks in the annulus, so their tail
        # count -- and therefore p_false -- rises substantially.
        rng = np.random.default_rng(35)
        data = rng.normal(0.0, 1.0, (171, 171))
        p = _gaussian_kernel()
        m, _, kh = matched_filter_snr_map(data, 1.0, p)
        x0, y0 = 90, 85
        assert m[y0, x0] == pytest.approx(3.9310723415739064)
        assert m[y0, x0] == pytest.approx(
            np.max(m[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3])
        )

        fixed = map_target_stats(
            m,
            float(x0),
            float(y0),
            r_in=15.0,
            r_out=55.0,
            edge=kh,
            min_valid=50,
            scan_radius=0.0,
        )
        scanned = map_target_stats(
            m,
            float(x0),
            float(y0),
            r_in=15.0,
            r_out=55.0,
            edge=kh,
            min_valid=50,
            scan_radius=2.0,
        )
        assert fixed["p_false"] == pytest.approx(0.0002277644915157727)
        assert scanned["p_false"] > 5.0 * fixed["p_false"]
        assert scanned["n_valid"] == fixed["n_valid"]
        assert scanned["null_width"] == pytest.approx(fixed["null_width"])

    def test_kernel_resel_area_gaussian(self):
        # In two dimensions a unit-sum Gaussian of dispersion sigma has
        # sum(p^2) ~= 1/(4*pi*sigma^2), so A_resel ~= 4*pi*sigma^2.
        assert kernel_resel_area(_gaussian_kernel(sigma_pix=1.0, half=6)) == (
            pytest.approx(4.0 * np.pi, rel=0.2)
        )
        assert not np.isfinite(kernel_resel_area(np.zeros((5, 5))))

    def test_zero_support_pixels_excluded_from_null(self):
        # Deep inside a NaN hole every kernel tap is zero-weight and the
        # MF map is exactly zero.  Those are support artifacts, not null
        # noise measurements, and must not count as independent trials.
        rng = np.random.default_rng(33)
        data = rng.normal(0.0, 1.0, (101, 101))
        yy, xx = np.mgrid[0:101, 0:101]
        hole = (yy - 30) ** 2 + (xx - 30) ** 2 <= 15.0**2
        data[hole] = np.nan
        p = _gaussian_kernel()
        m, _, kh = matched_filter_snr_map(data, 1.0, p)

        x0 = y0 = 60.0
        r_in, r_out = 10.0, 45.0
        rr = np.hypot(xx - x0, yy - y0)
        annulus = (rr >= r_in) & (rr <= r_out)
        annulus[:kh, :] = False
        annulus[-kh:, :] = False
        annulus[:, :kh] = False
        annulus[:, -kh:] = False
        finite_annulus = annulus & np.isfinite(m)
        zero_support = annulus & (m == 0.0)
        nonzero_finite = finite_annulus & (m != 0.0)
        assert np.count_nonzero(zero_support) > 100

        stats = map_target_stats(
            m, x0, y0, r_in=r_in, r_out=r_out, edge=kh, min_valid=50
        )
        assert stats["n_valid"] == np.count_nonzero(nonzero_finite)
        assert stats["n_valid"] < np.count_nonzero(finite_annulus)

    def test_pfalse_bounds_order_and_widen_with_correlation(self):
        rng = np.random.default_rng(7)
        m = rng.normal(size=(121, 121))
        m[60, 60] = 0.5  # a typical mid-tail statistic, not an extreme
        stats_1 = map_target_stats(
            m,
            60.0,
            60.0,
            r_in=15.0,
            r_out=45.0,
            edge=7,
            min_valid=50,
            resel_area=1.0,
        )
        stats_4 = map_target_stats(
            m,
            60.0,
            60.0,
            r_in=15.0,
            r_out=45.0,
            edge=7,
            min_valid=50,
            resel_area=4.0,
        )
        assert (
            stats_1["pfalse_lo"]
            <= stats_1["p_false"]
            <= stats_1["pfalse_hi"]
        )
        assert stats_4["n_eff"] == pytest.approx(stats_1["n_eff"] / 4.0)
        width_1 = stats_1["pfalse_hi"] - stats_1["pfalse_lo"]
        width_4 = stats_4["pfalse_hi"] - stats_4["pfalse_lo"]
        assert width_4 > 1.5 * width_1

    def test_z_cal_tracks_inverse_null_width(self):
        rng = np.random.default_rng(8)
        base = rng.normal(size=(101, 101))
        wide = 2.0 * base
        # Keep the target statistic fixed while doubling only the null
        # width (the centre pixel is outside the null annulus).
        base[50, 50] = 4.0
        wide[50, 50] = 4.0
        narrow_stats = map_target_stats(
            base, 50.0, 50.0, r_in=10.0, r_out=40.0, min_valid=50
        )
        wide_stats = map_target_stats(
            wide, 50.0, 50.0, r_in=10.0, r_out=40.0, min_valid=50
        )
        assert wide_stats["null_width"] == pytest.approx(
            2.0 * narrow_stats["null_width"], rel=1e-12
        )
        assert wide_stats["z_cal"] == pytest.approx(
            0.5 * narrow_stats["z_cal"], rel=1e-12
        )


class TestSignConvention:
    def test_negative_source_scores_positive_on_flipped_map(self):
        # Inverted fits (negative residuals, e.g. a fading transient)
        # are scored on -S by psf.py, so a genuine negative source must
        # come back with positive significance and a small tail
        # fraction -- otherwise Criterion 6 vetoes it with p_false ~ 1.
        rng = np.random.default_rng(77)
        sigma = 1.0
        data = rng.normal(0.0, sigma, (121, 121))
        p = _gaussian_kernel()
        y0, x0 = 60, 60
        _stamp(data, y0, x0, -12.0 * sigma / np.sqrt(np.sum(p**2)), p)
        snr, _, kh = matched_filter_snr_map(data, sigma, p)
        assert snr[y0, x0] < -8.0
        stats = map_target_stats(
            -snr,
            float(x0),
            float(y0),
            r_in=15.0,
            r_out=45.0,
            edge=kh,
            min_valid=50,
        )
        assert stats["value"] > 8.0
        assert np.isfinite(stats["p_false"]) and stats["p_false"] < 0.05


class TestInjectionTrialMapStats:
    """Injection/recovery trials reproduce the production MF-map
    statistics: the scan statistic is linear in the data, so a trial map
    is ``z_frame + z_stamp`` and the shared detection gate's map rescue
    leg / map-FAP veto are exercised identically to the real target fit.
    """

    def _kernel(self, sigma_pix=2.0, half=9):
        k = np.arange(-half, half + 1)
        yy, xx = np.meshgrid(k, k, indexing="ij")
        p = np.exp(-0.5 * (yy**2 + xx**2) / sigma_pix**2)
        return p / p.sum()

    def _frame(self, sigma=1.0, seed=21, shape=(160, 160)):
        rng = np.random.default_rng(seed)
        img = rng.normal(0.0, sigma, shape)
        rms = np.full(shape, sigma)
        p = self._kernel()
        z_map, _amp, kh = matched_filter_snr_map(img, rms, p)
        return img, rms, p, z_map, kh

    def _ctx(self, rms, p, z_map, kh, img_origin=(50, 50), map_origin=(5, 5)):
        # Mirror get_injected_limit's enlarged map cutout: the image
        # cutout is img[50:110, 50:110]; the map cutout is the 150x150
        # block starting at (5, 5).  Both share the full-frame pixel
        # grid, so the image->map offset is origin_img - origin_map.
        my, mx = map_origin
        oy, ox = img_origin
        return {
            "z_frame": np.asarray(z_map[my : my + 150, mx : mx + 150], float),
            "rms": np.asarray(rms[my : my + 150, mx : mx + 150], float),
            "mask": None,
            "kernel": p,
            "dx": float(ox - mx),
            "dy": float(oy - my),
            "r_in": 15.0,
            "r_out": 40.0,
            "edge": int(kh),
            "min_valid": 200,
            "scan_radius": 1.5,
            "resel_area": float(kernel_resel_area(p)),
        }

    def _yaml(self):
        return {
            "fwhm": 5.0,
            "scale": 25.0,
            "gain": 1.0,
            "exposure_time": 60.0,
            "read_noise": 0.0,
            "imageFilter": "w",
            "photometry": {
                "aperture_radius": 8.0,
                "crowded_field": False,
                "enforce_nonnegative_local_background": False,
                "psf_fit_shape_vfaint_scale_fwhm": 2.0,
            },
            "limiting_magnitude": {
                "recovery_method": "PSF",
                "inject_source_poisson_noise": False,
            },
        }

    def _worker(self, img, rms, model, ctx, F_amp, x=30.0, y=30.0,
                snr_limit=3.0, seed=7):
        from autophot.analysis.limits import _injection_worker

        cutout = np.asarray(img[50:110, 50:110], float)
        rms_c = np.asarray(rms[50:110, 50:110], float)
        args = (
            x, y, F_amp, cutout, 2, model, self._yaml(), rms_c,
            snr_limit, 3.0, "PSF", float(F_amp), seed,
        )
        if ctx is not None:
            args = args + (ctx,)
        return _injection_worker(args)

    def test_bright_source_map_stats_match_real_map(self):
        # The worker's mf_map_snr must equal the statistic a production
        # map would measure on the same injected frame -- the strongest
        # check that z_frame + z_stamp reproduces the real map.
        from autophot.analysis.limits import (
            _analytic_psf_for_injection,
            _render_epsf_on_cutout,
        )

        sigma = 1.0
        img, rms, p, z_map, kh = self._frame(sigma=sigma)
        ctx = self._ctx(rms, p, z_map, kh)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        F_amp = 2.0e4
        det, _b, f_hat, _fe, err_str, gates = self._worker(
            img, rms, model, ctx, F_amp
        )
        assert err_str is None
        assert det
        assert isinstance(gates, dict)
        assert gates["mf_map_snr"] > 10.0
        assert np.isfinite(gates["mf_map_pfalse"])
        assert gates["mf_map_pfalse"] < 0.05
        assert gates["mf_map_zcal"] > 5.0
        assert gates["mf_map_nvalid"] > 1000
        assert np.isfinite(gates["mf_map_neff"])
        assert np.isfinite(gates["mf_map_pfalse_lo"])
        assert np.isfinite(gates["mf_map_pfalse_hi"])

        # Rebuild the injected frame and its true map: the injected
        # stamp equals the worker's psf_img (Poisson noise disabled).
        stamp = _render_epsf_on_cutout(model, 60, 60, 30.0, 30.0, F_amp)
        img_inj = img.copy()
        img_inj[50:110, 50:110] += stamp
        z_true, _a_true, _ = matched_filter_snr_map(img_inj, rms, p)
        expected = map_value_at(z_true, 80.0, 80.0)
        assert gates["mf_map_snr"] == pytest.approx(expected, abs=0.02)

    def test_zero_amp_control_scores_frame_only(self):
        from autophot.analysis.limits import _analytic_psf_for_injection

        img, rms, p, z_map, kh = self._frame()
        ctx = self._ctx(rms, p, z_map, kh)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        _d, _b, _f, _fe, err_str, gates = self._worker(
            img, rms, model, ctx, 0.0
        )
        assert err_str is None
        # F_amp=0 -> z_stamp = 0 -> stats are the bare frame values at
        # the evaluation position (map coords = image + 45).
        assert np.isfinite(gates["mf_map_snr"])
        assert abs(gates["mf_map_snr"]) < 3.0
        assert gates["mf_map_snr"] == pytest.approx(
            map_value_at(ctx["z_frame"], 75.0, 75.0), abs=1e-9
        )
        assert np.isfinite(gates["mf_map_pfalse"])
        assert gates["mf_map_nvalid"] > 0
        assert np.isfinite(gates["mf_map_zcal"])

    def test_no_map_leaves_fields_absent(self):
        from autophot.analysis.limits import _analytic_psf_for_injection

        img, rms, p, z_map, kh = self._frame()
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        det, _b, _f, _fe, err_str, gates = self._worker(
            img, rms, model, None, 2.0e4
        )
        assert err_str is None
        assert isinstance(gates, dict)
        for key in (
            "mf_map_snr",
            "mf_map_pfalse",
            "mf_map_nvalid",
            "mf_map_neff",
            "mf_map_zcal",
            "mf_map_pfalse_lo",
            "mf_map_pfalse_hi",
        ):
            assert key not in gates
        # Gate decision identical to an explicit None ctx.
        ctx_none = self._ctx(rms, p, z_map, kh)
        det2, *_rest = self._worker(img, rms, model, ctx_none, 2.0e4)
        assert det2 == det

    def test_map_rescue_leg_fires_below_snr_gate(self):
        # A marginal source failing the photometric S/N gate is promoted
        # by the scan-map rescue leg (mf_map_zcal floor + pfalse_hi cap)
        # exactly as production rows are; without a map it stays missed.
        from autophot.analysis.limits import _analytic_psf_for_injection

        img, rms, p, z_map, kh = self._frame()
        ctx = self._ctx(rms, p, z_map, kh)
        model = _analytic_psf_for_injection(5.0, oversampling=2)
        # z ~ 0.14 * F_amp / sigma: F=100 gives mf_map_snr ~ 14 while the
        # photometric WLS S/N (~14) is far below the raised gate.
        det_map, _b, _f, _fe, err_str, gates = self._worker(
            img, rms, model, ctx, 100.0, snr_limit=50.0
        )
        assert err_str is None
        assert gates["mf_map_zcal"] >= 5.0
        assert gates["mf_map_pfalse_hi"] <= 0.10
        assert det_map
        det_nom, _b, _f, _fe, err_str, _g = self._worker(
            img, rms, model, None, 100.0, snr_limit=50.0
        )
        assert err_str is None
        assert not det_nom

    def test_trial_mf_stats_helper_rejects_bad_inputs(self):
        from autophot.analysis.limits import _trial_mf_stats

        img, rms, p, z_map, kh = self._frame()
        zf = np.asarray(z_map[5:155, 5:155], float)
        stamp = np.zeros((60, 60))
        stamp[30, 30] = 100.0
        stats = _trial_mf_stats(
            zf, stamp, (45.0, 45.0), rms[5:155, 5:155], p, 75.0, 75.0,
            r_in=15.0, r_out=40.0, edge=kh, min_valid=200,
            scan_radius=1.5, resel_area=kernel_resel_area(p),
        )
        assert stats is not None
        assert np.isfinite(stats["value"]) and stats["value"] > 3.0
        # No weights -> no statistics.
        assert (
            _trial_mf_stats(
                zf, stamp, (45.0, 45.0), None, p, 75.0, 75.0,
                r_in=15.0, r_out=40.0,
            )
            is None
        )
        # Shape-mismatched weights -> no statistics.
        assert (
            _trial_mf_stats(
                zf, stamp, (45.0, 45.0), np.ones((10, 10)), p, 75.0, 75.0,
                r_in=15.0, r_out=40.0,
            )
            is None
        )
        # Stamp entirely outside the map cutout -> no statistics.
        assert (
            _trial_mf_stats(
                zf, stamp, (400.0, 400.0), 1.0, p, 75.0, 75.0,
                r_in=15.0, r_out=40.0,
            )
            is None
        )

    def test_get_injected_limit_runs_with_map(self):
        # End-to-end: the enlarged map/rms cutout extraction, the shared
        # context and the serial worker path must all run cleanly when a
        # frame map is supplied -- including the F_amp=0 controls.
        from autophot.analysis.limits import Limits

        img, rms, p, z_map, kh = self._frame(sigma=20.0)
        yaml = {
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
                "inject_final_n_sites": 12,
                "inject_candidate_n_sites": 0,
                "injection_jitter_repetitions": 1,
                "m50_bootstrap_n": 0,
                "completeness_solver": "bisect",
                "uncal_from_injections": False,
                "uncal_apply": False,
                "plot_injection_recovery": False,
            },
        }
        det = Limits(yaml).get_injected_limit(
            full_image=img,
            position=(80.0, 80.0),
            epsf_model=None,
            initialGuess=-3.5,
            detection_limit=3.0,
            plot=False,
            background_rms=rms,
            n_jobs=1,
            _return_details=True,
            mf_map=z_map,
            mf_map_kernel=p,
            mf_map_resel_area=kernel_resel_area(p),
            mf_map_edge=kh,
        )
        assert np.isfinite(det["inject_lmag"])
