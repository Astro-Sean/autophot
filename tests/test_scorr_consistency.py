"""Consistency tests for the per-pixel significance machinery.

Covers the shared direct-difference significance used by the
kernel-convolution backends (``autophot/subtraction/significance.py``):
variance propagation through the realised SFFT kernel or the empirical
blank-sky budget, the coherent astrometric term on the matched
reference, the atomic score products, the matched-reference handoff to
the matched-filter map, and the corresponding coherent numerator term in
``matched_filter_snr_map`` plus its injection-trial factor.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astropy.io import fits
from astropy.wcs import WCS

import autophot.subtraction.templates as templates_mod
from autophot.subtraction.significance import (
    _astrometric_noise_axis,
    _astrometric_variance,
    _convolve_variance,
    _direct_diff_significance,
    _finite_gradient_xy,
    _load_sfft_matching_kernel,
    photometric_bkg_error,
    residual_reweighted_error,
    scorr_variance_bkg_map,
)
from autophot.subtraction.templates import Templates
from autophot.photometry.mf_map import mf_amplitude_at, matched_filter_snr_map
from autophot.analysis.limits import _trial_mf_stats


SEED = 421
SHAPE = (128, 128)
COMMON = [(30, 30, 2000.0), (60, 60, 3000.0), (90, 40, 1500.0)]
TRANSIENT = (80, 80, 1000.0)


def _gauss_psf(sigma: float, size: int = 31) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-0.5 * (ax[None, :] ** 2 + ax[:, None] ** 2) / sigma ** 2)
    return g / g.sum()


def _make_image(seed, shape, psf, sources, noise_sig):
    rng = np.random.default_rng(seed)
    img = rng.normal(0.0, noise_sig, shape)
    s = psf.shape[0] // 2
    for (x, y, f) in sources:
        img[y - s : y + s + 1, x - s : x + s + 1] += f * psf
    return img


def _wcs_header() -> fits.Header:
    w = WCS(naxis=2)
    w.wcs.crpix = [64.0, 64.0]
    w.wcs.cdelt = [-0.0003, 0.0003]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class TestSharedHelpers:
    def test_axis_radial_fallback_divides_sqrt2(self):
        # ALIGRMS 0.2 (radial) -> 0.2/sqrt(2) per axis.
        assert _astrometric_noise_axis(0.2, floor=0.02) == pytest.approx(
            0.2 / np.sqrt(2.0)
        )
        # Missing/non-finite radial -> floor (floor default 0.02).
        assert _astrometric_noise_axis(np.nan, floor=0.02) == pytest.approx(0.02)
        assert _astrometric_noise_axis(None, floor=0.02) == pytest.approx(0.02)
        # Explicit zero floor is honoured (a measured value still wins).
        assert _astrometric_noise_axis(np.nan, floor=0.0) == pytest.approx(0.0)
        assert _astrometric_noise_axis(0.4, floor=0.0) == pytest.approx(
            0.4 / np.sqrt(2.0)
        )
        # Disabled -> 0.
        assert _astrometric_noise_axis(0.4, enabled=False) == 0.0

    def test_finite_gradient_nan_mask(self):
        img = np.ones((40, 40))
        img[20, 20] = np.nan
        gx, gy = _finite_gradient_xy(img)
        # Derivatives touching the hole are zeroed, not NaN.
        assert np.isfinite(gx).all() and np.isfinite(gy).all()
        assert gx[20, 19] == 0.0 and gx[20, 21] == 0.0 and gx[20, 20] == 0.0
        # Far field of a constant image has identically zero gradient.
        assert gx[10, 10] == 0.0 and gy[10, 10] == 0.0

    def test_masked_hole_makes_no_artificial_gradients(self):
        # A constant sky with a NaN hole: the derivative-masked gradient is
        # zero everywhere, so the astrometric term contributes nothing.
        img = np.full(SHAPE, 500.0)
        img[40:46, 60:66] = np.nan
        v = _astrometric_variance(img, 0.3, 0.3)
        assert float(np.nanmax(v)) == pytest.approx(0.0)

    def test_load_sfft_kernel_missing_returns_none(self, tmp_path):
        spec, note = _load_sfft_matching_kernel(
            str(tmp_path / "nope.fits"), SHAPE
        )
        assert spec is None
        assert note

    def test_load_sfft_kernel_grid_mismatch(self, tmp_path):
        sol = tmp_path / "sol.fits"
        hdr = fits.Header()
        hdr["N0"] = 64  # != nx=128
        hdr["N1"] = 128
        hdr["L0"] = hdr["L1"] = 25
        hdr["DK"] = 0
        hdr["FPQ"] = 0
        fits.writeto(str(sol), np.zeros((1, 25)), hdr, overwrite=True)
        spec, note = _load_sfft_matching_kernel(str(sol), SHAPE)
        assert spec is None
        assert "N0" in note


class TestDirectDiffSignificanceConsistency:
    """Seed-421 unit tests for the shared significance model."""

    def test_sky_offset_invariance(self):
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 1.0, SHAPE)
        diff = sci - tpl
        a, _ = _direct_diff_significance(
            diff, sci, tpl, 1.0, 1.0, 1.0, 1.0, convd_side="REF"
        )
        b, _ = _direct_diff_significance(
            diff, sci + 1000.0, tpl + 1000.0, 1.0, 1.0, 1.0, 1.0,
            convd_side="REF",
        )
        np.testing.assert_allclose(a, b, atol=1e-10)

    def test_native_nan_retained(self):
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 1.0, SHAPE)
        sci[50, 60] = np.nan
        diff = sci - tpl
        scorr, _ = _direct_diff_significance(
            diff, sci, tpl, 1.0, 1.0, 1.0, 1.0, convd_side="REF"
        )
        assert np.isnan(scorr[50, 60])
        # The hole manufactures no extra NaNs around it.
        assert np.isfinite(scorr[48:53, 58:63]).sum() == 24

    def test_sfft_sci_kernel_variance_analytic(self):
        # CONVD=SCI, kernel [[2.]]: the science source-Poisson variance is
        # convolved with k^2 -> 4*vs; a zero template at the source centre
        # leaves V = sigma_diff^2 + 4*s.
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 2.0, SHAPE)
        y0, x0 = 60, 60
        sci[y0, x0] += 1000.0
        tpl[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2] = 0.0  # zero template centre
        diff = 2.0 * sci - tpl
        scorr, sig = _direct_diff_significance(
            diff, sci, tpl, 1.0, 2.0, 1.0, 1.0,
            convd_side="SCI", backend="sfft",
            kernel=np.array([[2.0]]),
        )
        s_centre = sci[y0, x0] - np.median(sci)
        expected = diff[y0, x0] / np.sqrt(sig ** 2 + 4.0 * s_centre)
        assert scorr[y0, x0] == pytest.approx(expected, rel=1e-6)
        # sanity: the measured diff noise sees the convolved (2x) science.
        assert sig == pytest.approx(np.sqrt(4 * 1.0 + 4.0), rel=0.2)

    def test_empirical_fallback_close_to_kernel(self):
        # Same configuration without the kernel: the blank-sky budget
        # recovers ~= sum k^2 = 4 within a few percent on unit noise.
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 2.0, SHAPE)
        sci[60, 60] += 1000.0
        diff = 2.0 * sci - tpl
        out_k = {}
        scorr_k, sig = _direct_diff_significance(
            diff, sci, tpl, 1.0, 2.0, 1.0, 1.0,
            convd_side="SCI", backend="sfft",
            kernel=np.array([[2.0]]), reference_out=out_k,
        )
        out_e = {}
        scorr_e, _ = _direct_diff_significance(
            diff, sci, tpl, 1.0, 2.0, 1.0, 1.0,
            convd_side="SCI", backend="sfft",
            kernel=None, reference_out=out_e,
        )
        assert out_k["model"] == "kernel"
        assert out_e["model"] == "empirical"
        # sig identical (measured); at the source centre the propagated
        # term dominates, so the two significance values track within 5%.
        assert scorr_e[60, 60] == pytest.approx(scorr_k[60, 60], rel=0.05)

    def test_hotpants_sci_flux_scale_doubles_reference(self):
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 2.0, SHAPE)
        y0, x0 = 50, 50
        tpl[y0, x0] += 500.0
        diff = sci - tpl  # convolved science minus scaled reference
        out = {}
        scorr, sig = _direct_diff_significance(
            diff, sci, tpl, 1.0, 2.0, 1.0, 1.0,
            convd_side="SCI", flux_scale=2.0,
            backend="hotpants", reference_out=out,
        )
        r_centre = tpl[y0, x0] - np.median(tpl)
        # The matched reference is a*r with a = the tpl->sci scale.
        assert out["image"][y0, x0] == pytest.approx(2.0 * r_centre, rel=1e-6)
        # And its source term is a^2 * vr = 4 * vr (vs ~ 0 over a
        # template-only source at that pixel).
        v_implied = (diff[y0, x0] / scorr[y0, x0]) ** 2
        s_centre = sci[y0, x0] - np.median(sci)
        # HP SCI: the propagated factor is (sd2 - (a*tpl_sigma)^2)/sci^2
        # = (sd2 - 16)/1 < 0 on unit noise -> the unity fallback for the
        # internally normalised HOTPANTS kernel, so prop = 1.0 * vs.
        expected = sig ** 2 + 4.0 * max(r_centre, 0.0) + max(s_centre, 0.0)
        assert v_implied == pytest.approx(expected, rel=1e-6)
        assert out["model"] == "empirical-fallback"

    def test_asymmetric_kernel_spatial_spread(self):
        # A single off-centre kernel tap spreads the source variance by
        # the tap's offset: v at (y0,x0) lands at (y0-2, x0-2) for a tap
        # at array index (0,0) of a 5x5 kernel (offset -2,-2).
        v = np.zeros(SHAPE)
        v[40, 50] = 7.0
        k = np.zeros((5, 5))
        k[0, 0] = 1.5  # tap at offset (-2,-2), k^2 tap weight 2.25
        out = _convolve_variance(v, k)
        assert out[38, 48] == pytest.approx(7.0 * 2.25)
        assert out[40, 50] == pytest.approx(0.0)

    def test_kernel_tiles_apply_per_tile_kernel(self):
        # DK>0 approximation: tiles carry different centre kernels.
        v = np.zeros(SHAPE)
        v[60, 30] = 5.0  # left tile
        v[60, 90] = 5.0  # right tile
        tiles = [
            (0, SHAPE[0], 0, SHAPE[1] // 2, np.array([[1.0]])),
            (0, SHAPE[0], SHAPE[1] // 2, SHAPE[1], np.array([[2.0]])),
        ]
        out = _convolve_variance(v, tiles)
        assert out[60, 30] == pytest.approx(5.0)
        assert out[60, 90] == pytest.approx(5.0 * 4.0)

    def test_matched_reference_exposed_via_reference_out(self):
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, SHAPE)
        tpl = rng.normal(0.0, 1.0, SHAPE)
        diff = sci - tpl
        out = {}
        _direct_diff_significance(
            diff, sci, tpl, 1.0, 1.0, 1.0, 1.0,
            convd_side="REF", reference_out=out,
        )
        # CONVD=REF: the matched reference is s - diff
        # = sci - median(sci) - (sci - tpl) = tpl - median(sci).
        np.testing.assert_allclose(
            out["image"], tpl - np.median(sci), atol=1e-10
        )
        assert out["model"] == "empirical"

    def test_invalid_inputs_raise(self):
        rng = np.random.default_rng(SEED)
        sci = rng.normal(0.0, 1.0, (64, 64))
        tpl = rng.normal(0.0, 1.0, (64, 64))
        diff = sci - tpl
        with pytest.raises(ValueError):
            _direct_diff_significance(
                diff, sci[:32, :32], tpl, 1.0, 1.0, 1.0, 1.0
            )
        with pytest.raises(ValueError):
            _direct_diff_significance(
                diff, sci, tpl, 1.0, 1.0, 0.0, 1.0  # bad gain
            )
        with pytest.raises(ValueError):
            _direct_diff_significance(
                diff, sci, tpl, np.nan, 1.0, 1.0, 1.0  # bad sigma
            )
        with pytest.raises(ValueError):
            _direct_diff_significance(
                np.zeros((64, 64)), sci, tpl, 1.0, 1.0, 1.0, 1.0  # degenerate sky
            )
        # A shape-mismatched invalid_mask is a caller bug, not a no-op.
        with pytest.raises(ValueError):
            _direct_diff_significance(
                diff, sci, tpl, 1.0, 1.0, 1.0, 1.0,
                invalid_mask=np.zeros((8, 8), dtype=bool),
            )


class TestMatchedFilterCoherentTerm:
    """The astrometric term lives in the filtered numerator variance."""

    @staticmethod
    def _kernel():
        k = _gauss_psf(1.0, size=9)
        return k / k.sum()

    def test_linear_gradient_analytic_variance_and_amp(self):
        rng = np.random.default_rng(SEED)
        d = rng.normal(0.0, 1.0, SHAPE)
        yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
        grad = 3.0 * xx  # constant gx = 3, gy = 0
        k = self._kernel()
        out = {}
        snr0, amp0, _ = matched_filter_snr_map(d, 1.0, k)
        snr1, amp1, _ = matched_filter_snr_map(
            d, 1.0, k,
            sigma_ast_xy=(0.4, 0.0),
            gradient_image=grad,
            astrometric_out=out,
        )
        interior = np.s_[12:-12, 12:-12]
        # Amplitude map and support unchanged by the term.
        np.testing.assert_allclose(amp1[interior], amp0[interior])
        assert np.isfinite(out["factor"]).all()
        # Analytic: uniform weights w=1, constant gx=3 ->
        # conv(w*g, p_rev) = 3*sum p = 3; noise2 = den2 + (0.4*3)^2.
        den2 = np.ones_like(d) * np.sum(k * k)
        expected_ratio = np.sqrt(den2 / (den2 + (0.4 * 3.0) ** 2))
        got_ratio = snr1[interior] / snr0[interior]
        np.testing.assert_allclose(
            got_ratio, expected_ratio[interior], rtol=2e-2
        )
        # The reported factor map IS that de-weight.
        np.testing.assert_allclose(
            out["factor"][interior], expected_ratio[interior], rtol=2e-2
        )
        assert np.all((out["factor"] >= 0.0) & (out["factor"] <= 1.0 + 1e-9))

    def test_isolated_nan_in_gradient_keeps_neighbours(self):
        rng = np.random.default_rng(SEED)
        d = rng.normal(0.0, 1.0, (48, 48))
        grad = np.abs(rng.normal(0.0, 1.0, (48, 48)))
        grad[20, 20] = np.nan
        k = self._kernel()
        snr0, _, _ = matched_filter_snr_map(d, 1.0, k)
        snr1, _, _ = matched_filter_snr_map(
            d, 1.0, k,
            sigma_ast_xy=(0.5, 0.5),
            gradient_image=grad,
        )
        # Neighbours keep full support (the map stays finite; only their
        # coherent term loses that pixel's gradient contribution).
        assert np.isfinite(snr1[18:23, 18:23]).all()

    def test_injection_factor_linearity(self):
        # z_trial = z_frame + factor*z_stamp: a uniform factor alpha must
        # scale the stamp's contribution linearly at the eval position.
        rng = np.random.default_rng(SEED)
        mapshape = (40, 40)
        z_frame = np.zeros(mapshape)
        k = _gauss_psf(1.5, size=9)
        k = k / k.sum()
        stamp = np.zeros((21, 21))
        stamp[10, 10] = 500.0
        cy, cx = 20, 20
        # stamp pixel (i,j) is placed at map pixel (i+dy, j+dx): an offset
        # of (10,10) lands the stamp centre on the evaluation position.
        off = (10, 10)
        common = dict(
            r_in=3.0, r_out=15.0, min_valid=1, scan_radius=0.0,
            resel_area=1.0,
        )
        st_1 = _trial_mf_stats(
            z_frame, stamp, off, 1.0, k, cx, cy, factor=None, **common
        )
        st_0 = _trial_mf_stats(
            z_frame, stamp, off, 1.0, k, cx, cy,
            factor=np.zeros(mapshape), **common,
        )
        st_h = _trial_mf_stats(
            z_frame, stamp, off, 1.0, k, cx, cy,
            factor=np.full(mapshape, 0.5), **common,
        )
        assert st_1 is not None and st_0 is not None and st_h is not None
        v1, v0, vh = st_1["value"], st_0["value"], st_h["value"]
        assert v1 > 0
        assert v0 == pytest.approx(0.0, abs=1e-9)
        assert vh == pytest.approx(0.5 * v1, rel=1e-6)

    def test_stamp_mask_zeroes_stamp_contribution(self):
        # The stamp map shares the production bad-pixel support: masking
        # the stamp's only nonzero pixel must remove its entire z
        # contribution (z_trial == z_frame).
        mapshape = (40, 40)
        z_frame = np.zeros(mapshape)
        k = _gauss_psf(1.5, size=9)
        k = k / k.sum()
        stamp = np.zeros((21, 21))
        stamp[10, 10] = 500.0
        off = (10, 10)  # stamp centre lands on map pixel (20, 20)
        common = dict(
            r_in=3.0, r_out=15.0, min_valid=1, scan_radius=0.0,
            resel_area=1.0,
        )
        st_unmasked = _trial_mf_stats(
            z_frame, stamp, off, 1.0, k, 20, 20,
            stamp_mask=None, **common,
        )
        sm = np.zeros(mapshape, dtype=bool)
        sm[20, 20] = True  # covers the stamp's sole nonzero pixel
        st_masked = _trial_mf_stats(
            z_frame, stamp, off, 1.0, k, 20, 20,
            stamp_mask=sm, **common,
        )
        assert st_unmasked is not None and st_masked is not None
        assert st_unmasked["value"] > 0
        assert st_masked["value"] == pytest.approx(0.0, abs=1e-9)


class TestSubtractIntegration:
    """Templates.subtract() end-to-end with patched backend boundaries."""

    @staticmethod
    def _inputs(tmp_path, aligrms=0.2, nan_block=False, seed=SEED):
        p = _gauss_psf(2.0)
        sci = _make_image(seed, SHAPE, p, COMMON + [TRANSIENT], 1.0)
        ref = _make_image(seed + 1, SHAPE, p, COMMON, 1.0)
        if nan_block:
            sci[0:6, :] = np.nan
        fits.writeto(
            str(tmp_path / "sci.fits"), sci, _wcs_header(), overwrite=True
        )
        hdr = _wcs_header()
        if aligrms is not None:
            hdr["ALIGRMS"] = float(aligrms)
        fits.writeto(
            str(tmp_path / "ref.fits"), ref, hdr, overwrite=True
        )
        psf_f = str(tmp_path / "psf.fits")
        fits.writeto(psf_f, p, overwrite=True)
        return sci, ref, psf_f

    @staticmethod
    def _cfg(tmp_path, **ts):
        base = {
            "method": "sfft",
            "sky_subtract": False,
            "forceconv": "REF",
            "write_score_images": True,
        }
        base.update(ts)
        return {
            "fwhm": 4.0,
            "target_x_pix": 80.0,
            "target_y_pix": 80.0,
            "wdir": str(tmp_path),
            "template_subtraction": base,
        }

    @staticmethod
    def _fake_sfft(diff_data, extra_cards=None):
        def _run(self, scienceFpath, templateFpath, outputFpath, *a, **k):
            nh = fits.getheader(scienceFpath).copy()
            nh["SUBALGO"] = "sfft"
            nh.setdefault("CONVD", "REF")
            nh.setdefault("FSCAL_CONV", 1.0)
            for key, val in (extra_cards or {}).items():
                nh[key] = val
            templates_mod.write_fits(outputFpath, diff_data, nh)
            return "done"

        return _run

    @staticmethod
    def _fake_hotpants(diff_data, extra_cards=None):
        def _run(self, scienceFpath, templateFpath, outputFpath, *a, **k):
            nh = fits.getheader(scienceFpath).copy()
            nh["SUBALGO"] = "hotpants"
            nh.setdefault("CONVD", "REF")
            for key, val in (extra_cards or {}).items():
                nh[key] = val
            templates_mod.write_fits(outputFpath, diff_data, nh)
            return True

        return _run

    def _run_sfft(self, tmp_path, diff_data, monkeypatch, cfg=None,
                  extra_cards=None):
        t = Templates(input_yaml=cfg or self._cfg(tmp_path))
        monkeypatch.setattr(
            Templates, "_subtract_sfft",
            self._fake_sfft(diff_data, extra_cards),
        )
        out = t.subtract(
            str(tmp_path / "sci.fits"),
            str(tmp_path / "ref.fits"),
            method="sfft",
            matching_sources=[(30, 30), (60, 60), (90, 40)],
            scale=10,
        )
        return t, out

    def test_sfft_ref_score_products_and_astn(self, tmp_path, monkeypatch):
        sci, ref, _ = self._inputs(tmp_path)
        t, out = self._run_sfft(tmp_path, sci - ref, monkeypatch)
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        # ALIGRMS 0.2 (radial) -> 0.2/sqrt(2) per axis.
        assert hdr["ASTN_X"] == pytest.approx(0.2 / np.sqrt(2.0))
        assert hdr["ASTN_Y"] == pytest.approx(0.2 / np.sqrt(2.0))
        assert hdr["SCORMETH"] == "direct-diff"
        assert np.isfinite(hdr["DIFFSIG"]) and hdr["DIFFSIG"] > 0
        assert "empirical" in hdr["SCORVAR"]
        sc_path = Path(hdr["DIFFSCOR"])
        assert sc_path.exists()
        sc_d, sc_h = fits.getdata(str(sc_path), header=True)
        # The scorr product is dimensionless: BUNIT='1' on its header,
        # not the diff's.
        assert str(sc_h.get("BUNIT", "")).strip() == "1"
        x, y, _ = TRANSIENT
        assert sc_d[y, x] > 3.0
        # Matched reference: s - diff = template - median(science)
        # (REF direction: the reference exactly as it entered D).  The
        # handed-off image is the *aligned* template, so residual
        # interpolation + float32 storage scatter applies; the tolerance
        # still rules out a science-side handoff (residuals ~1.4 sigma
        # plus the 40-count transient).
        assert t.matched_reference is not None
        np.testing.assert_allclose(
            t.matched_reference[20:100, 20:100],
            (ref - np.median(sci))[20:100, 20:100],
            atol=0.1,
        )

    def test_sfft_score_disabled_still_stamps_astn_and_ref(
        self, tmp_path, monkeypatch
    ):
        sci, ref, _ = self._inputs(tmp_path)
        cfg = self._cfg(tmp_path, write_score_images=False)
        t, out = self._run_sfft(tmp_path, sci - ref, monkeypatch, cfg=cfg)
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        # Registration metadata is independent of diagnostic writing.
        assert hdr["ASTN_X"] == pytest.approx(0.2 / np.sqrt(2.0))
        assert "DIFFSCOR" not in hdr
        assert not list(tmp_path.glob("*scorr*"))
        # The matched reference still rides out for the mf_map term.
        assert t.matched_reference is not None
        np.testing.assert_allclose(
            t.matched_reference[20:100, 20:100],
            (ref - np.median(sci))[20:100, 20:100],
            atol=0.1,
        )

    def test_failed_score_write_no_pointer_ref_kept(
        self, tmp_path, monkeypatch
    ):
        sci, ref, _ = self._inputs(tmp_path)

        def _boom(fpath, data, header):
            raise OSError("simulated write failure")

        monkeypatch.setattr(templates_mod, "_write_score_atomic", _boom)
        t, out = self._run_sfft(tmp_path, sci - ref, monkeypatch)
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        assert "DIFFSCOR" not in hdr
        assert "DIFFS" not in hdr
        # Diagnostic failure does not lose the handed-off reference.
        assert t.matched_reference is not None

    def test_reference_identical_regardless_of_score_writing(
        self, tmp_path, monkeypatch
    ):
        sci, ref, _ = self._inputs(tmp_path)
        t1, out1 = self._run_sfft(tmp_path, sci - ref, monkeypatch)
        cfg2 = self._cfg(tmp_path, write_score_images=False)
        t2, out2 = self._run_sfft(
            tmp_path, sci - ref, monkeypatch, cfg=cfg2
        )
        assert out1[0] is not None and out2[0] is not None
        np.testing.assert_array_equal(
            t1.matched_reference, t2.matched_reference
        )

    def test_sfft_kernel_spec_used_when_loadable(
        self, tmp_path, monkeypatch
    ):
        sci, ref, _ = self._inputs(tmp_path)
        monkeypatch.setattr(
            templates_mod,
            "_load_sfft_matching_kernel",
            lambda *a, **k: (np.array([[1.0]]), "kernel"),
        )
        t, out = self._run_sfft(tmp_path, sci - ref, monkeypatch)
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        assert hdr["SCORVAR"] == "kernel"
        assert Path(hdr["DIFFSCOR"]).exists()

    def test_sfft_sci_direction_flux_scale(self, tmp_path, monkeypatch):
        sci, ref, _ = self._inputs(tmp_path)
        t, out = self._run_sfft(
            tmp_path,
            2.0 * sci - ref,
            monkeypatch,
            extra_cards={"CONVD": "SCI", "FSCAL_CONV": 1.7},
        )
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        assert "DIFFSCOR" in hdr
        # CONVD=SCI SFFT: the handed-off matched reference is the
        # sky-subtracted aligned template (a=1; the convolved-side
        # multiplier lives on the science image, not the reference).
        # Tolerance covers alignment interpolation + float32 storage.
        med = np.median(ref[np.isfinite(ref)])
        np.testing.assert_allclose(
            t.matched_reference[20:100, 20:100],
            (ref - med)[20:100, 20:100],
            atol=0.1,
        )

    def test_final_mask_propagates_to_scorr_and_ref(
        self, tmp_path, monkeypatch
    ):
        sci, ref, _ = self._inputs(tmp_path, nan_block=True)
        t, out = self._run_sfft(tmp_path, sci - ref, monkeypatch)
        assert out[0] is not None
        d = fits.getdata(out[0])
        assert np.isnan(d[0:6, :]).all()
        sc_path = Path(fits.getheader(out[0])["DIFFSCOR"])
        sc = fits.getdata(str(sc_path))
        assert np.isnan(sc[0:6, :]).all()
        assert np.isnan(t.matched_reference[0:6, :]).all()

    @pytest.mark.parametrize("via_fallback", [False, True])
    def test_hotpants_sci_scale_assumed_unity_flagged(
        self, tmp_path, monkeypatch, via_fallback
    ):
        sci, ref, _ = self._inputs(tmp_path)
        # No usable matched-aperture scale -> the SCI branch assumes
        # unity and says so on the product.
        monkeypatch.setattr(
            templates_mod,
            "_zogy_matched_aperture_scale",
            lambda *a, **k: (np.nan, 0),
        )
        if via_fallback:
            # Requested SFFT fails over to HOTPANTS (sky_subtract=True so
            # the SFFT-prepared inputs are exercised on the way through).
            cfg = self._cfg(
                tmp_path,
                method="sfft",
                sky_subtract=True,
                write_score_images=True,
            )

            def _fail_sfft(self, *a, **k):
                return "hotpants"

            monkeypatch.setattr(Templates, "_subtract_sfft", _fail_sfft)
            method = "sfft"
        else:
            cfg = self._cfg(
                tmp_path, method="hotpants", write_score_images=True
            )
            method = "hotpants"
        t = Templates(input_yaml=cfg)
        monkeypatch.setattr(
            Templates,
            "_subtract_hotpants",
            self._fake_hotpants(
                2.0 * sci - ref, extra_cards={"CONVD": "SCI"}
            ),
        )
        out = t.subtract(
            str(tmp_path / "sci.fits"),
            str(tmp_path / "ref.fits"),
            method=method,
            matching_sources=[(30, 30), (60, 60), (90, 40)],
            scale=10,
        )
        assert out[0] is not None
        hdr = fits.getheader(out[0])
        assert hdr["SUBALGO"] == "hotpants"
        assert "scale-assumed" in str(hdr.get("SCORVAR", ""))
        assert "DIFFSCOR" in hdr
        sc_h = fits.getheader(hdr["DIFFSCOR"])
        assert str(sc_h.get("BUNIT", "")).strip() == "1"
        # Unity-assumed reference == the sky-subtracted aligned template.
        # Tolerance covers alignment interpolation + float32 storage.
        med = np.median(ref[np.isfinite(ref)])
        np.testing.assert_allclose(
            t.matched_reference[20:100, 20:100],
            (ref - med)[20:100, 20:100],
            atol=0.1,
        )

    def test_zogy_score_products_masked_and_atomic(
        self, tmp_path, monkeypatch
    ):
        sci, ref, psf_f = self._inputs(tmp_path, nan_block=True)
        cfg = self._cfg(
            tmp_path,
            method="zogy",
            sky_subtract=True,
            forceconv="AUTO",
            zogy_write_score_images=True,
        )
        t = Templates(input_yaml=cfg)
        out = t.subtract(
            str(tmp_path / "sci.fits"),
            str(tmp_path / "ref.fits"),
            method="zogy",
            matching_sources=[(30, 30), (60, 60), (90, 40)],
            scale=10,
            science_psf=psf_f,
            template_psf=psf_f,
        )
        assert out[0] is not None
        d, hdr = fits.getdata(out[0], header=True)
        assert hdr["SUBALGO"] == "zogy"
        # Final mask: the science NaN block is masked in the delivered
        # diff and in both owned score products.
        assert np.isnan(d[0:6, :]).all()
        sc = fits.getdata(hdr["DIFFSCOR"])
        s_img = fits.getdata(hdr["DIFFS"])
        assert np.isnan(sc[0:6, :]).all()
        assert np.isnan(s_img[0:6, :]).all()
        sc_h = fits.getheader(hdr["DIFFSCOR"])
        assert str(sc_h.get("BUNIT", "")).strip() == "1"
        # The matched reference shares the delivered invalid footprint.
        assert t.matched_reference is not None
        assert np.isnan(t.matched_reference[0:6, :]).all()

    def test_zogy_late_mask_finalizes_score_products(
        self, tmp_path, monkeypatch
    ):
        # A mask applied only at the common final stage (the compact
        # core-dipole artifact erasure in subtract()) must propagate to
        # the owned score files and the handed-off reference - the
        # products are written before that stage runs.
        sci, ref, psf_f = self._inputs(tmp_path)
        cfg = self._cfg(
            tmp_path,
            method="zogy",
            sky_subtract=True,
            forceconv="AUTO",
            zogy_write_score_images=True,
        )
        t = Templates(input_yaml=cfg)

        _am = np.zeros(SHAPE, dtype=bool)
        _am[50:53, 50:53] = True  # final-stage-only artifact square

        def _fake_dipole(*a, **k):
            return _am.copy(), []

        monkeypatch.setattr(
            templates_mod, "_compact_core_dipole_mask", _fake_dipole
        )
        out = t.subtract(
            str(tmp_path / "sci.fits"),
            str(tmp_path / "ref.fits"),
            method="zogy",
            matching_sources=[(30, 30), (60, 60), (90, 40)],
            scale=10,
            science_psf=psf_f,
            template_psf=psf_f,
        )
        assert out[0] is not None
        d, hdr = fits.getdata(out[0], header=True)
        blk = np.s_[50:53, 50:53]
        assert np.isnan(d[blk]).all()
        # The owned score products pick up the same final footprint.
        s_d = fits.getdata(hdr["DIFFS"])
        sc_d, sc_h = fits.getdata(hdr["DIFFSCOR"], header=True)
        assert np.isnan(s_d[blk]).all()
        assert np.isnan(sc_d[blk]).all()
        # The significance product claims the same statistic as the diff.
        assert sc_h["SCORMETH"] == hdr["SCORMETH"]
        assert t.matched_reference is not None
        assert np.isnan(t.matched_reference[blk]).all()


class TestPhotometricWeightsAndMFFlux:
    """V_D -> photometry error model and MF amplitude cross-check."""

    def _synthetic(self):
        psf = _gauss_psf(2.0)
        sci = _make_image(
            1, SHAPE, psf, COMMON + [TRANSIENT], noise_sig=5.0
        )
        ref = _make_image(2, SHAPE, psf, COMMON, noise_sig=4.0)
        diff = sci - ref
        return diff, sci, ref

    def test_reference_out_exposes_variance(self):
        diff, sci, ref = self._synthetic()
        out = {}
        scorr, _ = _direct_diff_significance(
            diff, sci, ref, 5.0, 4.0, 10.0, 8.0,
            convd_side="REF", reference_out=out,
        )
        assert "variance" in out
        v = out["variance"]
        ok = np.isfinite(scorr)
        assert np.isfinite(v[ok]).all()
        np.testing.assert_allclose(
            diff[ok] / np.sqrt(v[ok]), scorr[ok], rtol=1e-10
        )
        assert np.isnan(v[~ok]).all()

    def test_photometric_bkg_error_recovers_sqrt_v(self):
        rng = np.random.default_rng(7)
        v = rng.uniform(4.0, 100.0, (16, 16))
        d = rng.normal(0.0, 15.0, (16, 16))
        gain = 6.5
        bkg = photometric_bkg_error(v, d, gain)
        # calc_total_error convention: sqrt(bkg^2 + max(d,0)/gain)
        total = np.sqrt(bkg**2 + np.clip(d, 0.0, None) / gain)
        np.testing.assert_allclose(total, np.sqrt(v), rtol=1e-10)
        # Negative pixels: no subtraction, sigma stays sqrt(V).
        neg = d < 0
        np.testing.assert_allclose(bkg[neg], np.sqrt(v[neg]), rtol=1e-12)

    def test_photometric_bkg_error_nan_and_shape(self):
        v = np.full((8, 8), 10.0)
        v[3, 3] = np.nan
        bkg = photometric_bkg_error(v, np.zeros((8, 8)), 5.0)
        assert np.isnan(bkg[3, 3])
        with pytest.raises(ValueError):
            photometric_bkg_error(v, np.zeros((4, 4)), 5.0)

    def test_flux_mf_consistency_with_z(self):
        # amp = num/den2, z = num/sqrt(noise2) -> |amp/z| is the formal
        # amplitude error sqrt(noise2)/den2.
        rng = np.random.default_rng(11)
        sig = 3.0
        d = rng.normal(0.0, sig, (64, 64))
        d[32, 32] += 500.0
        pk = _gauss_psf(1.5, 9)
        z, amp, _kh = matched_filter_snr_map(
            d, np.full_like(d, sig), pk
        )
        iy, ix = 32, 32
        a, zz = amp[iy, ix], z[iy, ix]
        assert np.isfinite(a) and np.isfinite(zz) and zz > 0
        err = abs(a / zz)
        # Formal amplitude sigma ~ 1/sqrt(sum w p^2) with w = 1/sig^2.
        p = pk / pk.sum()
        den = float(np.sum(p * p) / sig**2)
        np.testing.assert_allclose(err, 1.0 / np.sqrt(den), rtol=1e-6)

    def test_mf_amp_recovers_injected_flux(self):
        sig = 4.0
        pk = _gauss_psf(2.0, 15)
        h = pk.shape[0] // 2
        # Noise-free: the estimator is exactly unbiased.
        d0 = np.zeros((96, 96))
        d0[48 - h : 48 + h + 1, 48 - h : 48 + h + 1] += 250.0 * pk
        _, amp0, _ = matched_filter_snr_map(
            d0, np.full_like(d0, sig), pk
        )
        assert amp0[48, 48] == pytest.approx(250.0, rel=1e-10)
        # With noise: the deviation stays within the formal sigma_A.
        d = np.random.default_rng(3).normal(0.0, sig, (96, 96))
        d[48 - h : 48 + h + 1, 48 - h : 48 + h + 1] += 250.0 * pk
        z, amp, _ = matched_filter_snr_map(
            d, np.full_like(d, sig), pk
        )
        sig_a = abs(amp[48, 48] / z[48, 48])
        assert abs(amp[48, 48] - 250.0) < 3.0 * sig_a
        assert z[48, 48] > 5

    def test_mf_amplitude_at_recovers_flux_and_sky(self):
        # mf_amplitude_at subtracts a local annulus median, so a uniform
        # offset under the target must not inflate the amplitude - the
        # map-level estimator is biased by ~offset/sum(p^2) there.
        pk = _gauss_psf(2.0, 15)
        h = pk.shape[0] // 2
        sig = np.full((96, 96), 4.0)
        d = np.zeros((96, 96))
        d[48 - h : 48 + h + 1, 48 - h : 48 + h + 1] += 250.0 * pk
        a0, e0 = mf_amplitude_at(d, sig, pk, 48.0, 48.0)
        assert a0 == pytest.approx(250.0, rel=0.02)
        assert np.isfinite(e0) and e0 > 0
        d_off = d + 8.0  # residual floor under the stamp
        a1, _ = mf_amplitude_at(d_off, sig, pk, 48.0, 48.0)
        assert a1 == pytest.approx(250.0, rel=0.02)

    def test_mf_amplitude_at_edges_and_mask(self):
        pk = _gauss_psf(2.0, 15)
        sig = np.full((96, 96), 4.0)
        d = np.zeros((96, 96))
        h = pk.shape[0] // 2
        d[48 - h : 48 + h + 1, 48 - h : 48 + h + 1] += 250.0 * pk
        # Near the corner: insufficient annulus -> NaN.
        a, e = mf_amplitude_at(d, sig, pk, 1.0, 1.0)
        assert np.isnan(a) and np.isnan(e)
        # Fully masked stamp -> NaN.
        m = np.ones((96, 96), dtype=bool)
        m[:] = True
        a, e = mf_amplitude_at(d, sig, pk, 48.0, 48.0, mask=m)
        assert np.isnan(a) and np.isnan(e)

    def test_residual_reweighted_error_clean_returns_none(self):
        # A model-consistent stamp deweights nothing.
        psf = _gauss_psf(1.5, 21)
        h = psf.shape[0] // 2
        shape = (64, 64)
        v = np.full(shape, 25.0)
        rng = np.random.default_rng(11)
        d = rng.normal(0.0, 1.0, shape)  # noise << sqrt(V): z stays ~0
        model = np.zeros(shape)
        model[32 - h : 32 + h + 1, 32 - h : 32 + h + 1] = 300.0 * psf
        d = d + model
        bkg, n_dew, zmax = residual_reweighted_error(
            v, d, model, (32.0, 32.0), 9.0, gain=1e9
        )
        assert bkg is None and n_dew == 0
        assert zmax < 3.0

    def test_residual_reweighted_error_deweights_corruption(self):
        # A dipole artifact inside the fit region is flagged and
        # deweighted; the modeled source and far field are untouched.
        psf = _gauss_psf(1.5, 21)
        h = psf.shape[0] // 2
        shape = (64, 64)
        v = np.full(shape, 25.0)
        rng = np.random.default_rng(11)
        d = rng.normal(0.0, 1.0, shape)
        d[32 - h : 32 + h + 1, 32 - h : 32 + h + 1] += 300.0 * psf
        d[33, 38] += 60.0   # positive lobe (~12 sigma)
        d[34, 38] -= 60.0   # negative lobe
        model = np.zeros(shape)
        model[32 - h : 32 + h + 1, 32 - h : 32 + h + 1] = 300.0 * psf
        bkg, n_dew, zmax = residual_reweighted_error(
            v, d, model, (32.0, 32.0), 9.0, gain=1e9
        )
        assert bkg is not None
        assert n_dew >= 2
        assert zmax > 9.0
        # Delivered sigma_eff^2 = bkg^2 + clip(d,0)/gain = V * inflation.
        eff = bkg**2 + np.clip(d, 0.0, None) / 1e9
        assert eff[33, 38] > 4 * v[33, 38]
        assert eff[34, 38] > 4 * v[34, 38]
        # Outside the radius the map is unchanged.
        assert eff[10, 10] == pytest.approx(v[10, 10], rel=1e-6)

    def test_residual_reweighting_recovers_wls_flux(self):
        # A dipole inside the fit window biases a naive weighted-LS
        # amplitude; after residual reweighting the recovered flux is
        # closer to the truth.
        psf = _gauss_psf(1.5, 21)
        h = psf.shape[0] // 2
        shape = (64, 64)
        v = np.full(shape, 25.0)
        pk = np.zeros(shape)
        pk[32 - h : 32 + h + 1, 32 - h : 32 + h + 1] = psf
        d = 300.0 * pk
        d[34, 35] += 150.0  # artifact inside the PSF footprint
        d[34, 36] -= 150.0

        def wls_amp(sig2):
            w = 1.0 / sig2
            return float((w * pk * d).sum() / (w * pk * pk).sum())

        a1 = wls_amp(v)
        bkg, n_dew, _ = residual_reweighted_error(
            v, d, a1 * pk, (32.0, 32.0), 9.0, gain=1e9
        )
        assert bkg is not None
        eff = bkg**2 + np.clip(d, 0.0, None) / 1e9
        a2 = wls_amp(eff)
        assert abs(a2 - 300.0) < abs(a1 - 300.0)
        assert abs(a2 - 300.0) < 15.0


class TestPhotometricErrorEdges:
    """photometric_bkg_error / residual_reweighted_error must leave
    invalid variance invalid: nonpositive V stays NaN, masked invalid
    pixels never reach sqrt, and a mismatched mask is an error."""

    def test_photometric_bkg_error_nonpositive_variance(self):
        v = np.full((8, 8), 10.0)
        v[2, 2] = 0.0
        v[3, 3] = -5.0
        bkg = photometric_bkg_error(v, np.zeros((8, 8)), 5.0)
        assert np.isnan(bkg[2, 2])
        assert np.isnan(bkg[3, 3])
        assert np.isfinite(bkg[0, 0]) and bkg[0, 0] > 0

    def test_residual_reweight_mask_shape_mismatch(self):
        v = np.full((41, 41), 9.0)
        d = np.zeros((41, 41))
        with pytest.raises(ValueError):
            residual_reweighted_error(
                v, d, None, (20, 20), 8.0,
                mask=np.zeros((10, 10), dtype=bool),
            )

    def test_residual_reweight_invalid_masked_variance(self):
        import warnings

        rng = np.random.default_rng(5)
        d = rng.normal(0.0, 1.0, (61, 61))
        v = np.full((61, 61), 4.0)
        v[28:34, 28:34] = -3.0  # invalid central block
        v[40, 40] = np.nan
        v[50, 50] = -2.0  # invalid and unmasked: excluded via v > 0
        mask = np.zeros((61, 61), dtype=bool)
        mask[28:34, 28:34] = True
        mask[40, 40] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bkg, n_dew, zmax = residual_reweighted_error(
                v, d, np.zeros_like(d), (30.0, 30.0), 10.0,
                mask=mask, gain=2.0,
            )
        assert np.isfinite(zmax)
        # Noise-scale residuals must not be deweighted.
        assert n_dew == 0 and bkg is None


class TestScorrVarianceBkgMap:
    """scorr_variance_bkg_map: the background-only RMS map handed to
    injection trials when the delivered fits use Scorr weighting.

    The trial variance model is ``rms^2 + clip(observed,0)/gain`` -
    the same ``calc_total_error`` convention the fits use, evaluated
    on the realized stamp (control + injected model) - so the map must
    carry ``V_D - clip(data,0)/gain`` where the propagated variance is
    valid and a finite positive fallback everywhere else.
    """

    def test_recovers_vd_under_calc_total_error_convention(self):
        rng = np.random.default_rng(19)
        v = rng.uniform(4.0, 100.0, (32, 32))
        d = rng.normal(0.0, 5.0, (32, 32))
        gain = 6.5
        model = np.full((32, 32), 2.0)  # model far below V_D
        out = scorr_variance_bkg_map(v, d, model, gain)
        # Effective sigma under the shared convention: sqrt(rms^2 + d/g)
        # == sqrt(V_D) on every valid pixel.
        eff = np.sqrt(out**2 + np.clip(d, 0.0, None) / gain)
        np.testing.assert_allclose(eff, np.sqrt(v), rtol=1e-10)
        # The propagated map, not the smooth model, supplies the term.
        assert np.all(out > model)

    def test_prefers_propagated_over_model_where_model_underestimates(self):
        # The improvement this exists for: V_D exceeds the smooth model
        # near the host / subtraction floor, and the trial must see it.
        v = np.full((16, 16), 4.0)
        v[8, 8] = 900.0  # structured residual spike
        d = np.zeros((16, 16))
        model = np.full((16, 16), 2.0)
        out = scorr_variance_bkg_map(v, d, model, 5.0)
        assert out[8, 8] == pytest.approx(30.0, rel=1e-10)
        assert out[8, 8] > 10.0 * model[8, 8]
        assert out[0, 0] == pytest.approx(2.0, rel=1e-10)

    def test_invalid_vd_falls_back_to_model_pixel(self):
        v = np.full((8, 8), 25.0)
        v[2, 2] = np.nan
        v[3, 3] = -1.0
        v[4, 4] = 0.0
        model = np.full((8, 8), 3.0)
        out = scorr_variance_bkg_map(v, np.zeros((8, 8)), model, 5.0)
        np.testing.assert_allclose(
            out[[2, 3, 4], [2, 3, 4]], 3.0, rtol=1e-12
        )
        assert out[0, 0] == pytest.approx(5.0, rel=1e-10)
        assert np.all(np.isfinite(out)) and np.all(out > 0)

    def test_all_invalid_vd_returns_model(self):
        v = np.full((8, 8), np.nan)
        model = np.full((8, 8), 4.0)
        out = scorr_variance_bkg_map(v, np.zeros((8, 8)), model, 5.0)
        np.testing.assert_allclose(out, model, rtol=1e-12)

    def test_model_nan_pixels_fill_from_median(self):
        v = np.full((8, 8), np.nan)
        model = np.full((8, 8), 3.0)
        model[2, 2] = np.nan
        model[5, 5] = -1.0  # treated as invalid by the <= 0 floor
        out = scorr_variance_bkg_map(v, np.zeros((8, 8)), model, 5.0)
        assert np.all(np.isfinite(out)) and np.all(out > 0)
        assert out[2, 2] == pytest.approx(3.0, rel=1e-12)
        assert out[5, 5] == pytest.approx(3.0, rel=1e-12)

    def test_none_model_still_returns_finite(self):
        v = np.full((8, 8), np.nan)
        out = scorr_variance_bkg_map(
            v, np.zeros((8, 8)), None, 5.0
        )
        assert np.all(np.isfinite(out)) and np.all(out > 0)

    def test_poisson_floor_pixels_fall_back_to_model(self):
        # Where V_D < data/gain the equivalent-bkg term floors at zero;
        # a zero would strip the real pixel noise out of the trial
        # variance, so the smooth model supplies it instead.
        v = np.full((8, 8), 4.0)
        d = np.zeros((8, 8))
        d[3, 3] = 500.0  # d/gain = 100 > V_D -> b2 floors at 0
        model = np.full((8, 8), 6.0)
        out = scorr_variance_bkg_map(v, d, model, 5.0)
        assert out[3, 3] == pytest.approx(6.0, rel=1e-12)
        assert np.all(out > 0)

    def test_negative_data_pixels_keep_full_vd(self):
        v = np.full((8, 8), 16.0)
        d = np.zeros((8, 8))
        d[2, 2] = -50.0
        d[3, 3] = 50.0  # positive: subtracts 50/gain
        out = scorr_variance_bkg_map(
            v, d, np.zeros((8, 8)), 5.0
        )
        assert out[2, 2] == pytest.approx(4.0, rel=1e-10)
        assert out[3, 3] == pytest.approx(
            np.sqrt(16.0 - 10.0), rel=1e-10
        )

    def test_trial_variance_model_inflates_where_vd_exceeds_model(self):
        # End-to-end convention check on the limits.py trial formula:
        # var = rms^2 + clip(stamp_data + model, 0)/gain, evaluated on
        # the realized stamp (the calc_total_error convention the
        # delivered fits use).  At a structured-residual site the Scorr
        # map must produce a larger trial variance than the smooth
        # model would have.
        v = np.full((16, 16), 4.0)
        v[8, 8] = 400.0
        d = np.zeros((16, 16))
        d[8, 8] = 20.0  # real residual flux at the injection site
        model = np.full((16, 16), 2.0)
        gain = 5.0
        out = scorr_variance_bkg_map(v, d, model, gain)
        injected = 40.0  # model_adu added by the injection on the pixel
        var_scorr = out[8, 8] ** 2 + max(d[8, 8] + injected, 0.0) / gain
        var_model = model[8, 8] ** 2 + max(d[8, 8] + injected, 0.0) / gain
        assert var_scorr == pytest.approx(
            400.0 - 20.0 / gain + (20.0 + injected) / gain, rel=1e-10
        )
        assert var_scorr > 10.0 * var_model

    def test_trial_variance_matches_delivered_fit_variance(self):
        # The delivered fit computes bkg^2 + clip(observed,0)/gain on
        # the realized image (calc_total_error), landing on V_D: the
        # Poisson term added back is the same one bkg subtracted.  A
        # real star at the site would also carry its own counts inside
        # V_D's propagated source-Poisson term, so the honest target
        # for a trial on the control data is V_D + injected/gain.
        # var = rms^2 + clip(stamp + model,0)/gain recovers exactly
        # that; the old model-only term lost clip(d,0)/gain of real
        # pixel noise and made trials easier than fits.
        rng = np.random.default_rng(31)
        gain = 4.0
        d = rng.normal(0.0, 3.0, (24, 24))  # control stamp (noise + residuals)
        d[10, 10] = 30.0  # positive residual / host flux at the site
        v = 9.0 + np.clip(d, 0.0, None) / gain  # V_D carries the Poisson term
        v[10, 10] += 100.0  # structured residual
        model = np.full((24, 24), 3.0)
        out = scorr_variance_bkg_map(v, d, model, gain)
        injected = 25.0  # injected PSF model on the pixel
        var_trial = out**2 + np.clip(d + injected, 0.0, None) / gain
        diff = var_trial - v
        # Positive-control pixels recover the full injected Poisson term.
        pos = d > 0
        np.testing.assert_allclose(
            diff[pos], injected / gain, rtol=1e-10
        )
        # Non-positive pixels add back at most the clipped term.
        assert np.all(diff[~pos] >= 0.0)
        assert np.all(diff[~pos] <= injected / gain + 1e-12)
        # The old model-only convention under-counted by clip(d,0)/gain.
        var_old = out**2 + injected / gain
        np.testing.assert_allclose(
            (var_trial - var_old)[pos],
            np.clip(d, 0.0, None)[pos] / gain,
            rtol=1e-10,
        )

    def test_aperture_measure_delivers_vd_weighted_errors(self):
        # Integration: Aperture.measure consumes the map through
        # calc_total_error.  With V_D = model^2 + source Poisson the
        # delivered errors match the model convention; inside a disc of
        # inflated propagated variance (structured residual) the error
        # must grow by ~sqrt(V_D/model^2).
        from autophot.photometry.aperture import Aperture
        from tests.test_aperture_ee_selection import (
            _gauss_field,
            _yaml,
        )

        img, sources, fwhm = _gauss_field()
        gain = 1.0
        sky_var = 4.0  # sky_rms^2 of the fixture
        model = np.full_like(img, np.sqrt(sky_var))
        # Physically consistent propagated variance: sky term plus the
        # observed counts' Poisson (V_D carries both), then an inflated
        # disc around the first source standing in for a residual.
        v = sky_var + np.clip(img, 0.0, None) / gain
        yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
        x0, y0 = (
            float(sources.at[0, "x_pix"]),
            float(sources.at[0, "y_pix"]),
        )
        disc = (xx - x0) ** 2 + (yy - y0) ** 2 < 12.0**2
        v = np.where(disc, v + 36.0, v)
        bkg_map = scorr_variance_bkg_map(v, img, model, gain)
        cfg = _yaml(fwhm, aperture_radius=8.0)
        cfg["gain"] = gain
        cfg["imageFilter"] = "r"
        res_scorr = Aperture(cfg, img).measure(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            verbose=0,
            background_rms=bkg_map,
        )
        res_model = Aperture(cfg, img).measure(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            verbose=0,
            background_rms=model,
        )
        e_s = np.asarray(res_scorr["flux_AP_err"], dtype=float)
        e_m = np.asarray(res_model["flux_AP_err"], dtype=float)
        assert np.all(np.isfinite(e_s)) and np.all(e_s > 0)
        # Inside the inflated disc the delivered error is larger.
        assert e_s[0] > e_m[0]
        # Far from the disc the two conventions agree within a few %.
        far = ~disc[
            sources["y_pix"].to_numpy().astype(int),
            sources["x_pix"].to_numpy().astype(int),
        ]
        np.testing.assert_allclose(
            e_s[far], e_m[far], rtol=0.10
        )
