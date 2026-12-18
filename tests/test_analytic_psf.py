"""Regression tests for the analytic (composite-Moffat) PSF fallback.

The fitted composite components and the canonical profile are specified by
effective (pixel-integrated) widths, so the delivered stamp must be
point-sampled: integrating the continuous model over the pixel a second
time widened the stamp ~10% (2.0 px truth rendered at 2.25 px).  These
tests build the truth independently with photutils' pixel-integrated
MoffatPRF and check the stamp against it.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

psf = pytest.importorskip("autophot.photometry.psf")
pytest.importorskip("photutils.psf")
from photutils.psf import MoffatPRF

from autophot.analysis import limits
import autophot.pipeline.main as main_mod

TRUTH_BETA = 3.0


def _truth_prf(fwhm, n, dx=0.0, dy=0.0):
    """Unit-sum pixel-integrated Moffat at an optionally shifted centre."""
    gamma = float(fwhm) / (2.0 * np.sqrt(2.0 ** (1.0 / TRUTH_BETA) - 1.0))
    ctr = (n - 1) / 2.0
    yy, xx = np.indices((n, n))
    m = MoffatPRF(
        flux=1.0,
        x_0=ctr + dx,
        y_0=ctr + dy,
        alpha=max(gamma, 1e-6),
        beta=TRUTH_BETA,
    )
    data = np.asarray(m(xx, yy), dtype=float)
    return data / np.nansum(data)


def _make_stars(fwhm, n_stars=8, flux=2e5, noise=5.0, rng=None):
    """Star cutouts whose truth is the pixel-integrated Moffat above."""
    rng = rng or np.random.default_rng(1)
    n = 2 * int(np.ceil(6.0 * fwhm)) + 1
    ctr = (n - 1) / 2.0
    stars = []
    for _ in range(n_stars):
        dx, dy = rng.uniform(-0.5, 0.5, size=2)
        data = flux * _truth_prf(fwhm, n, dx=dx, dy=dy)
        data = data + rng.normal(0.0, noise, size=data.shape)
        stars.append(
            SimpleNamespace(
                data=data,
                cutout_center=np.array([ctr + dx, ctr + dy]),
                weights=np.ones_like(data),
                mask=None,
                flux=np.nan,
            )
        )
    return stars


def _stamp_fwhm(stamp, osamp=1):
    return psf.measure_epsf_fwhm_native(np.asarray(stamp.data, float), osamp)


def _axis_ratio(data):
    """Second-moment minor/major axis ratio of a stamp."""
    yy, xx = np.indices(data.shape)
    w = np.clip(np.asarray(data, float), 0.0, None)
    w = w / np.nansum(w)
    cx = np.sum(xx * w)
    cy = np.sum(yy * w)
    mxx = np.sum((xx - cx) ** 2 * w)
    myy = np.sum((yy - cy) ** 2 * w)
    mxy = np.sum((xx - cx) * (yy - cy) * w)
    cov = np.array([[mxx, mxy], [mxy, myy]])
    vals = np.linalg.eigvalsh(cov)
    return float(np.sqrt(vals[0] / vals[1]))


class TestCanonicalStamp:
    @pytest.mark.parametrize("fwhm", [2.0, 3.0, 5.0])
    def test_fwhm_and_provenance(self, fwhm):
        n = 2 * int(np.ceil(6.0 * fwhm)) + 1
        stamp, _ = psf._analytic_psf_stamp(fwhm, 1, n, 4.765, stars=None)
        assert _stamp_fwhm(stamp) == pytest.approx(fwhm, rel=0.02)
        assert stamp._autophot_kind == "analytic-canonical"
        assert stamp._autophot_fitted is False
        assert stamp._autophot_integration == "effective"
        assert np.isclose(np.nansum(stamp.data), 1.0)


class TestFittedStamp:
    @pytest.mark.parametrize("fwhm", [2.0, 4.0])
    def test_matches_truth(self, fwhm):
        n = 2 * int(np.ceil(6.0 * fwhm)) + 1
        truth = _truth_prf(fwhm, n)
        stars = _make_stars(fwhm)
        stamp, _ = psf._analytic_psf_stamp(fwhm, 1, n, TRUTH_BETA, stars=stars)
        assert stamp._autophot_fitted is True
        assert stamp._autophot_kind.startswith("analytic-c")
        assert stamp._autophot_kind != "analytic-canonical"
        assert _stamp_fwhm(stamp) == pytest.approx(
            psf.measure_epsf_fwhm_native(truth, 1), rel=0.03
        )
        st = np.asarray(stamp.data, float)
        a = np.nansum(st * truth) / np.nansum(st**2)
        assert a == pytest.approx(1.0, rel=0.015)


class TestEllipticityPassthrough:
    def test_caller_ellipticity_applies(self):
        stamp, _ = psf._analytic_psf_stamp(
            4.0, 1, 49, 4.765, stars=None, ellipticity=(0.6, 0.3)
        )
        assert stamp._autophot_ellipticity == (0.6, 0.3)
        assert _axis_ratio(np.asarray(stamp.data, float)) < 0.8


class TestGain:
    def test_gain_accepted_and_sanitised(self):
        stars = _make_stars(4.0)
        comps, _ = psf._fit_moffat_composite_full(stars, 4.0, gain=2.0)
        assert comps is not None
        assert np.isfinite(np.asarray(comps, float)).all()
        comps_nan, _ = psf._fit_moffat_composite_full(stars, 4.0, gain=float("nan"))
        assert comps_nan is not None
        assert np.isfinite(np.asarray(comps_nan, float)).all()


class TestInjectionStamp:
    def test_fwhm_and_norm_native(self):
        model = limits._analytic_psf_for_injection(3.0, 1)
        assert model is not None
        assert _stamp_fwhm(model) == pytest.approx(3.0, rel=0.02)
        assert np.nansum(model.data) == pytest.approx(1.0)

    def test_norm_oversampled(self):
        model = limits._analytic_psf_for_injection(3.0, 2)
        assert model is not None
        assert np.nansum(model.data) == pytest.approx(4.0)


class TestFallbackFwhmHelper:
    def test_valid_value(self):
        assert main_mod._analytic_fallback_fwhm(3.2) == 3.2

    @pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf, 0.0, -1.0, "x"])
    def test_invalid_values(self, bad):
        assert main_mod._analytic_fallback_fwhm(bad) is None


class TestAnalyticStarCutouts:
    def test_edge_and_off_frame_sources(self):
        img = np.arange(400, dtype=np.int16).reshape(20, 20)
        mask = np.zeros_like(img, bool)
        mask[3, 2] = True
        sources = pd.DataFrame(
            {"x_pix": [-100.0, 2.25, 12.0], "y_pix": [3.0, 3.25, 12.0]}
        )
        stars = main_mod._analytic_star_cutouts(img, sources, 9, mask=mask)
        # An off-frame pool star is skipped, not fatal: both in-frame
        # sources survive.
        assert len(stars) == 2

        edge = stars[0]
        # (x=2.25, y=3.25) rounds to (ix=2, iy=3): the 9x9 cutout runs
        # off the top and left edges, so those pixels are NaN-padded and
        # masked, and the defect pixel lands on the cutout centre.
        np.testing.assert_allclose(edge.cutout_center, [4.25, 4.25])
        np.testing.assert_array_equal(edge.data[1:, 2:], img[:8, :7])
        assert np.isnan(edge.data[0, :]).all()
        assert np.isnan(edge.data[:, :2]).all()
        assert edge.mask[0, :].all()
        assert edge.mask[:, :2].all()
        assert edge.mask[4, 4]
        assert edge.mask[1:, 2:].sum() == 1
        np.testing.assert_allclose(edge.weights[edge.mask], 0.0)

        full = stars[1]
        # (x=12, y=12) is fully interior: an unpadded, unmasked cutout.
        np.testing.assert_allclose(full.cutout_center, [4.0, 4.0])
        np.testing.assert_array_equal(full.data, img[8:17, 8:17])
        assert full.mask.sum() == 0
        np.testing.assert_allclose(full.weights, 1.0)


class TestComponentConfig:
    def test_cfg_component_count_respected(self):
        stars = _make_stars(4.0, n_stars=4)
        stamp, comps = psf._analytic_psf_stamp(
            4.0,
            1,
            49,
            3.0,
            stars=stars,
            phot_cfg={"psf_analytic_components": 1},
        )
        assert stamp._autophot_fitted is True
        assert len(comps) == 1
        assert np.nansum(stamp.data) == pytest.approx(1.0)
        st = np.asarray(stamp.data, float)
        truth = _truth_prf(4.0, 49)
        a = np.nansum(st * truth) / np.nansum(st**2)
        assert a == pytest.approx(1.0, rel=0.02)

    def test_four_component_request_fits_instead_of_falling_back(self):
        stamp, comps = psf._analytic_psf_stamp(
            4.0, 1, 49, 3.0, stars=_make_stars(4.0, n_stars=5),
            phot_cfg={"psf_analytic_components": 4},
        )
        assert stamp._autophot_fitted is True
        assert len(stamp._autophot_star_fits) == 5
        assert 1 <= len(comps) <= 4  # weak components may collapse
        assert np.sum(stamp.data) == pytest.approx(1.0)

    @pytest.mark.parametrize("n_stars", [1, 2])
    def test_sparse_stars_match_truth(self, n_stars):
        stars = _make_stars(4.0, n_stars=n_stars)
        stamp, _ = psf._analytic_psf_stamp(4.0, 1, 49, 3.0, stars=stars)
        assert stamp._autophot_fitted is True
        assert len(stamp._autophot_star_fits) == n_stars
        assert np.nansum(stamp.data) == pytest.approx(1.0)
        st = np.asarray(stamp.data, float)
        truth = _truth_prf(4.0, 49)
        a = np.nansum(st * truth) / np.nansum(st**2)
        assert a == pytest.approx(1.0, rel=0.02)


class TestSparseFallbackPolicy:
    @pytest.mark.parametrize(
        "n,width,floor,expected",
        [
            (0, 2.0, 6, None),
            (2, 2.0, 6, None),
            (3, 2.0, 6, 1),
            (4, 2.5, 6, 1),
            (5, 2.5, 6, 1),
            (6, 2.0, 10, None),
            (4, 2.0, 4, None),
            (5, 2.51, 6, None),
        ],
    )
    def test_sparse_fallback_scope(self, n, width, floor, expected):
        cfg = {"psf_sparse_single_moffat": True, "psf_empirical_min_stars": floor}
        assert main_mod._analytic_fallback_components(cfg, width, n) == expected
        assert main_mod._analytic_fallback_components({}, width, n) is None

    def test_sparse_fallback_single_moffat(self):
        cfg = {"psf_sparse_single_moffat": True, "psf_analytic_components": 3}
        stars = _make_stars(2.0, n_stars=5)
        model, comps = psf._analytic_psf_stamp(
            2.0,
            1,
            25,
            TRUTH_BETA,
            stars=stars,
            phot_cfg=cfg,
            max_components=main_mod._analytic_fallback_components(
                cfg, 2.0, len(stars)
            ),
        )
        assert model._autophot_fitted and len(comps) == 1
        assert model._autophot_kind == "analytic-moffat"
        assert np.sum(model.data) == pytest.approx(1.0)
        assert cfg["psf_analytic_components"] == 3
        truth = _truth_prf(2.0, 25)
        amplitude = np.sum(model.data * truth) / np.sum(model.data**2)
        assert amplitude == pytest.approx(1.0, rel=0.02)
