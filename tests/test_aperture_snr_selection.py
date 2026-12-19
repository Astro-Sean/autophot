"""Tests for S/N-optimal aperture radius selection.

Under ``photometry.aperture_radius_method='snr'`` the delivered radius
maximises E(r)/sigma(r) on the median curve of growth, with sigma(r)
measured on blank apertures.  For a Gaussian PSF on a uniform sky the
theoretical optimum is ~0.673 FWHM (Howell 1989); the delivered radius
is additionally floored by ``aperture_snr_min_ee_frac`` and
``min_aperture_radius_fwhm``.  The fallback chain is
empirical -> analytic -> EE inversion.
"""

from __future__ import annotations

import numpy as np
import pytest

from autophot.photometry.aperture import Aperture
from tests.test_aperture_ee_selection import _gauss_field, _yaml


def _snr_radius(img, sources, fwhm, bkg=2.0, **phot):
    phot.setdefault("aperture_radius_method", "snr")
    cfg = _yaml(fwhm, **phot)
    cfg["rng_seed"] = 1234
    _, r_fwhm, _ = Aperture(cfg, img).measure_optimum_radius(
        sources=sources.copy(),
        plot=False,
        n_jobs=1,
        background_rms=np.full_like(img, bkg),
    )
    return r_fwhm


class TestSnROptimalRadius:
    def test_gaussian_field_recovers_snr_optimum(self):
        """On a Gaussian field with no radius floor, the delivered radius
        should land near the analytic sky-limited optimum (~0.673 FWHM,
        EE ~71%), well below the EE-95% radius (~1.04 FWHM)."""
        img, sources, fwhm = _gauss_field()
        r = _snr_radius(
            img, sources, fwhm, min_aperture_radius_fwhm=0.0,
            aperture_snr_min_ee_frac=0.0,
        )
        assert np.isfinite(r)
        assert 0.4 < r < 1.0

    def test_delivered_radius_below_ee_radius(self):
        """Whatever the argmax details, the S/N radius must be strictly
        below the EE-95% radius on the same field."""
        img, sources, fwhm = _gauss_field()
        r_snr = _snr_radius(img, sources, fwhm)
        _, r_ee, _ = Aperture(_yaml(fwhm), img).measure_optimum_radius(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            background_rms=np.full_like(img, 2.0),
        )
        assert r_snr < r_ee

    def test_min_aperture_floor_binds(self):
        """With the default 0.75 FWHM floor and the Gaussian optimum at
        ~0.67, the delivered radius must not go below the floor."""
        img, sources, fwhm = _gauss_field()
        r = _snr_radius(img, sources, fwhm)
        assert r >= 0.75 - 1e-6

    def test_min_ee_frac_floor_binds(self):
        """A high min-EE floor must pull the delivered radius up even
        when the S/N argmax sits lower."""
        img, sources, fwhm = _gauss_field()
        r = _snr_radius(
            img, sources, fwhm,
            min_aperture_radius_fwhm=0.0,
            aperture_snr_min_ee_frac=0.9,
        )
        # r90 for a Gaussian is ~0.92 FWHM.
        assert r > 0.75

    def test_deterministic_with_seed(self):
        img, sources, fwhm = _gauss_field()
        r1 = _snr_radius(img, sources, fwhm)
        r2 = _snr_radius(img, sources, fwhm)
        assert r1 == pytest.approx(r2)

    def test_analytic_fallback_when_blanks_impossible(self, monkeypatch):
        """If the blank-aperture curve cannot be measured, the analytic
        annulus-noise model still yields an S/N optimum near the Gaussian
        value (floored at the 0.75 FWHM minimum)."""
        import autophot.photometry.aperture as ap_mod

        def _no_blanks(image_e, radii_px, *a, **k):
            n = len(radii_px)
            return np.full(n, np.nan), np.zeros(n, dtype=int)

        monkeypatch.setattr(ap_mod, "_aperture_noise_curve", _no_blanks)
        img, sources, fwhm = _gauss_field()
        r = _snr_radius(img, sources, fwhm)
        assert np.isfinite(r)
        assert 0.7 <= r <= 1.0

    def test_falls_back_to_ee_when_no_noise_model(self, monkeypatch):
        """When neither the empirical nor the analytic noise model can be
        built, the selection must degrade to the EE radius."""
        import autophot.photometry.aperture as ap_mod

        def _no_blanks(image_e, radii_px, *a, **k):
            n = len(radii_px)
            return np.full(n, np.nan), np.zeros(n, dtype=int)

        monkeypatch.setattr(ap_mod, "_aperture_noise_curve", _no_blanks)
        img, sources, fwhm = _gauss_field()
        cfg = _yaml(fwhm, aperture_radius_method="snr")
        cfg["rng_seed"] = 1234
        _, r_snr, _ = Aperture(cfg, img).measure_optimum_radius(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            background_rms=None,
        )
        _, r_ee, _ = Aperture(_yaml(fwhm), img).measure_optimum_radius(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            background_rms=None,
        )
        assert np.isfinite(r_snr)
        assert r_snr == pytest.approx(r_ee)

    def test_invalid_method_falls_back_to_ee(self):
        img, sources, fwhm = _gauss_field()
        r = _snr_radius(img, sources, fwhm, aperture_radius_method="bogus")
        _, r_ee, _ = Aperture(_yaml(fwhm), img).measure_optimum_radius(
            sources=sources.copy(),
            plot=False,
            n_jobs=1,
            background_rms=np.full_like(img, 2.0),
        )
        assert r == pytest.approx(r_ee)


class TestNoiseCurve:
    def test_sigma_grows_with_radius(self):
        """Blank-aperture scatter must grow monotonically-ish with radius
        on a flat noisy sky (sigma ~ r for white noise)."""
        from autophot.photometry.aperture import _aperture_noise_curve

        img, sources, fwhm = _gauss_field()
        radii = np.arange(0.5, 3.01, 0.5) * fwhm
        sigma, n_ok = _aperture_noise_curve(
            img,
            radii,
            fwhm,
            source_xy=sources[["x_pix", "y_pix"]].to_numpy(float),
            n_trials=100,
            min_valid=20,
            seed=7,
        )
        ok = np.isfinite(sigma)
        assert np.count_nonzero(ok) >= 3
        s_ok = sigma[ok]
        # sigma(r) must increase with radius; for white noise it grows
        # faster than r once the annulus-median term (~A/sqrt(N_ann)) is
        # included, so only assert growth, not a specific power law.
        assert s_ok[-1] > 2.0 * s_ok[0]
        assert np.all(np.diff(s_ok) > -0.5 * s_ok[:-1])

    def test_positions_avoid_sources(self):
        """Blank apertures must not overlap detected sources: the
        measured scatter on this field should match pure sky noise."""
        from autophot.photometry.aperture import _aperture_noise_curve

        img, sources, fwhm = _gauss_field(flux=3e6)
        radii = np.array([fwhm])
        sigma, n_ok = _aperture_noise_curve(
            img,
            radii,
            fwhm,
            source_xy=sources[["x_pix", "y_pix"]].to_numpy(float),
            n_trials=100,
            min_valid=20,
            seed=3,
        )
        assert np.isfinite(sigma[0])
        # Pure-sky expectation: scatter of (sum - med*area) ~ sigma_sky
        # * sqrt(A * (1 + A/N_ann)); require within a factor of 2 to
        # allow for undetected-source clipping.
        area = np.pi * fwhm**2
        assert sigma[0] < 2.0 * 2.0 * np.sqrt(2.0 * area)
