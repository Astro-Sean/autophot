"""Tests for the EE-based aperture selection and aperture correction.

Covers the devil's-advocate audit repairs:

* optimum_radius_ee_frac / vet_ee_frac / max_radius_fwhm config knobs are
  honoured and change the delivered radius to the analytic expectation
  (the radius is an EE convention, not an S/N optimum).
* compute_aperture_correction returns the analytic EE fraction ratio for a
  Gaussian PSF measured under the delivered-flux (annulus-subtracted)
  convention, and enforces CoG monotonicity at the science radius.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from autophot.photometry.aperture import Aperture


def _gauss_field(fwhm=4.0, seed=7, n=5, sky=100.0, sky_rms=2.0, flux=3e4):
    """Grid of isolated Gaussian stars on a noisy sky.

    Returns the image with the sky PEDESTAL removed (noise retained):
    production calls run on the globally background-subtracted working
    image, and the CoG/annulus conventions operate on that image.
    """
    rng = np.random.default_rng(seed)
    sigma = fwhm / 2.355
    ny = nx = 300
    img = rng.normal(0.0, sky_rms, (ny, nx))
    yy, xx = np.mgrid[0:ny, 0:nx]
    rows = []
    pos = [(x, y) for x in np.linspace(60, 240, n)
           for y in np.linspace(60, 240, n)]
    for cx, cy in pos:
        img += flux * np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
        )
        rows.append(dict(x_pix=float(cx), y_pix=float(cy), SNR=400.0))
    return img, pd.DataFrame(rows), fwhm


def _yaml(fwhm, **phot):
    cfg = {
        "fwhm": fwhm,
        "gain": 1.0,
        "exposure_time": 60.0,
        "write_dir": "/tmp",
        "base": "t",
        "photometry": {},
    }
    cfg["photometry"].update(phot)
    return cfg


class TestEEFractionConfig:
    def test_ee_frac_changes_delivered_radius(self):
        """ee_frac=0.80 must deliver ~r80 (0.76 FWHM for a Gaussian),
        not the default 0.95 (~1.04 FWHM)."""
        img, sources, fwhm = _gauss_field()
        bkg = np.full_like(img, 2.0)
        _, r95, _ = Aperture(
            _yaml(fwhm), img
        ).measure_optimum_radius(
            sources=sources.copy(), plot=False, n_jobs=1,
            background_rms=bkg,
        )
        _, r80, _ = Aperture(
            _yaml(fwhm, optimum_radius_ee_frac=0.80), img
        ).measure_optimum_radius(
            sources=sources.copy(), plot=False, n_jobs=1,
            background_rms=bkg,
        )
        assert 0.9 < r95 < 1.5
        assert 0.6 < r80 < 1.0
        assert r80 < r95

    def test_max_radius_fwhm_config_respected(self):
        img, sources, fwhm = _gauss_field()
        bkg = np.full_like(img, 2.0)
        # A 2.0-FWHM truncation still contains >95% of a Gaussian's flux.
        _, r_fwhm, _ = Aperture(
            _yaml(fwhm, optimum_radius_max_radius_fwhm=2.0), img
        ).measure_optimum_radius(
            sources=sources.copy(), plot=False, n_jobs=1,
            background_rms=bkg,
        )
        assert np.isfinite(r_fwhm)
        assert r_fwhm <= 2.0


class TestApertureCorrectionConvention:
    def test_correction_matches_gaussian_ee(self):
        """At ap=1.0 FWHM a Gaussian encloses E=0.9375 -> correction
        -2.5log10(1/0.9375) = -0.070 mag (5-FWHM normalization ~ total)."""
        img, sources, fwhm = _gauss_field(sky_rms=2.0)
        sources["flux_AP"] = 3e4
        bkg = np.full_like(img, 2.0)
        # Image is pedestal-subtracted (production convention); the annulus
        # then measures only the residual local sky near zero.
        corr, corr_err = Aperture(_yaml(fwhm), img).compute_aperture_correction(
            image=img,
            sources=sources.copy(),
            fwhm=fwhm,
            ap_size=1.0 * fwhm,
            background_rms=bkg,
            plot=False,
        )
        assert np.isfinite(corr)
        # Normalised at 5 FWHM (E~1.0); annulus removes the sky pedestal.
        assert abs(corr - (-0.070)) < 0.03
        assert corr_err > 0 or not np.isfinite(corr_err)

    def test_correction_handles_nonmonotonic_profile(self):
        """A masked/noise dip at the science radius must not corrupt frac:
        enforcing monotonicity yields the same answer as a clean field."""
        img, sources, fwhm = _gauss_field()
        sources["flux_AP"] = 3e4
        bkg = np.full_like(img, 2.0)
        corr_clean, _ = Aperture(_yaml(fwhm), img).compute_aperture_correction(
            image=img, sources=sources.copy(),
            fwhm=fwhm, ap_size=1.0 * fwhm, background_rms=bkg, plot=False,
        )
        # Punch a negative hole in one star at ~1 FWHM (masked dip).
        img2 = img.copy()
        x0 = int(round(sources.iloc[0]["x_pix"]))
        y0 = int(round(sources.iloc[0]["y_pix"]))
        img2[y0, x0 + 4] -= 8e4
        corr_dip, _ = Aperture(_yaml(fwhm), img2).compute_aperture_correction(
            image=img2, sources=sources.copy(),
            fwhm=fwhm, ap_size=1.0 * fwhm, background_rms=bkg, plot=False,
        )
        assert np.isfinite(corr_dip)
        # Median over ~25 stars should be essentially unchanged.
        assert abs(corr_dip - corr_clean) < 0.01
