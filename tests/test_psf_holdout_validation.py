"""Held-out (out-of-sample) ePSF validation.

build() rebuilds the delivered ePSF on a seeded subset of the fitted
stars and scores it on the stars it never saw -- the only check that
detects ensemble-level bias (all in-sample gates pass on a biased pool).
The measured scatter is stashed on the model
(``_autophot_holdout_flux_scatter``), written to the PSF FITS header
(PSFHO* cards), and folded into ``flux_PSF_err`` in fit().

Also covers the vetting-relaxation record: cuts skipped or weakened to
keep the pool alive are collected into ``psf_relaxed_cuts`` and written
to the PSF FITS header (PSFNCUTR / PSFRCUTS).
"""

import numpy as np
import pandas as pd
import pytest


def _star_field(n_side=4, seed=1, image_size=210, asym_wing=False):
    """Isolated Gaussian-core stars (optional one-sided wing)."""
    rng = np.random.default_rng(seed)
    img = rng.normal(100.0, 5.0, (image_size, image_size))
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    sig = 4.0 / 2.354820045
    step = (image_size - 60) / max(1, n_side - 1)
    pos = [
        (30.0 + i * step, 30.0 + j * step)
        for i in range(n_side)
        for j in range(n_side)
    ]
    for cx, cy in pos:
        core = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig**2))
        wing = (
            np.where(xx > cx, np.exp(-(xx - cx) / 3.0), 0.0)
            if asym_wing
            else 0.0
        )
        img += 3e3 * (core + 0.35 * wing)
    n = len(pos)
    df = pd.DataFrame(
        {
            "x_pix": [p[0] for p in pos],
            "y_pix": [p[1] for p in pos],
            "fwhm": np.full(n, 4.0),
            "flux_radius": np.full(n, 2.4),
            "peak_flux": np.full(n, 3e3),
            "flux_AP": np.full(n, 6e4),
            "a": np.full(n, 1.7),
            "b": np.full(n, 1.7),
            "ELONGATION": np.full(n, 1.2),
            "flags": np.zeros(n),
            "SNR": np.full(n, 40.0),
        }
    )
    return img, df


def _yaml(tmp_path, phot_extra=None, **top):
    phot = {
        "aperture_radius": 5.0,
        "psf_cutout_contamination_check": False,
        "psf_fft_rejection": False,
        "psf_shape_outlier_rejection": False,
    }
    phot.update(phot_extra or {})
    cfg = {
        "fpath": "test.fits",
        "write_dir": str(tmp_path),
        "fwhm": 4.0,
        "scale": 12.0,
        "gain": 1.0,
        "photometry": phot,
    }
    cfg.update(top)
    return cfg


def _build(tmp_path, phot_extra=None, plot=True, **top):
    from autophot.photometry.psf import PSF

    img, df = _star_field()
    p = PSF(_yaml(tmp_path, phot_extra, **top), img)
    epsf, _ = p.build(psfSources=df, plot=plot)
    return p, epsf


class TestHoldoutValidation:
    def test_metrics_recorded_on_model_and_header(self, tmp_path):
        p, epsf = _build(
            tmp_path, {"psf_holdout_min_stars": 8}, plot=True
        )
        assert epsf is not None
        ho = p.psf_holdout
        assert ho is not None, "held-out validation did not run"
        # 16 stars, 70% train -> 5 held out.
        assert ho["n_holdout"] == 5
        assert ho["n_train"] == 11
        assert np.isfinite(ho["flux_scatter"])
        assert ho["flux_scatter"] >= 0.0
        assert getattr(
            epsf, "_autophot_holdout_flux_scatter", np.nan
        ) == pytest.approx(ho["flux_scatter"])

        from astropy.io import fits

        psf_files = list(tmp_path.glob("PSF_model_image_*.fits"))
        assert psf_files, "no PSF FITS written"
        hdr = fits.getheader(psf_files[0])
        assert hdr["PSFHON"] == 5
        assert np.isfinite(hdr["PSFHOFS"])

    def test_skipped_on_thin_pool(self, tmp_path):
        # Default min is 12; the 16-star field passes it, so force the
        # thin-pool regime via the config floor instead.
        p, epsf = _build(
            tmp_path, {"psf_holdout_min_stars": 30}, plot=True
        )
        assert epsf is not None
        assert p.psf_holdout is None

    def test_scatter_feeds_flux_error(self):
        """A model tagged with held-out scatter must produce larger
        flux_PSF_err than the untagged model, by the quadrature term."""
        from autophot.photometry.psf import PSF, _analytic_psf_stamp

        gain = 2.0
        exposure_time = 30.0
        model, _ = _analytic_psf_stamp(3.0, 1, 31, 4.765, stars=None)
        yy, xx = np.mgrid[:96, :96]
        pos = np.array([[30.3, 32.6], [64.4, 55.1]])
        fluxes = np.array([50000.0, 80000.0])
        image_e = np.zeros((96, 96))
        for (x, y), f in zip(pos, fluxes):
            image_e += model.evaluate(xx, yy, flux=f, x_0=x, y_0=y)
        image_adu = image_e / gain
        cfg = {
            "fwhm": 3.0,
            "gain": gain,
            "read_noise": 0.0,
            "exposure_time": exposure_time,
            "imageFilter": "r",
            "pixel_scale": 1.0,
            "scale": 15,
            "photometry": {
                "aperture_radius": 5.0,
                "fitting_xy_bounds": 2.0,
                "psf_fit_shape_bright_min_arcsec": 0.0,
                "psf_fit_positive_flux": True,
                "do_AperturePhotometry": False,
                "psf_target_fit_shape_boost": 1.0,
            },
        }
        sources = pd.DataFrame(
            {"x_pix": pos[:, 0], "y_pix": pos[:, 1], "counts_AP": fluxes}
        )

        def _fit(m):
            return PSF(cfg, image_adu, header={}).fit(
                epsf_model=m,
                sources=sources.copy(),
                background_rms=np.full_like(image_adu, 0.5),
                plot=False,
            )

        base = _fit(model)
        model2, _ = _analytic_psf_stamp(3.0, 1, 31, 4.765, stars=None)
        model2._autophot_holdout_flux_scatter = 0.1
        tagged = _fit(model2)

        e0 = base["flux_PSF_err"].to_numpy(float)
        e1 = tagged["flux_PSF_err"].to_numpy(float)
        f1 = tagged["flux_PSF"].to_numpy(float)
        assert np.all(np.isfinite(e0))
        # The floor term is a strict addition in quadrature.
        np.testing.assert_allclose(
            e1,
            np.sqrt(e0**2 + (0.1 * np.abs(f1)) ** 2),
            rtol=0.15,
        )

    def test_config_floor_applies_without_holdout(self):
        """psf_flux_err_model_frac alone must inflate flux_PSF_err."""
        from autophot.photometry.psf import PSF, _analytic_psf_stamp

        gain = 1.0
        model, _ = _analytic_psf_stamp(3.0, 1, 31, 4.765, stars=None)
        yy, xx = np.mgrid[:96, :96]
        image_e = model.evaluate(xx, yy, flux=50000.0, x_0=48.0, y_0=48.0)
        cfg = {
            "fwhm": 3.0,
            "gain": gain,
            "exposure_time": 1.0,
            "imageFilter": "r",
            "pixel_scale": 1.0,
            "scale": 15,
            "photometry": {
                "aperture_radius": 5.0,
                "fitting_xy_bounds": 2.0,
                "psf_fit_shape_bright_min_arcsec": 0.0,
                "psf_flux_err_model_frac": 0.05,
                "do_AperturePhotometry": False,
                "psf_target_fit_shape_boost": 1.0,
            },
        }
        sources = pd.DataFrame(
            {"x_pix": [48.0], "y_pix": [48.0], "counts_AP": [50000.0]}
        )
        res = PSF(cfg, image_e, header={}).fit(
            epsf_model=model,
            sources=sources,
            background_rms=np.full_like(image_e, 0.5),
            plot=False,
        )
        assert res["flux_PSF_err"].iloc[0] >= 0.05 * res["flux_PSF"].iloc[
            0
        ] * 0.95


class TestRelaxedCutRecord:
    def test_skipped_saturation_cut_is_recorded(self, tmp_path):
        # Every star exceeds the saturate cut, so applying it would empty
        # the pool: the keep-floor must skip it AND record the skip.
        p, _ = _build(
            tmp_path,
            {"psf_holdout_validate": False, "psf_min_candidates": 8},
            plot=True,
            saturate=1000.0,
        )
        joined = " ".join(p.psf_relaxed_cuts).lower()
        assert p.psf_relaxed_cuts, "no relaxation events captured"
        assert "saturation" in joined or "saturat" in joined
