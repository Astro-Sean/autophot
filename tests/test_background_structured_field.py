"""Regression tests for background-mesh behavior on structured fields.

Encodes the checks that adjudicated the devil's-advocate review of the
background subsystem:

* The per-regime ``min_box`` floor must let ``mesh_scale`` take effect in
  crowded/nebulous regimes (previously dead code under the shared 128 px
  floor).
* The biweight+sigma-clip mesh must stay unbiased in a crowded field even
  when most box pixels are masked (the permissive ``exclude_percentile``
  exists because strict values make the estimator fail outright).
* ``remove_local_surface`` must be flux-neutral on a clean field (no
  transient-wing absorption).
* ``zero_threshold=0`` must treat exact zeros as valid data (documented
  difference-image setting), while the default must still mask them.
* A total Background2D failure must surface ``background_fallback`` in the
  result dict rather than returning an unflagged flat surface.
* The local-structure gate must skip the fit on a flat residual field and
  run it on a structured one.
"""

from __future__ import annotations

import numpy as np
import pytest

import autophot.pipeline.background as bg_mod
from autophot.pipeline.background import BackgroundSubtractor


@pytest.fixture
def base_config(tmp_path):
    return {
        "saturate": 1.0e9,
        "fpath": str(tmp_path / "sci.fits"),
        "background": {},
        "photometry": {},
    }


def _moffat_stamp(shape, x0, y0, peak, fwhm, beta=2.5):
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    r = np.hypot(x - x0, y - y0)
    alpha = 0.653 * fwhm
    return peak * (1.0 + (r / alpha) ** 2) ** (-beta)


class TestRegimeMinBoxIsLive:
    def test_min_box_controls_floor(self, base_config):
        sub = BackgroundSubtractor(base_config)
        img = np.random.default_rng(0).normal(1000, 30, (2048, 2048))
        bs_small, _, _ = sub._compute_box_sizes(
            img, None, fwhm_pixels=4.0, mesh_scale=8.0, min_box=64
        )
        bs_big, _, _ = sub._compute_box_sizes(
            img, None, fwhm_pixels=4.0, mesh_scale=8.0, min_box=128
        )
        assert bs_small[0] < bs_big[0], (
            f"min_box=64 gave {bs_small[0]}, min_box=128 gave {bs_big[0]} - "
            "the floor is not being applied"
        )
        assert bs_small[0] <= 65

    def test_regime_tables_carry_min_box(self, base_config):
        sub = BackgroundSubtractor(base_config)
        rng = np.random.default_rng(0)
        img = rng.normal(1000, 30, (256, 256))
        params = sub._classify_field(img, np.zeros_like(img, bool))
        assert "min_box" in params
        assert params["min_box"] > 0


class TestCrowdedMeshUnbiased:
    def test_dense_field_median_sky(self, base_config):
        """~60% masked dense field: mesh median must stay within 2% of truth."""
        rng = np.random.default_rng(5)
        ny = nx = 256
        sky, sig = 1000.0, 30.0
        img = rng.normal(sky, sig, (ny, nx))
        y, x = np.mgrid[0:ny, 0:nx]
        for _ in range(400):
            sx, sy = rng.integers(0, ny, 2)
            img += rng.uniform(1e3, 3e4) * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 4.0)
        res = BackgroundSubtractor(base_config).remove(img)
        med = float(np.nanmedian(res["background"]))
        assert abs(med - sky) / sky < 0.02, (
            f"crowded-field mesh median {med:.2f} vs true sky {sky}"
        )
        assert res["background_fallback"] is False
        assert res["background_method"] in ("mesh", "mesh_retry")


class TestLocalSurfaceNeutralOnCleanField:
    def test_no_wing_absorption(self, base_config):
        """Aperture flux through remove_local_surface on a clean diff-like
        image must change by <1% (no wing eating)."""
        rng = np.random.default_rng(3)
        ny = nx = 300
        sig, fwhm = 20.0, 5.0
        cx = cy = 150
        img = rng.normal(0.0, sig, (ny, nx))
        img += _moffat_stamp((ny, nx), cx, cy, 5.0e4, fwhm)
        y, x = np.mgrid[0:ny, 0:nx]
        ap = np.hypot(x - cx, y - cy) <= 4
        before = float(np.sum(img[ap]))
        out, _, _, _ = BackgroundSubtractor(base_config).remove_local_surface(
            img,
            x0=cx,
            y0=cy,
            box_half_size=int(25 * fwhm),
            fwhm_pixels=fwhm,
            exclude_inner_radius=2.0 * fwhm,
            plot=False,
        )
        after = float(np.sum(out[ap]))
        assert abs(after - before) / abs(before) < 0.01, (
            f"clean-field aperture flux changed by "
            f"{100 * (after - before) / before:.2f}%"
        )


class TestZeroThresholdSemantics:
    def test_zero_threshold_zero_keeps_zeros(self, base_config):
        cfg = dict(base_config)
        cfg["background"] = {"zero_threshold": 0.0}
        img = np.random.default_rng(0).normal(1000, 30, (128, 128))
        img[40:60, 40:60] = 0.0
        res = BackgroundSubtractor(cfg).remove(img)
        # Exact zeros are valid data here: they must not enter the
        # coordinate-frame defects mask.
        assert not np.any(res["hardware_defects_mask"][40:60, 40:60])

    def test_default_threshold_masks_zeros(self, base_config):
        img = np.random.default_rng(0).normal(1000, 30, (128, 128))
        img[40:60, 40:60] = 0.0
        res = BackgroundSubtractor(base_config).remove(img)
        assert np.all(res["hardware_defects_mask"][40:60, 40:60])


class TestFlatFallbackFlag:
    def test_failed_mesh_flags_fallback(self, base_config, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("synthetic Background2D failure")

        monkeypatch.setattr(bg_mod, "Background2D", _boom)
        img = np.random.default_rng(0).normal(1000, 30, (128, 128))
        res = BackgroundSubtractor(base_config).remove(img)
        assert res["background_fallback"] is True
        assert res["background_method"] == "flat_fallback"
        # Fallback surface is a global-median fill (constant to within
        # numerical/post-processing noise of the 1000-ADU sky).
        assert float(np.nanstd(res["background"])) < 1e-2


class TestLocalStructureGate:
    def _run(self, cfg, img, cx, cy, fwhm):
        return BackgroundSubtractor(cfg).remove_local_surface(
            img,
            x0=cx,
            y0=cy,
            box_half_size=int(25 * fwhm),
            fwhm_pixels=fwhm,
            exclude_inner_radius=2.0 * fwhm,
            plot=False,
        )

    def test_flat_residual_skips_fit(self, base_config):
        cfg = dict(base_config)
        cfg["background"] = {"local_min_structure_ratio": 1.0}
        img = np.random.default_rng(0).normal(0.0, 20.0, (300, 300))
        out, _, _, meta = self._run(cfg, img, 150, 150, 5.0)
        assert meta.get("skipped") == "flat_residual"
        np.testing.assert_array_equal(out, img)

    def test_structured_residual_fits(self, base_config):
        # Structure the fit can act on must be *unmasked*: a broad tilt and
        # a low bump below the local 5-sigma detection threshold carry real
        # large-scale signal without tripping the source mask.
        cfg = dict(base_config)
        cfg["background"] = {"local_min_structure_ratio": 1.0}
        rng = np.random.default_rng(0)
        img = rng.normal(0.0, 20.0, (300, 300))
        y, x = np.mgrid[0:300, 0:300]
        img += (
            1.0 * (x - 150.0)
            + 60.0 * np.exp(-(((x - 170.0) / 60.0) ** 2 + ((y - 150.0) / 60.0) ** 2))
        )
        _, _, _, meta = self._run(cfg, img, 150, 150, 5.0)
        assert meta.get("skipped") is None


class TestMaskEdgeFlattenIsLive:
    def test_masked_band_receives_smoothed_background(self, base_config, monkeypatch):
        """The normalized convolution must write finite values next to masks."""
        img = np.random.default_rng(0).normal(100.0, 5.0, (200, 200))
        mask = np.zeros_like(img, dtype=bool)
        mask[90:110, 90:110] = True

        def fake_estimate(self, image, mask, box_size, filter_size, exclude_percentile=90.0):
            y, x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
            return True, x.astype(float), np.ones_like(image, dtype=float), 100.0

        monkeypatch.setattr(
            BackgroundSubtractor, "_estimate_background", fake_estimate
        )
        cfg = dict(base_config)
        cfg["background"] = {"global_mask_edge_flatten": True}
        res = BackgroundSubtractor(cfg).remove(img, mask=mask, fwhm=4.0, plot=False)
        # A 4-px ring immediately outside the masked square is the correction
        # band.  The exact value is local, but a live convolution must alter
        # the raw x-gradient there; the old NaN numerator left it untouched.
        yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
        left_band = res["background"][92:108, 86:90]
        assert np.all(np.isfinite(left_band))
        assert np.max(np.abs(left_band - xx[92:108, 86:90])) > 0.1


class TestLocalSurfaceProtectsNegativeSources:
    def test_negative_wings_are_masked_from_local_fit(self, base_config):
        """A fading/negative target must not donate its wings to the sky fit."""
        fwhm = 5.0
        img = _moffat_stamp((301, 301), 150, 150, -5000.0, fwhm, beta=2.0)
        y, x = np.mgrid[0:301, 0:301]
        ap = np.hypot(x - 150, y - 150) <= 25
        before = float(np.sum(img[ap]))

        def run(detect_negative):
            cfg = dict(base_config)
            cfg["background"] = {
                "local_min_structure_ratio": 0.0,
                "local_source_mask_detect_negative": detect_negative,
            }
            out, _, _, _ = BackgroundSubtractor(cfg).remove_local_surface(
                img,
                x0=150,
                y0=150,
                box_half_size=int(25 * fwhm),
                fwhm_pixels=fwhm,
                exclude_inner_radius=2.0 * fwhm,
                plot=False,
                precomputed_rms=np.full_like(img, 20.0),
            )
            return float(np.sum(out[ap])) - before

        protected = run(True)
        unprotected = run(False)
        assert abs(protected) < abs(unprotected)

    def test_nonfinite_flat_fallback_fails_loudly(self, base_config, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("synthetic Background2D failure")

        monkeypatch.setattr(bg_mod, "Background2D", _boom)
        monkeypatch.setattr(
            bg_mod,
            "sigma_clipped_stats",
            lambda *a, **k: (np.nan, np.nan, np.nan),
        )
        monkeypatch.setattr(
            bg_mod, "biweight_sky_sigma", lambda *a, **k: np.nan
        )
        img = np.random.default_rng(0).normal(1000, 30, (128, 128))
        with pytest.raises(RuntimeError, match="flat fallback"):
            BackgroundSubtractor(base_config).remove(img)
