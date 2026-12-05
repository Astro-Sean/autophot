"""Regression tests for the difference-image output mask.

A finite pixel inside the universal mask can carry raw input flux into
the difference image - e.g. a saturated star whose template footprint
was blanked leaves DIFF ~= SCI - Conv(~0) ~= SCI - and reads as a
bright transient downstream.  The full invalid mask (no-data inputs +
universal source mask) must therefore be re-imposed on the output
products, not just the NaN/zero input pixels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autophot.subtraction.run_sfft import (
    _achievable_finite_floor,
    _combine_output_masks,
    _remask_diff_fits,
    _validate_diff_product,
)


class TestCombineOutputMasks:
    def test_unions_source_mask_with_invalid_inputs(self):
        combined = np.zeros((10, 10), dtype=bool)
        combined[0, 0] = True
        prior = np.zeros((10, 10), dtype=bool)
        prior[5, 5] = True
        prior[0, 0] = True  # overlap counted once
        out = _combine_output_masks(combined, prior)
        assert out[0, 0] and out[5, 5]
        assert int(out.sum()) == 2

    def test_none_source_mask_returns_inputs(self):
        combined = np.zeros((4, 4), dtype=bool)
        combined[1, 1] = True
        out = _combine_output_masks(combined, None)
        assert out.sum() == 1 and out[1, 1]

    def test_does_not_mutate_inputs(self):
        combined = np.zeros((4, 4), dtype=bool)
        prior = np.ones((4, 4), dtype=bool)
        _combine_output_masks(combined, prior)
        assert not combined.any()

    def test_shape_mismatch_source_mask_ignored(self):
        combined = np.zeros((4, 4), dtype=bool)
        prior = np.ones((6, 6), dtype=bool)
        out = _combine_output_masks(combined, prior)
        assert out.shape == (4, 4) and not out.any()


class TestRemaskDiffFits:
    def _write_diff(self, path, data):
        fits.writeto(path, np.asarray(data, dtype=np.float32), overwrite=True)

    def test_masked_bright_pixels_become_nan(self, tmp_path):
        # Saturated star footprint: template blanked -> diff kept raw
        # science flux (~55k) at masked pixels.
        rng = np.random.default_rng(0)
        data = rng.normal(0.0, 10.0, (50, 50)).astype(np.float32)
        data[20:25, 20:25] = 55000.0
        mask = np.zeros((50, 50), dtype=bool)
        mask[19:26, 19:26] = True
        p = tmp_path / "diff.fits"
        self._write_diff(p, data)
        n_new, _ = _remask_diff_fits(str(p), mask)
        out = fits.getdata(p)
        assert np.all(~np.isfinite(out[mask]))
        assert n_new == int(np.count_nonzero(np.isfinite(data) & mask))

    def test_unmasked_pixels_unchanged(self, tmp_path):
        rng = np.random.default_rng(1)
        data = rng.normal(5.0, 10.0, (40, 40)).astype(np.float32)
        mask = np.zeros((40, 40), dtype=bool)
        mask[0:5, 0:5] = True
        p = tmp_path / "diff.fits"
        self._write_diff(p, data)
        _remask_diff_fits(str(p), mask)
        out = fits.getdata(p)
        np.testing.assert_array_equal(out[~mask], data[~mask])

    def test_existing_nans_preserved(self, tmp_path):
        data = np.full((30, 30), 100.0, dtype=np.float32)
        data[10:12, 10:12] = np.nan
        mask = np.zeros((30, 30), dtype=bool)
        mask[15:18, 15:18] = True
        p = tmp_path / "diff.fits"
        self._write_diff(p, data)
        _, n_tot = _remask_diff_fits(str(p), mask)
        out = fits.getdata(p)
        assert np.all(~np.isfinite(out[10:12, 10:12]))
        assert np.all(~np.isfinite(out[mask]))
        assert n_tot == int(np.count_nonzero(~np.isfinite(out)))

    def test_shape_mismatch_raises(self, tmp_path):
        data = np.zeros((20, 20), dtype=np.float32)
        mask = np.ones((10, 10), dtype=bool)
        p = tmp_path / "diff.fits"
        self._write_diff(p, data)
        with pytest.raises(ValueError):
            _remask_diff_fits(str(p), mask)

    def test_end_to_end_saturated_star_scenario(self, tmp_path):
        # Reproduce the reported failure: sci ~55k at a saturated
        # footprint, ref ~0 (blanked) -> diff ~ sci.  The combined output
        # mask must invalidate it while leaving the clean unmasked
        # subtraction untouched.
        rng = np.random.default_rng(2)
        data = rng.normal(0.0, 38.0, (80, 80)).astype(np.float32)
        data[30:36, 30:36] = rng.normal(54000.0, 200.0, (6, 6)).astype(np.float32)
        universal = np.zeros((80, 80), dtype=bool)
        universal[29:37, 29:37] = True  # saturated footprint
        combined = np.zeros((80, 80), dtype=bool)
        combined[60:62, 60:62] = True  # chip-gap pixels
        out_mask = _combine_output_masks(combined, universal)
        p = tmp_path / "diff.fits"
        self._write_diff(p, data)
        _remask_diff_fits(str(p), out_mask)
        out = fits.getdata(p)
        assert np.all(~np.isfinite(out[universal]))
        assert np.all(~np.isfinite(out[combined]))
        np.testing.assert_array_equal(out[~out_mask], data[~out_mask])
        assert np.isfinite(out[50, 50])


class TestValidateDiffProduct:
    """Finite-fraction floor must scale with achievable coverage.

    Regression: with a template ~76.5% invalid the diff can be finite on
    at most ~23.5% of the frame, so a fixed 25% floor rejected a perfect
    subtraction (run_sfft exited 1 and the caller kept the diff anyway).
    """

    def _write_diff(self, path, data):
        fits.writeto(path, np.asarray(data, dtype=np.float32), overwrite=True)

    def _diff(self, shape=(100, 100), finite_frac=1.0, seed=0):
        rng = np.random.default_rng(seed)
        d = rng.normal(0.0, 5.0, shape).astype(np.float32)
        n_fin = int(round(finite_frac * d.size))
        d.ravel()[n_fin:] = np.nan
        return d

    def test_accepts_max_coverage_from_mostly_invalid_inputs(self, tmp_path):
        # Template 76.7% invalid (union incl. source mask) -> diff at the
        # achievable 23.3% finite must pass, not raise.
        d = self._diff(finite_frac=0.233)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        frac = _validate_diff_product(str(p), d.shape, frac_invalid_input=0.767)
        assert frac == pytest.approx(0.233, abs=1e-3)

    def test_rejects_sparse_diff_when_inputs_mostly_valid(self, tmp_path):
        # Nearly all-valid inputs -> a 50% finite diff is a bad subtraction.
        d = self._diff(finite_frac=0.50)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        with pytest.raises(RuntimeError, match="finite"):
            _validate_diff_product(str(p), d.shape, frac_invalid_input=0.02)

    def test_rejects_unexplained_extra_nans(self, tmp_path):
        # 76.7% invalid allows ~23.3% coverage; a 10% finite diff lost
        # another ~13% beyond what the inputs require -> reject.
        d = self._diff(finite_frac=0.10)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        with pytest.raises(RuntimeError, match="finite"):
            _validate_diff_product(str(p), d.shape, frac_invalid_input=0.767)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="difference image"):
            _validate_diff_product(str(tmp_path / "nope.fits"), (10, 10), 0.0)

    def test_none_path_raises(self):
        with pytest.raises(RuntimeError):
            _validate_diff_product(None, (10, 10), 0.0)

    def test_shape_mismatch_raises(self, tmp_path):
        d = self._diff(shape=(50, 50), finite_frac=1.0)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        with pytest.raises(RuntimeError, match="shape"):
            _validate_diff_product(str(p), (60, 60), 0.0)

    def test_fewer_than_100_finite_pixels_raises(self, tmp_path):
        d = self._diff(shape=(40, 40), finite_frac=0.05)  # 80 finite px
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        with pytest.raises(RuntimeError, match="100 finite"):
            _validate_diff_product(str(p), d.shape, 0.0)

    def test_constant_diff_raises(self, tmp_path):
        d = np.full((50, 50), 7.5, dtype=np.float32)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        with pytest.raises(RuntimeError, match="constant"):
            _validate_diff_product(str(p), d.shape, 0.0)

    def test_full_coverage_returns_fraction(self, tmp_path):
        d = self._diff(finite_frac=1.0)
        p = tmp_path / "diff.fits"
        self._write_diff(p, d)
        frac = _validate_diff_product(str(p), d.shape, 0.0)
        assert frac == pytest.approx(1.0)


class TestAchievableFiniteFloor:
    """The margin below achievable coverage scales with coverage.

    A fixed 5-percentage-point margin tolerates ~20% relative coverage
    loss when only ~23% of the frame can be finite, so the margin is
    min(0.05, 0.2 * achievable).
    """

    def test_full_coverage_floor(self):
        assert _achievable_finite_floor(0.0) == pytest.approx(0.95)

    def test_low_coverage_tightens(self):
        # achievable = 0.233 -> floor = 0.233 - 0.0466
        assert _achievable_finite_floor(0.767) == pytest.approx(0.1864, abs=1e-3)

    def test_very_low_coverage(self):
        # achievable = 0.10 -> margin = 0.02 -> floor = 0.08, not 0.05
        assert _achievable_finite_floor(0.9) == pytest.approx(0.08)

    def test_degenerate_keeps_sanity_floor(self):
        # achievable = 0.02 -> scaled margin 0.004 -> 0.016 -> clamped to 0.05
        assert _achievable_finite_floor(0.98) == pytest.approx(0.05)

    def test_validate_uses_scaled_margin(self, tmp_path):
        # frac_invalid=0.9: the old fixed 5pp margin (floor 0.05) would
        # accept a 6% finite diff; the scaled floor (0.08) must reject it.
        rng = np.random.default_rng(3)
        d = rng.normal(0.0, 5.0, (100, 100)).astype(np.float32)
        n_fin = int(round(0.06 * d.size))
        d.ravel()[n_fin:] = np.nan
        p = tmp_path / "diff.fits"
        fits.writeto(p, d, overwrite=True)
        with pytest.raises(RuntimeError, match="finite"):
            _validate_diff_product(str(p), d.shape, frac_invalid_input=0.9)
