"""Regression tests for banned-position disk exclusion and verification.

The single-pixel ``XY_PriorBan`` lookup (``SFFTLmap[int(x-0.5),
int(y-0.5)]``) fails open: a ban position that misses the detected
SubSource island containing the transient's flux is silently dropped,
and the crowded-mode (ECP) backend has no ``XY_PriorBan`` channel at
all.  The disk rasterisation fixes both failure modes by expanding
bans to a pixel region that is applied to the *solve inputs only* -
the transient keeps its flux in the delivered difference image.

The ``Active-Mask`` verification turns "the transient was banned" from
a log claim into a checkable fact: any solve-active pixel inside a ban
disk is an exclusion failure (BANMISS/TGTACTPX header cards).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autophot.subtraction.run_sfft import (
    _ban_coverage_stats,
    _ban_disk_mask,
    _extract_anomaly_xy,
    _prior_ban_solve_xy,
    _write_post_anomaly_sources_csv,
)


class TestBanDiskMask:
    def test_rasterizes_disk_at_one_based_position(self):
        # 1-based position (11, 21) -> 0-based pixel (10, 20)
        m = _ban_disk_mask(np.array([[11.0, 21.0]]), (50, 60), 3.0)
        assert m[20, 10]
        assert m[22, 10] and not m[24, 10]  # radius ~3
        assert m[20, 12] and not m[20, 14]
        assert int(m.sum()) in range(25, 40)

    def test_multiple_positions_union(self):
        m = _ban_disk_mask(
            np.array([[11.0, 21.0], [30.0, 40.0]]), (50, 60), 2.0
        )
        assert m[20, 10] and m[39, 29]

    def test_empty_and_zero_radius(self):
        assert not _ban_disk_mask(None, (10, 10), 3.0).any()
        assert not _ban_disk_mask(
            np.array([[5.0, 5.0]]), (10, 10), 0.0
        ).any()
        assert not _ban_disk_mask(
            np.empty((0, 2)), (10, 10), 3.0
        ).any()

    def test_nan_position_skipped(self):
        m = _ban_disk_mask(
            np.array([[11.0, 21.0], [np.nan, np.nan]]), (50, 60), 2.0
        )
        assert int(m.sum()) > 0 and m[20, 10]


class TestPriorBanSolveXY:
    def test_expands_positions_into_disk_pixels(self):
        xy = np.array([[11.0, 21.0]])
        disk = _ban_disk_mask(xy, (50, 60), 3.0)
        out = _prior_ban_solve_xy(xy, disk)
        assert out.shape[0] > 1
        # Every listed disk pixel is present in 1-based coords
        assert (11.0, 21.0) in {tuple(r) for r in np.round(out, 3)}

    def test_no_disk_returns_input(self):
        xy = np.array([[11.0, 21.0]])
        out = _prior_ban_solve_xy(xy, None)
        assert out.shape == (1, 2)

    def test_disk_only_when_no_positions(self):
        disk = np.zeros((10, 10), bool)
        disk[4:7, 4:7] = True
        out = _prior_ban_solve_xy(None, disk)
        assert out.shape == (9, 2)
        assert (5.0, 5.0) in {tuple(r) for r in out}  # 0-based +1


class TestBanCoverageStats:
    def _active(self, shape=(60, 60)):
        a = np.zeros(shape, dtype=bool)
        a[10:50, 10:50] = True  # big active region
        return a

    def test_position_on_active_pixels_is_missed(self):
        active = self._active()
        stats = _ban_coverage_stats(active, np.array([[21.0, 21.0]]), 3.0)
        assert stats["n_total"] == 1
        assert stats["n_missed"] == 1
        assert stats["active_px"] > 0

    def test_position_off_active_pixels_is_covered(self):
        active = self._active()
        stats = _ban_coverage_stats(active, np.array([[5.0, 5.0]]), 3.0)
        assert stats["n_covered"] == 1 and stats["active_px"] == 0

    def test_disk_edge_overlap_counts(self):
        active = self._active()
        # Position just outside the active region but disk overlaps it
        stats = _ban_coverage_stats(active, np.array([[8.0, 20.0]]), 3.0)
        assert stats["n_missed"] == 1 and stats["active_px"] > 0

    def test_nan_position_counts_as_covered(self):
        active = self._active()
        stats = _ban_coverage_stats(
            active, np.array([[np.nan, np.nan]]), 3.0
        )
        assert stats["n_covered"] == 1


class TestAnomalyUnion:
    def test_extra_xy_unioned_into_csv(self, tmp_path):
        prep = {"PostAnomaly-XY": np.array([[5.0, 6.0], [7.0, 8.0]])}
        extra = np.array([[7.0, 8.0], [9.0, 10.0]])
        n = _write_post_anomaly_sources_csv(
            prep, None, str(tmp_path), "base", extra_xy=extra
        )
        assert n == 3
        df = pd.read_csv(tmp_path / "SFFT_PostAnomaly_Sources_base.csv")
        assert len(df) == 3
        assert {tuple(r) for r in df.to_numpy()} == {
            (5.0, 6.0),
            (7.0, 8.0),
            (9.0, 10.0),
        }

    def test_extra_xy_alone_writes_csv(self, tmp_path):
        n = _write_post_anomaly_sources_csv(
            {}, pd.DataFrame(), str(tmp_path), "base",
            extra_xy=np.array([[3.0, 4.0]]),
        )
        assert n == 1
        assert (tmp_path / "SFFT_PostAnomaly_Sources_base.csv").exists()

    def test_no_anomalies_writes_nothing(self, tmp_path):
        n = _write_post_anomaly_sources_csv(
            {}, pd.DataFrame(), str(tmp_path), "base", extra_xy=None
        )
        assert n == 0
        assert not (tmp_path / "SFFT_PostAnomaly_Sources_base.csv").exists()

    def test_extract_from_flag_columns(self):
        df = pd.DataFrame(
            {
                "X_IMAGE_REF_SCI_MEAN": [1.0, 2.0, 3.0],
                "Y_IMAGE_REF_SCI_MEAN": [4.0, 5.0, 6.0],
                "MASK_PostAnomaly": [0, 1, 0],
            }
        )
        xy = _extract_anomaly_xy({"SExCatalog-SubSource": df}, None)
        assert xy.shape == (1, 2)
        assert xy[0].tolist() == [2.0, 5.0]


class TestQualityFlagBit:
    def test_subtraction_flags_set_bit(self):
        from autophot.core.quality_flags import (
            QualityFlag,
            aggregate_epoch_flags,
        )

        out = {"is_detection": False}
        qf = aggregate_epoch_flags(
            out, photometry_flags=["target_subtraction_resid_hot"]
        )
        assert qf & QualityFlag.SUBTRACTION_TARGET_RISK
        assert "SUBTRACTION_TARGET_RISK" in qf.flag_names()

    def test_clean_epoch_no_bit(self):
        from autophot.core.quality_flags import (
            QualityFlag,
            aggregate_epoch_flags,
        )

        qf = aggregate_epoch_flags({"is_detection": False}, photometry_flags=[])
        assert not (qf & QualityFlag.SUBTRACTION_TARGET_RISK)


class TestSExParamFlagsShim:
    """SFFT <=1.7.3 AutoCrowdedPrep.GenSatMask hardcodes a SExParam without
    'FLAGS' while forwarding ONLY_FLAGS, killing every crowded-mode run that
    sets a flag restriction.  run_sfft patches PY_SEx.PS to append 'FLAGS'
    when one is requested but absent."""

    def test_appends_flags_when_restriction_requested(self):
        from autophot.subtraction.run_sfft import _ensure_flags_in_sexparam

        out = _ensure_flags_in_sexparam(["X_IMAGE", "Y_IMAGE"], [0, 1])
        assert out == ["X_IMAGE", "Y_IMAGE", "FLAGS"]

    def test_noop_when_flags_present_or_unrestricted(self):
        from autophot.subtraction.run_sfft import _ensure_flags_in_sexparam

        sp = ["X_IMAGE", "FLAGS"]
        assert _ensure_flags_in_sexparam(sp, [0, 1]) is sp
        assert _ensure_flags_in_sexparam(["X_IMAGE"], None) == ["X_IMAGE"]
        assert _ensure_flags_in_sexparam(None, [0, 1]) is None

    def test_shim_installed_on_py_sex(self):
        pytest.importorskip("sfft")
        from sfft.utils.pyAstroMatic.PYSEx import PY_SEx

        assert getattr(PY_SEx.PS, "_autophot_flags_patch", False)
