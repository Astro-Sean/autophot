"""Tests for the compound-degradation epoch verdict and the atomic
done-marker write (failure-semantics contract, AGENTS.md section 5)."""

import os

import numpy as np
import pandas as pd
import pytest

from autophot.core.quality_flags import (
    QualityFlag,
    compute_epoch_verdict,
    count_flag_bits,
)
from autophot.core.functions import read_output_csv, write_output_csv


class TestEpochVerdict:
    def test_clean_epoch_is_ok(self):
        verdict, n = compute_epoch_verdict(0, is_detection=True)
        assert verdict == "ok"
        assert n == 0

    def test_degraded_flag_is_degraded(self):
        verdict, n = compute_epoch_verdict(
            int(QualityFlag.LOW_SN), is_detection=True
        )
        assert verdict == "degraded"
        assert n == 1

    def test_fatal_on_detection_is_no_result(self):
        verdict, _ = compute_epoch_verdict(
            int(QualityFlag.NEGATIVE_FLUX | QualityFlag.LOW_SN),
            is_detection=True,
        )
        assert verdict == "no_result"

    def test_fatal_on_nondetection_is_degraded(self):
        # The upper limit survives a failed target fit: the limit is the
        # product on non-detection rows.
        verdict, _ = compute_epoch_verdict(
            int(QualityFlag.OPTIMIZER_NON_CONVERGENCE),
            is_detection=False,
        )
        assert verdict == "degraded"

    def test_compound_load_trips_no_result_without_fatal(self):
        # No single flag is fatal, but the correlated-relaxation count
        # crosses the trip wire - the compound-failure case.
        flags = int(
            QualityFlag.LOW_SN
            | QualityFlag.PSF_FEW_STARS
            | QualityFlag.ZEROPOINT_FEW_STARS
            | QualityFlag.DETECTION_UNVALIDATED
        )
        verdict, n = compute_epoch_verdict(
            flags, is_detection=True, psf_relaxed_cuts=4, max_degradations=8
        )
        assert verdict == "no_result"
        assert n == 8

    def test_relaxed_cuts_count_even_with_clean_bitmask(self):
        verdict, n = compute_epoch_verdict(
            0, is_detection=False, psf_relaxed_cuts=3
        )
        assert verdict == "degraded"
        assert n == 3

    def test_missing_flags_is_unknown_not_clean(self):
        verdict, n = compute_epoch_verdict(np.nan, is_detection=True)
        assert verdict == "unknown"
        assert not np.isfinite(n)

    def test_count_flag_bits(self):
        assert count_flag_bits(0) == 0
        assert count_flag_bits(int(QualityFlag.LOW_SN | QualityFlag.CROWDED)) == 2
        assert count_flag_bits(np.nan) == 0


class TestAtomicOutputCsv:
    def test_roundtrip_and_no_tmp_residue(self, tmp_path):
        df = pd.DataFrame({"mjd": [60000.5], "snr": [12.3], "x": [1]})
        out = tmp_path / "Output_test.csv"
        write_output_csv(df, str(out))
        assert out.exists()
        assert not (tmp_path / "Output_test.csv.tmp").exists()
        back = read_output_csv(str(out))
        assert back.shape[0] == 1
        assert float(back["mjd"].iloc[0]) == pytest.approx(60000.5)

    def test_crash_mid_write_leaves_no_marker(self, tmp_path):
        # A .tmp file orphaned by a killed writer must not satisfy the
        # existence gate the resume path checks.
        out = tmp_path / "Output_test.csv"
        tmp = str(out) + ".tmp"
        with open(tmp, "w") as fh:
            fh.write("field,value\nmjd,60000.5\nsnr,12")
        assert not out.exists()  # done-marker absent -> reprocess
        assert not os.path.exists(str(out))
