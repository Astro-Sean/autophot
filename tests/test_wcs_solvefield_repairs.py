"""Tests for solve-field integration repairs.

Covers:
- .corr/.match pixel-convention normalization at extraction (FITS 1-based ->
  astropy 0-based) and the refit CRPIX convention.
- Passthrough flag validation against the local solve-field binary.
- allow_fallback_to_existing_on_solve_fail semantics inside plate_solve.
- The target-containment gate on the adopted WCS.
"""

import os
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from autophot.pipeline.wcs import (
    WCSSolver,
    _best_wcs_match_separation_stats_arcsec,
    _drop_flag,
    _extract_corr_points_from_solve_field,
    _filter_solvefield_args,
    _parse_solvefield_flags,
    _remove_solver_side_products,
    _wcs_match_separation_stats_arcsec,
)


def _simple_wcs(ra0=150.0, dec0=2.0, scale_arcsec=1.0, nx=100, ny=100):
    """Plain TAN WCS centered on the frame."""
    w = WCS(naxis=2)
    w.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    w.wcs.crval = [ra0, dec0]
    s = scale_arcsec / 3600.0
    w.wcs.cd = np.array([[-s, 0.0], [0.0, s]])
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _write_corr(path, x0, y0, ra, dec):
    """Write a .corr-like FITS table with FITS 1-based field coords."""
    tbl = Table(
        [np.asarray(x0) + 1.0, np.asarray(y0) + 1.0, ra, dec],
        names=["field_x", "field_y", "index_ra", "index_dec"],
    )
    tbl.write(path, format="fits", overwrite=True)


def test_corr_extraction_normalizes_to_zero_based(tmp_path):
    """Extracted .corr coords must produce ~zero residuals at origin=0."""
    w = _simple_wcs()
    rng = np.random.default_rng(0)
    x0 = rng.uniform(10, 90, 12)
    y0 = rng.uniform(10, 90, 12)
    ra, dec = w.all_pix2world(x0, y0, 0)

    corr = tmp_path / "synth.corr"
    _write_corr(corr, x0, y0, ra, dec)

    out = _extract_corr_points_from_solve_field(str(corr))
    assert out is not None
    ex_x, ex_y, ex_ra, ex_dec = out
    # The 1-based field coords must come back 0-based.
    np.testing.assert_allclose(ex_x, x0, atol=1e-9)
    np.testing.assert_allclose(ex_y, y0, atol=1e-9)

    med, p95 = _wcs_match_separation_stats_arcsec(
        w, ex_x, ex_y, ex_ra, ex_dec
    )
    # A ~sqrt(2)-pixel convention error at 1"/pix would read ~1.4 arcsec.
    assert med < 0.01
    assert p95 < 0.01


def test_best_stats_can_detect_minus_one_origin(tmp_path):
    """The {0,+-1} hypothesis test must recover a -1 px origin error."""
    w = _simple_wcs()
    rng = np.random.default_rng(1)
    x0 = rng.uniform(10, 90, 12)
    y0 = rng.uniform(10, 90, 12)
    ra, dec = w.all_pix2world(x0, y0, 0)

    # Feed 1-based coords: the -1 hypothesis is the truth.
    med, p95, shift = _best_wcs_match_separation_stats_arcsec(
        w, x0 + 1.0, y0 + 1.0, ra, dec
    )
    assert shift == -1.0
    assert med < 0.01


def test_fit_wcs_from_points_emits_one_based_crpix(tmp_path):
    """Linear refit on 0-based inputs must write FITS 1-based CRPIX."""
    w = _simple_wcs(nx=200, ny=200)
    solver = WCSSolver.__new__(WCSSolver)
    rng = np.random.default_rng(2)
    x0 = rng.uniform(20, 180, 40)
    y0 = rng.uniform(20, 180, 40)
    ra, dec = w.all_pix2world(x0, y0, 0)

    out = solver._fit_wcs_from_points(x0, y0, ra, dec)
    assert out is not None
    kw = out["keywords"]
    # CRPIX is a FITS 1-based keyword: median of 0-based inputs + 1.
    np.testing.assert_allclose(kw["CRPIX1"], np.median(x0) + 1.0, atol=1e-9)
    np.testing.assert_allclose(kw["CRPIX2"], np.median(y0) + 1.0, atol=1e-9)
    # Round-trip: CRVAL/CD/CRPIX should reproduce the truth WCS residuals.
    hdr = fits.Header()
    for k, v in kw.items():
        hdr[k] = v
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    w_fit = WCS(hdr)
    med, _ = _wcs_match_separation_stats_arcsec(w_fit, x0, y0, ra, dec)
    assert med < 0.05


def test_parse_solvefield_flags():
    help_text = (
        "Usage: solve-field [options] [<image-file>]\n"
        "  --scale-low number: minimum field scale\n"
        "  --odds-to-solve number: accept odds above this\n"
        "  -h, --help: print this\n"
    )
    flags = _parse_solvefield_flags(help_text)
    assert "--scale-low" in flags
    assert "--odds-to-solve" in flags
    assert "--logodds" not in flags


def test_filter_solvefield_args_drops_unrecognized(monkeypatch):
    import autophot.pipeline.wcs as wcs_mod

    monkeypatch.setattr(
        wcs_mod,
        "_known_solvefield_flags",
        lambda exe: frozenset({"--scale-low", "--parity", "--tweak-order"}),
    )
    args = [
        "--scale-low", "0.5",
        "--logodds", "1e6",
        "--tweak-order", "3",
        "--parity", "pos",
        "/data/img.fits",
    ]
    out = _filter_solvefield_args(args, "solve-field")
    assert "--logodds" not in out
    assert "1e6" not in out
    assert out[-1] == "/data/img.fits"  # positional input preserved
    assert "--parity" in out


def test_drop_flag_removes_pair_and_bare():
    assert _drop_flag(["--parity", "pos", "--tweak-order", "3"], "--parity") == [
        "--tweak-order",
        "3",
    ]
    assert _drop_flag(["--no-verify", "x"], "--no-verify") == ["x"]


def test_remove_solver_side_products(tmp_path):
    for name in ("img.new", "img-indx.xyls"):
        (tmp_path / name).write_bytes(b"x")
    _remove_solver_side_products(str(tmp_path), "img")
    assert not (tmp_path / "img.new").exists()
    assert not (tmp_path / "img-indx.xyls").exists()


def test_should_verify_input_wcs_truth_table():
    """The verify gate fires only with redo_wcs=False + flag + WCS + sources."""
    from autophot.pipeline.wcs import _should_verify_input_wcs

    assert _should_verify_input_wcs(False, True, True, 20, 8)
    assert not _should_verify_input_wcs(True, True, True, 20, 8)  # redo wins
    assert not _should_verify_input_wcs(False, False, True, 20, 8)
    assert not _should_verify_input_wcs(False, True, False, 20, 8)
    assert not _should_verify_input_wcs(False, True, True, 3, 8)
    assert not _should_verify_input_wcs(False, True, True, None, 8)


def _write_input_fits(path, header):
    rng = np.random.default_rng(3)
    img = rng.normal(100.0, 2.0, (64, 64)).astype(np.float32)
    fits.writeto(path, img, header.copy(), overwrite=True)
    return img


def _solver_cfg(**overrides):
    cfg = {
        "wcs": {
            "solver": "astrometry",
            "redo_wcs": True,
            "projection_type": "SIP",
            "downsample": 1,
            "solve_field_tweak_order": 0,
            "cpulimit": 5,
            "solve_field_total_budget": 20,
            "solve_field_input_wcs_budget": 20,
            "solve_field_use_xylist": False,
            "use_source_extractor": False,
            "allow_fallback_to_existing_on_solve_fail": False,
        },
        "pixel_scale": 1.0,
        "target_ra": 150.0,
        "target_dec": 2.0,
        "fwhm": 3.0,
    }
    cfg["wcs"].update(overrides)
    return cfg


@pytest.mark.skipif(sys.platform == "win32", reason="posix paths assumed")
def test_plate_solve_no_fallback_returns_nan(tmp_path):
    """flag False: a failed solve must return np.nan, not the input WCS."""
    w = _simple_wcs(nx=64, ny=64)
    fpath = tmp_path / "frame.fits"
    img = _write_input_fits(fpath, w.to_header())

    solver = WCSSolver(str(fpath), img, w.to_header(), _solver_cfg())
    solver._run_solve_field = lambda *a, **k: False  # every attempt fails

    out = solver.plate_solve(solvefield_exe=sys.executable)
    assert isinstance(out, float) and np.isnan(out)


@pytest.mark.skipif(sys.platform == "win32", reason="posix paths assumed")
def test_plate_solve_allowed_fallback_returns_header(tmp_path):
    """flag True: a failed solve may return the input header WCS."""
    w = _simple_wcs(nx=64, ny=64)
    fpath = tmp_path / "frame.fits"
    img = _write_input_fits(fpath, w.to_header())

    solver = WCSSolver(
        str(fpath),
        img,
        w.to_header(),
        _solver_cfg(allow_fallback_to_existing_on_solve_fail=True),
    )
    solver._run_solve_field = lambda *a, **k: False

    out = solver.plate_solve(solvefield_exe=sys.executable)
    assert isinstance(out, fits.Header)


@pytest.mark.skipif(sys.platform == "win32", reason="posix paths assumed")
def test_plate_solve_target_containment_rejects_wrong_field(tmp_path):
    """A converged solve that puts the target off-frame must be rejected."""
    # Input/target at (150, 2); solve converges 60" east at 1"/pix on a
    # 64 px frame -> the target lands ~110 px out -> containment fails
    # while the 1800" position tolerance and scale check pass.
    w_in = _simple_wcs(ra0=150.0, dec0=2.0, scale_arcsec=1.0, nx=64, ny=64)
    w_bad = _simple_wcs(
        ra0=150.0 + 60.0 / 3600.0, dec0=2.0, scale_arcsec=1.0, nx=64, ny=64
    )
    fpath = tmp_path / "frame.fits"
    img = _write_input_fits(fpath, w_in.to_header())

    def fake_solve(args, wcs_file, timeout_sec, logpath):
        fits.writeto(
            wcs_file,
            np.zeros((64, 64), dtype=np.float32),
            w_bad.to_header(),
            overwrite=True,
        )
        return True

    solver = WCSSolver(str(fpath), img, w_in.to_header(), _solver_cfg())
    solver._run_solve_field = fake_solve

    out = solver.plate_solve(solvefield_exe=sys.executable)
    assert isinstance(out, float) and np.isnan(out)


@pytest.mark.skipif(sys.platform == "win32", reason="posix paths assumed")
def test_plate_solve_strict_mode_honors_measured_keep(tmp_path, monkeypatch):
    """A measured not-better keep is verification, not fallback: strict
    mode must keep the input WCS rather than failing the frame."""
    import autophot.pipeline.wcs as wcs_mod

    w_in = _simple_wcs(nx=64, ny=64)
    w_sv = _simple_wcs(nx=64, ny=64)
    fpath = tmp_path / "frame.fits"
    img = _write_input_fits(fpath, w_in.to_header())

    def fake_solve(args, wcs_file, timeout_sec, logpath):
        fits.writeto(
            wcs_file,
            np.zeros((64, 64), dtype=np.float32),
            w_sv.to_header(),
            overwrite=True,
        )
        return True

    pts = (
        np.linspace(8, 56, 10),
        np.linspace(8, 56, 10),
        np.full(10, 150.0),
        np.full(10, 2.0),
    )
    stats = iter([(0.069, 0.189, 0.0), (0.074, 0.170, 0.0)])
    monkeypatch.setattr(
        wcs_mod,
        "_extract_corr_points_from_solve_field",
        lambda *a, **k: pts,
    )
    monkeypatch.setattr(
        wcs_mod,
        "_best_wcs_match_separation_stats_arcsec",
        lambda *a, **k: next(stats, (np.nan, np.nan, 0.0)),
    )

    solver = WCSSolver(str(fpath), img, w_in.to_header(), _solver_cfg())
    solver._run_solve_field = fake_solve

    out = solver.plate_solve(solvefield_exe=sys.executable)
    assert isinstance(out, fits.Header)
    assert not solver.solved_new_wcs  # input kept, not replaced by the solve


@pytest.mark.skipif(sys.platform == "win32", reason="posix paths assumed")
def test_plate_solve_strict_mode_adopts_solve_when_keep_unmeasured(
    tmp_path, monkeypatch
):
    """An unmeasurable input keep is vetoed by the strict flag: the
    gate-passed solve is adopted instead of the frame failing."""
    import autophot.pipeline.wcs as wcs_mod

    w_in = _simple_wcs(nx=64, ny=64)
    in_hdr = w_in.to_header()
    in_hdr["CTYPE1"] = "RA---TAN-SIP"
    in_hdr["CTYPE2"] = "DEC--TAN-SIP"
    in_hdr["A_ORDER"] = 2
    in_hdr["A_2_0"] = 1.0e-6
    in_hdr["B_ORDER"] = 2
    in_hdr["B_2_0"] = 1.0e-6
    w_sv = _simple_wcs(nx=64, ny=64)  # TAN-only solve loses the distortion
    fpath = tmp_path / "frame.fits"
    img = _write_input_fits(fpath, in_hdr)

    def fake_solve(args, wcs_file, timeout_sec, logpath):
        fits.writeto(
            wcs_file,
            np.zeros((64, 64), dtype=np.float32),
            w_sv.to_header(),
            overwrite=True,
        )
        return True

    monkeypatch.setattr(
        wcs_mod, "_extract_corr_points_from_solve_field", lambda *a, **k: None
    )
    monkeypatch.setattr(
        wcs_mod, "_extract_match_points_from_solve_field", lambda *a, **k: None
    )

    solver = WCSSolver(str(fpath), img, in_hdr, _solver_cfg())
    solver._run_solve_field = fake_solve

    out = solver.plate_solve(solvefield_exe=sys.executable)
    assert isinstance(out, fits.Header)
    assert solver.solved_new_wcs  # adopted the fresh solve
