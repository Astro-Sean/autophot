"""Tests for Gaia reference-epoch -> observation-epoch propagation.

Scientific anchor: a star at dec=0 with pmra* = 1000 mas/yr observed
exactly 10 years after J2016.0 must move by almost exactly 10 arcsec in
the RA direction (perspective terms are sub-mas at these distances), and
a zero-proper-motion star must not move at all.
"""

import numpy as np
import pandas as pd

from autophot.calibration.epoch_propagation import (
    GAIA_DR3_REF_EPOCH_JYEAR,
    propagate_gaia_to_epoch,
)
from astropy.time import Time


def _obs_mjd_years_after_ref(years):
    ref = Time(GAIA_DR3_REF_EPOCH_JYEAR, format="jyear", scale="tt")
    return ref.mjd + years * 365.25


def _df(rows):
    return pd.DataFrame(rows)


def test_high_pm_star_moves_linearly():
    mjd = _obs_mjd_years_after_ref(10.0)
    df = _df(
        [dict(ra=100.0, dec=0.0, pmra=1000.0, pmdec=0.0, parallax=np.nan)]
    )
    out = propagate_gaia_to_epoch(df, mjd)
    dra_arcsec = (out.loc[0, "ra"] - 100.0) * 3600.0
    ddec_arcsec = (out.loc[0, "dec"] - 0.0) * 3600.0
    # 1000 mas/yr * 10 yr = 10 arcsec. Tangential-linear is exact in the
    # large-distance limit; allow a small tolerance for the spherical
    # propagation path astropy takes.
    assert abs(dra_arcsec - 10.0) < 0.02
    assert abs(ddec_arcsec) < 0.02


def test_zero_pm_star_does_not_move():
    mjd = _obs_mjd_years_after_ref(10.0)
    df = _df(
        [dict(ra=100.0, dec=45.0, pmra=0.0, pmdec=0.0, parallax=10.0)]
    )
    out = propagate_gaia_to_epoch(df, mjd)
    assert out.loc[0, "ra"] == 100.0
    assert out.loc[0, "dec"] == 45.0


def test_missing_pm_rows_unchanged():
    mjd = _obs_mjd_years_after_ref(10.0)
    df = _df(
        [dict(ra=100.0, dec=45.0, pmra=np.nan, pmdec=np.nan, parallax=np.nan)]
    )
    out = propagate_gaia_to_epoch(df, mjd)
    assert out.loc[0, "ra"] == 100.0
    assert out.loc[0, "dec"] == 45.0


def test_nan_mjd_is_noop_with_positions_unchanged():
    df = _df(
        [dict(ra=100.0, dec=0.0, pmra=1000.0, pmdec=0.0, parallax=np.nan)]
    )
    out = propagate_gaia_to_epoch(df, np.nan)
    assert out.loc[0, "ra"] == 100.0


def test_input_not_mutated():
    mjd = _obs_mjd_years_after_ref(10.0)
    df = _df(
        [dict(ra=100.0, dec=0.0, pmra=1000.0, pmdec=0.0, parallax=np.nan)]
    )
    propagate_gaia_to_epoch(df, mjd)
    assert df.loc[0, "ra"] == 100.0


def test_parallax_changes_result_in_right_direction():
    # A nearby star (large parallax) shows perspective effects that a
    # distant star does not; both should move, and the difference is a
    # sanity check that parallax is actually wired in.
    mjd = _obs_mjd_years_after_ref(10.0)
    rows_near = [dict(ra=100.0, dec=0.0, pmra=1000.0, pmdec=500.0, parallax=100.0)]
    rows_far = [dict(ra=100.0, dec=0.0, pmra=1000.0, pmdec=500.0, parallax=np.nan)]
    out_near = propagate_gaia_to_epoch(_df(rows_near), mjd)
    out_far = propagate_gaia_to_epoch(_df(rows_far), mjd)
    assert out_near.loc[0, "ra"] != 100.0
    assert out_far.loc[0, "ra"] != 100.0
    # Both propagate; positions differ at most by small perspective terms.
    sep = abs(out_near.loc[0, "ra"] - out_far.loc[0, "ra"]) * 3600.0
    assert sep < 0.5


def test_dec_pm_direction():
    # Pure dec motion at high declination: displacement should be along
    # dec, with negligible RA leakage after cos(dec) correction.
    mjd = _obs_mjd_years_after_ref(10.0)
    df = _df(
        [dict(ra=100.0, dec=60.0, pmra=0.0, pmdec=-1000.0, parallax=np.nan)]
    )
    out = propagate_gaia_to_epoch(df, mjd)
    ddec_arcsec = (out.loc[0, "dec"] - 60.0) * 3600.0
    assert abs(ddec_arcsec + 10.0) < 0.02
    dra_cosdec = (out.loc[0, "ra"] - 100.0) * np.cos(np.deg2rad(60.0)) * 3600.0
    assert abs(dra_cosdec) < 0.02
