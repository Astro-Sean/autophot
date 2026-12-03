"""Propagate reference-frame catalog positions to the observation epoch.

Gaia DR3 positions are quoted at the reference epoch J2016.0.  Images
taken years later place high-proper-motion calibrators anywhere from tens
of mas to several arcsec away from their catalog positions.  Cross-matching
them against epoch-of-observation detections then either drops them from
the zero-point fit or misaligns the match - a kinematically selected bias
of the calibrator sample, since high-proper-motion stars are preferentially
nearby disk stars with distinct colours.

Propagation uses ``astropy``'s space-motion machinery (ERFA).  Gaia
``pmra`` already carries the cos(dec) factor, matching astropy's
``pm_ra_cosdec``.  Sources without a finite proper motion are left
unchanged; sources without a usable parallax are propagated at a very
large distance, which is exactly the tangential linear approximation.
Radial velocity is unknown for most stars and set to zero - over the
decade-scale baselines relevant here, the neglected perspective terms are
sub-mas except for the very nearest stars, far below the error made by
not propagating at all.

Non-Gaia catalogs (Pan-STARRS, SDSS, APASS, 2MASS) do not publish the
proper motions needed for this correction; their mean-epoch positions are
an irreducible uncertainty that the cross-match radius must absorb.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

log = logging.getLogger(__name__.rsplit(".", 1)[-1])

# Gaia DR3 reference epoch.  EDR3 shares it; DR2 (J2015.5) is unused here.
GAIA_DR3_REF_EPOCH_JYEAR = 2016.0

# Stand-in distance for sources with missing/invalid parallax.  At this
# distance apply_space_motion reduces to tangential linear propagation and
# any residual parallax correction is far below a microarcsecond.
_FAR_DISTANCE_PC = 1.0e7

# Parallaxes below this are treated as noise rather than distance
# information; negative and zero values always fall in this bin.
_MIN_PARALLAX_MAS = 0.01


def propagate_gaia_to_epoch(
    df: pd.DataFrame,
    obs_mjd: float,
    *,
    ref_epoch_jyear: float = GAIA_DR3_REF_EPOCH_JYEAR,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Propagate Gaia ``ra``/``dec`` from the reference epoch to ``obs_mjd``.

    Parameters
    ----------
    df
        Table with ``ra``, ``dec`` (deg) and, for propagation to apply,
        ``pmra``, ``pmdec`` (mas/yr; pmra cos-dec included, Gaia convention)
        and optionally ``parallax`` (mas).  Rows without finite proper
        motion are returned unchanged.
    obs_mjd
        Observation epoch as Modified Julian Date.  Non-finite input makes
        the call a no-op.
    ref_epoch_jyear
        Catalog reference epoch in Julian years (Gaia DR3: 2016.0).
    logger
        Optional logger for displacement statistics.

    Returns
    -------
    A copy of ``df`` with ``ra``/``dec`` at the observation epoch.  The
    input is never mutated.
    """
    logger = logger if logger is not None else log

    if obs_mjd is None or not np.isfinite(obs_mjd):
        logger.warning(
            "No finite observation MJD; Gaia positions left at J%.1f. "
            "High-proper-motion calibrators may be mismatched.",
            ref_epoch_jyear,
        )
        return df.copy()

    missing_cols = [
        c for c in ("ra", "dec", "pmra", "pmdec") if c not in df.columns
    ]
    if missing_cols:
        logger.warning(
            "Cannot propagate Gaia positions: missing columns %s.",
            missing_cols,
        )
        return df.copy()

    out = df.copy()
    if out.empty:
        return out

    pmra = pd.to_numeric(out["pmra"], errors="coerce").to_numpy(float)
    pmdec = pd.to_numeric(out["pmdec"], errors="coerce").to_numpy(float)
    ra = pd.to_numeric(out["ra"], errors="coerce").to_numpy(float)
    dec = pd.to_numeric(out["dec"], errors="coerce").to_numpy(float)

    has_pm = (
        np.isfinite(pmra)
        & np.isfinite(pmdec)
        & np.isfinite(ra)
        & np.isfinite(dec)
        & ((pmra != 0.0) | (pmdec != 0.0))
    )
    n_pm = int(has_pm.sum())
    if n_pm == 0:
        return out

    if "parallax" in out.columns:
        plx = pd.to_numeric(out["parallax"], errors="coerce").to_numpy(float)
    else:
        plx = np.full(len(out), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_pc = np.where(
            np.isfinite(plx) & (plx > _MIN_PARALLAX_MAS),
            1.0e3 / plx,
            _FAR_DISTANCE_PC,
        )

    ref_time = Time(ref_epoch_jyear, format="jyear", scale="tt")
    obs_time = Time(float(obs_mjd), format="mjd", scale="utc")

    coords = SkyCoord(
        ra=ra[has_pm] * u.deg,
        dec=dec[has_pm] * u.deg,
        distance=dist_pc[has_pm] * u.pc,
        pm_ra_cosdec=pmra[has_pm] * u.mas / u.yr,
        pm_dec=pmdec[has_pm] * u.mas / u.yr,
        radial_velocity=np.zeros(n_pm) * u.km / u.s,
        frame="icrs",
        obstime=ref_time,
    )
    import warnings

    import erfa

    # ERFA notes "distance overridden" for sources at the large stand-in
    # distance (parallax below _MIN_PARALLAX_MAS): that override is the
    # intended tangential-linear limit, not a problem.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*distance overridden.*", category=erfa.ErfaWarning
        )
        moved = coords.apply_space_motion(new_obstime=obs_time)

    ra_new = ra.copy()
    dec_new = dec.copy()
    ra_new[has_pm] = moved.ra.deg
    dec_new[has_pm] = moved.dec.deg

    # Displacement statistics in arcsec, cos(dec)-corrected for RA.
    with np.errstate(invalid="ignore"):
        dra = (ra_new - ra) * np.cos(np.deg2rad(dec)) * 3600.0
        ddec = (dec_new - dec) * 3600.0
    disp = np.hypot(dra, ddec)
    disp_pm = disp[has_pm]
    n_big = int(np.sum(disp_pm > 1.0))
    logger.info(
        "Propagated %d Gaia positions from J%.1f to MJD %.2f: "
        "median displacement %.3f arcsec, max %.3f arcsec, "
        "%d sources moved by more than 1 arcsec.",
        n_pm,
        ref_epoch_jyear,
        float(obs_mjd),
        float(np.median(disp_pm)),
        float(np.max(disp_pm)),
        n_big,
    )

    out["ra"] = ra_new
    out["dec"] = dec_new
    return out
