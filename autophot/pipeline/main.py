#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 28 13:55:18 2022
@author: seanbrennan

Photometry pipeline for CCD/NIR images.

Inputs:
    - FITS (-f): The FITS file containing the image data.
    - YAML (-c): Configuration file specifying parameters for the pipeline.
    - Optional: -temp flag to prepare a template image.

Setup:
    - Working directory: Where all output files will be saved.
    - Logging: Logs all operations and errors for debugging and tracking.
    - Metadata: Extracts and sets up metadata such as Modified Julian Date (MJD), gain, read noise, saturation level, exposure time, filter, and pixel scale.

WCS (World Coordinate System):
    - Validates and solves the WCS information in the FITS header.
    - Refines the WCS solution for better accuracy.
    - Persists the updated WCS information back to the FITS header.

Preprocessing:
    - Cosmic-ray removal: Identifies and removes cosmic rays from the image.
    - Background modeling: Estimates and subtracts the background noise.
    - Trim/recrop: Trims or recrops the image to focus on the region of interest.
    - Optional north-up reprojection: Aligns the image so that north is up and east is left.

Sources:
    - Builds or downloads a catalog of reference sources.
    - Measures the Full Width at Half Maximum (FWHM) of sources.
    - Determines the optimum aperture for photometry.
    - Performs aperture or ePSF+PSF photometry on detected sources.

Calibration:
    - Fits zeropoints to calibrate the photometry.
    - Writes the calibration information to the FITS headers.

Template Subtraction:
    - Aligns the science image with a template image.
    - Optionally uses the ZOGY algorithm for subtraction.
    - Applies background correction to the difference image.

Target:
    - Measures the target at the expected coordinates.
    - Calculates Signal-to-Noise Ratio (SNR) and detection limits.
    - Saves the updated FITS files and CSV outputs.
"""

if __package__ in (None, ""):
    # Support "python <path>" execution: expose the repo root and
    # anchor the package so relative imports resolve.
    import os as _os
    import sys as _sys

    _sys.path.insert(
        0,
        _os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        ),
    )
    __package__ = "autophot.pipeline"

import contextlib

# Safeguard: force BLAS/OpenMP to 1 thread before any scientific imports (avoids exhausting
# process/thread limits when using multiprocessing on HPC; OpenBLAS often defaults to 128).
import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env] = "1"

# =============================================================================
# Imports
# =============================================================================

# Standard Library
import argparse
import datetime
import hashlib
import logging
import re
import shutil
import sys
import time
import uuid
import warnings
from collections import OrderedDict
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Optional

import astropy.wcs as WCS

# Third-Party Libraries
import numpy as np
import pandas as pd
import yaml
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata.utils import Cutout2D, NoOverlapError, overlap_slices
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.centroids import centroid_2dg, centroid_com, centroid_sources
from scipy.cluster.hierarchy import fclusterdata
from scipy.spatial import cKDTree

# SATURATE sentinels for "no saturation limit": np.inf during processing,
# a large finite value in FITS output (headers cannot store inf).
SATURATE_INTERNAL_FALLBACK = np.inf
SATURATE_FITS_FALLBACK = 1e10

AUTOPHOT_VERSION = "unknown"
try:
    AUTOPHOT_VERSION = _pkg_version("autophot")
except Exception as _e:
    logging.debug("Could not resolve installed autophot version: %s", _e)
try:
    # When running from a source checkout (clone or editable install) the
    # adjacent pyproject.toml describes the code actually executing - the
    # installed-dist lookup above would report a stale or missing version.
    _pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if _pyproject.is_file():
        import tomllib

        with open(_pyproject, "rb") as _fh:
            _src_version = tomllib.load(_fh).get("project", {}).get("version")
        if _src_version:
            AUTOPHOT_VERSION = str(_src_version)
except Exception as _e:
    logging.debug("Could not read version from pyproject.toml: %s", _e)

# Local Modules
from ..photometry.aperture import (
    Aperture,
    exposure_seconds_from_header,
    gain_e_per_adu_from_header,
    resolve_gain_e_per_adu,
)
from .background import BackgroundSubtractor
from ..calibration.catalog import (
    Catalog,
    catalog_magsys,
    cross_match_sources,
    _catalog_cone_radius_arcmin,
)
from .cosmic import RemoveCosmicRays
from ..core.functions import (
    STATUS,
    SATURATE_SENTINEL_MIN,
    VERBOSE_LEVELS,
    AutophotYaml,
    ColoredLevelFormatter,
    ConsoleLevelFilter,
    PlainFormatter,
    SuppressStdout,
    _bounded_centroid,
    _keep_floor_cut,
    _sfft_actual_convd,
    _sfft_difference_gain,
    _sfft_match_bad_mask,
    _sfft_photometric_flux_correction,
    ascii_kv,
    ascii_table,
    beta_aperture,
    beta_psf,
    border_msg,
    biweight_sky_sigma,
    check_input_config,
    convert_to_mjd_astropy,
    dict_to_string_with_hashtag,
    external_weight_to_rms,
    flux_upper_limit,
    format_config_errors,
    get_header,
    get_image,
    get_image_and_header,
    get_instrument_config,
    load_telescope_config,
    log_exception,
    log_result,
    log_status,
    log_step,
    log_warning_from_exception,
    metrics_table,
    canonical_target_name,
    display_target_name,
    odd,
    pix_dist,
    quadrature_add,
    resolve_verbose_level,
    safe_fits_write,
    silence_noisy_loggers,
    stat_block,
    stat_pairs,
    strict_config_enabled,
    verbose_to_console_level,
    which_exe,
    write_output_csv,
    FILTER_HEADER_CANDIDATES,
    NON_FILTER_VALUES,
    find_filter_header_key,
)
from ..core.log_format import (
    begin_stage,
    end_stage,
    final_summary,
    install_warning_tagger,
    reset_run_state,
    run_header,
)
from ..core.quality_flags import (
    QualityFlag,
    aggregate_epoch_flags,
    compute_epoch_verdict,
)

# Clamp third-party chatter before the heavy imports below trigger it
# (arviz backend detection via emcee in photometry.psf, reproject/dask
# progress lines in subtraction.templates).
silence_noisy_loggers()

from .fwhm import Find_FWHM
from ..analysis.limits import BETA_APERTURE_SIGMA_N, Limits, _analytic_psf_for_injection
from ..analysis.plot import Plot
from ..analysis.target_verification import (
    RESULT_FIELDS as _VERIFY_RESULT_FIELDS,
    run_target_verification,
)
from ..photometry.psf import PSF, _psf_mask_distances
from ..subtraction.templates import Templates
from ..subtraction import run_IDC
from ..subtraction.run_sex import SExtractorWrapper
from .wcs import WCSSolver, get_wcs, invalidate_wcs_cache
from ..calibration.zeropoint import Zeropoint

# TODO: add trimming if the template image is smaller than the science image


# =============================================================================
# Utility Functions
# =============================================================================


def _safe_wcs_from_header(header, silent=True):
    """
    Return a valid celestial WCS from a FITS header, else None.

    Thin wrapper over get_wcs so all call sites share the same validation.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict-like
        FITS header to extract WCS from
    silent : bool
        If True, suppress warnings about invalid WCS

    Returns
    -------
    wcs : astropy.wcs.WCS or None
        Valid WCS object with celestial coordinates, or None if invalid
    """
    return get_wcs(header, silent=silent)


def _process_memory_gb():
    """Return ``(rss_gb, peak_rss_gb)`` for this process, or ``None``.

    Reads ``/proc/self/status`` (Linux); falls back to ``getrusage`` peak
    where /proc is unavailable.  ``ru_maxrss`` is a monotonic peak, not a
    per-image delta, so the start-of-image baseline is taken from RSS.
    """
    try:
        rss = hwm = None
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / 1.0e6  # kB -> GB
                elif line.startswith("VmHWM:"):
                    hwm = float(line.split()[1]) / 1.0e6
        if rss is not None:
            return rss, hwm
    except OSError:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is kB on Linux, bytes on macOS.
        peak_gb = peak / 1.0e9 if sys.platform == "darwin" else peak / 1.0e6
        return peak_gb, peak_gb
    except Exception as _e:
        logging.debug("Could not determine process memory usage: %s", _e)
        return None


def _norm_filter_token(s: str) -> str:
    """Normalize a filter token for telescope.yml mapping lookup.

    Strips whitespace, uppercases, and converts spaces/hyphens to underscores
    so that e.g. header 'ZTF r' matches mapping key 'ZTF_r'.
    """
    return re.sub(r"[\s\-_#]+", "", str(s).strip()).upper()


# Band tokens accepted as resolved filters. Compared lowercased, so a
# deliberate 'Y' (PS1) or 'R' (Cousins) mapping is left untouched.
_KNOWN_BAND_TOKENS = {
    "u",
    "g",
    "r",
    "i",
    "z",
    "y",
    "w",
    "b",
    "v",
    "j",
    "h",
    "k",
}


def _heuristic_filter_mapping(raw_filter: str) -> str:
    """
    Telescope-blind heuristic to map raw filter names to standard catalog bands.

    Examples:
        gp_astrodon_2018 -> g
        rp -> r
        ip -> i
        zp -> z
        Sloan_g -> g
        I -> I
        i_bess -> I
    """
    f = str(raw_filter).strip().lower().replace(" ", "").replace("-", "_")

    # A bare uppercase UBVRI/JHK letter is read literally: 'I' is
    # Johnson-Cousins, not Sloan i. Headers that mean Sloan despite an
    # uppercase token belong in telescope.yml, not this fallback.
    raw_s = str(raw_filter).strip()
    if raw_s in {"U", "B", "V", "R", "I", "J", "H", "K"}:
        return raw_s

    # Bessell / Cousins / Johnson keyworded filters are the UBVRI family.
    if any(
        tag in f for tag in ("bess", "cousins", "johnson", "jkc", "high", "special")
    ):
        for part in f.split("_"):
            if len(part) == 1 and part.upper() in {"U", "B", "V", "R", "I"}:
                return part.upper()
            if (
                len(part) == 2
                and part[1] == "p"
                and part[0].upper() in {"U", "B", "V", "R", "I"}
            ):
                return part[0].upper()

    # Standard survey-style suffixes (ZTF, Pan-STARRS style)
    if f in {"gp", "rp", "ip", "zp", "up", "wp"}:
        return f[0]  # gp -> g, rp -> r, etc.

    # Tokens like gp_astrodon_2018, rp_cousins, sloan_g: band is the first part.
    if "_" in f:
        first_part = f.split("_")[0]
        if first_part in {"u", "g", "r", "i", "z", "y", "w", "b", "v", "j", "h", "k"}:
            return first_part
        # Check for trailing p (e.g., gp -> g)
        if len(first_part) == 2 and first_part[1] == "p" and first_part[0] in "ugrizyw":
            return first_part[0]
        # Survey-prefixed names (ztf_i, ps1_r): band is the last part.
        last_part = f.split("_")[-1]
        if last_part in {"u", "g", "r", "i", "z", "y", "w", "b", "v", "j", "h", "k"}:
            return last_part

    # Check for trailing p (e.g., gp -> g)
    if len(f) == 2 and f[1] == "p" and f[0] in "ugrizyw":
        return f[0]

    # Tokens like g782/r784/i705/z623 -> leading band letter + digits
    if len(f) >= 2 and f[0] in "ugrizy" and any(ch.isdigit() for ch in f[1:]):
        return f[0]

    if f in {"u", "g", "r", "i", "z", "y", "w", "b", "v", "j", "h", "k"}:
        return f

    # Last-resort: leading band letter.
    if f and f[0] in "ugrizyw":
        return f[0]

    # Unrecognised names pass through unchanged.
    return raw_filter


def _ranked_keep_mask(df, values, valid, keep_n, keep_largest):
    """
    Boolean row mask keeping the keep_n best-ranked finite candidates plus
    every non-finite row.

    Used by the SFFT matching-source filters when a hard quality cut would
    starve the kernel fit: instead of keeping everything, rank candidates
    and retain only the best few.  keep_largest=True ranks descending
    (e.g. SNR, higher is better); False ranks ascending
    (e.g. elongation or flux_radius/FWHM, lower is more stellar).
    """
    finite = values[valid]
    if keep_n >= len(finite):
        keep_idx = finite.index
    elif keep_largest:
        keep_idx = finite.nlargest(keep_n).index
    else:
        keep_idx = finite.nsmallest(keep_n).index
    return df.index.isin(keep_idx) | np.asarray(~valid)


def _select_matching_priors(df, max_sources, min_sep_px):
    """Cap a matching-source list to bright, isolated rows.

    Greedy brightest-first selection: a candidate is kept only when no
    already-kept source sits within ``min_sep_px`` (one cKDTree ball
    query over precomputed neighbour lists), so the subset spreads
    across the field the way kernel fitting prefers.  When isolation
    alone cannot fill the budget, the rest goes to the next-brightest
    candidates regardless of separation.  With no usable flux column the
    ordering falls back to isolation alone (largest nearest-neighbour
    gap first).  Returns rows in their original order.
    """
    n = len(df)
    if max_sources <= 0 or n <= max_sources:
        return df
    xcol = "x_coord" if "x_coord" in df.columns else "x_pix"
    ycol = "y_coord" if "y_coord" in df.columns else "y_pix"
    xy = df[[xcol, ycol]].to_numpy(dtype=float)
    tree = cKDTree(xy)
    nbrs = tree.query_ball_point(xy, r=float(min_sep_px))

    bright = None
    for col in (
        "flux_AP",
        "FLUX_AUTO",
        "flux",
        "peak_flux",
        "snr",
        "SNR_WIN",
        "mu_max",
    ):
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            if np.isfinite(v).any():
                bright = np.where(np.isfinite(v), v, -np.inf)
                break
    if bright is not None:
        order = np.argsort(-bright, kind="stable")
    else:
        iso = tree.query(xy, k=min(2, n))[0][:, -1] if n > 1 else np.ones(n)
        order = np.argsort(-iso, kind="stable")

    kept = np.zeros(n, dtype=bool)
    keep = []
    for i in order:
        if len(keep) >= max_sources:
            break
        if not any(kept[j] for j in nbrs[i]):
            keep.append(i)
            kept[i] = True
    for i in order:
        if len(keep) >= max_sources:
            break
        if not kept[i]:
            keep.append(i)
            kept[i] = True
    keep.sort()
    return df.iloc[keep].reset_index(drop=True)


def _stamp_radial_fwhm(img, x, y, img_fwhm):
    """Radial-profile FWHM of the source nearest ``(x, y)``, or NaN.

    Recentres on the peak pixel within ~1 FWHM of the catalog position
    (catalog centroids carry ~1 px error), subtracts the outer-annulus
    sky, and finds the half-max crossing of the azimuthal-median
    profile.  Returns NaN when the stamp is edge-truncated, mostly
    masked, or has no measurable peak - callers treat NaN as "cannot
    verify".  A profile that stays above half-max out to ~2.5 FWHM is
    broader than the PSF, i.e. extended, so it reports ``5 * img_fwhm``
    instead of NaN.
    """
    # View, not float64 copy: only isfinite/nan-reductions on cutouts follow,
    # so any float dtype works and copying the full frame per call is wasted.
    arr = np.asarray(img)
    if arr.ndim != 2:
        return float("nan")
    ny, nx = arr.shape
    try:
        fwhm = float(img_fwhm)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(fwhm) or fwhm <= 0:
        return float("nan")
    try:
        xi, yi = int(round(float(x))), int(round(float(y)))
    except (TypeError, ValueError):
        return float("nan")
    cb = int(np.ceil(fwhm))
    cx0, cx1 = max(0, xi - cb), min(nx, xi + cb + 1)
    cy0, cy1 = max(0, yi - cb), min(ny, yi + cb + 1)
    core = arr[cy0:cy1, cx0:cx1]
    if core.size < 9 or not np.isfinite(core).any():
        return float("nan")
    pk = np.unravel_index(
        np.nanargmax(np.where(np.isfinite(core), core, -np.inf)),
        core.shape,
    )
    px, py = cx0 + pk[1], cy0 + pk[0]
    r = int(np.ceil(2.5 * fwhm))
    x0, x1 = max(0, px - r), min(nx, px + r + 1)
    y0, y1 = max(0, py - r), min(ny, py + r + 1)
    st = arr[y0:y1, x0:x1]
    if st.shape[0] < r or st.shape[1] < r:
        return float("nan")
    fin = np.isfinite(st)
    if fin.sum() < 0.7 * st.size:
        return float("nan")
    yy, xx = np.indices(st.shape)
    rr = np.hypot(xx - (px - x0), yy - (py - y0))
    # A source much larger than the FWHM fills the stamp: the sky
    # annulus then sits inside the source and the local background is
    # overestimated, hiding the extent.  Catch it on raw levels: no
    # central concentration (outer ~ peak) while the stamp sits well
    # above the global image sky.  A noise-only stamp has outer ~ peak
    # too, but nothing is elevated above the global sky, so it falls
    # through to the significance gate and reports unmeasurable.
    raw_peak = float(np.nanmedian(st[fin & (rr < 0.25)]))
    outer_m = fin & (rr > 2.0 * fwhm)
    if outer_m.sum() >= 10 and np.isfinite(raw_peak):
        outer_lev = float(np.nanmedian(st[outer_m]))
        sub = arr[::8, ::8]
        glev = float(np.nanmedian(sub))
        gmad = 1.4826 * float(np.nanmedian(np.abs(sub - glev)))
        if (
            np.isfinite(outer_lev)
            and np.isfinite(glev)
            and np.isfinite(gmad)
            and outer_lev > 0.5 * raw_peak
            and outer_lev > glev + max(5.0 * gmad, 1e-30)
        ):
            return 5.0 * fwhm
    sky_m = fin & (rr > 1.8 * fwhm)
    if sky_m.sum() < 10:
        return float("nan")
    sky = float(np.nanmedian(st[sky_m]))
    sky_mad = 1.4826 * float(np.nanmedian(np.abs(st[sky_m] - sky)))
    if not np.isfinite(sky_mad) or sky_mad <= 0:
        sky_mad = float(np.nanstd(st[sky_m]))
    prof_r = np.arange(0.0, 2.5 * fwhm + 0.25, 0.5)
    vals = np.full(prof_r.size, np.nan)
    for i, ri in enumerate(prof_r):
        m = fin & (rr >= ri - 0.25) & (rr < ri + 0.25)
        if m.any():
            vals[i] = float(np.nanmedian(st[m]) - sky)
    # Pixelated annuli leave some bins empty; work on finite bins only
    # so an empty neighbour never poisons the crossing interpolation.
    good = np.isfinite(vals)
    r_g, v_g = prof_r[good], vals[good]
    peak = v_g[0] if v_g.size else np.nan
    # Below ~5 sigma of the sky the "peak" is a noise fluctuation:
    # unmeasurable, not extended.
    if not np.isfinite(peak) or peak <= max(5.0 * sky_mad, 1e-30):
        return float("nan")
    n_inner = int(np.isfinite(vals[prof_r <= 1.5 * fwhm]).sum())
    below = np.nonzero(v_g <= 0.5 * peak)[0]
    if below.size == 0:
        # Profile never falls to half-max inside the window: either the
        # source is extended (finite inner bins but no crossing) or the
        # profile is unmeasurable (bins masked out).
        return 5.0 * fwhm if n_inner >= 4 else float("nan")
    i = int(below[0])
    if i == 0:
        return float("nan")
    f = (v_g[i - 1] - 0.5 * peak) / max(v_g[i - 1] - v_g[i], 1e-30)
    return float(2.0 * (r_g[i - 1] + f * (r_g[i] - r_g[i - 1])))


def _stamp_peak_value(arr, x, y, img_fwhm):
    """Peak pixel value within the source core, or NaN when unmeasurable."""
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2:
        return float("nan")
    ny, nx = a.shape
    try:
        fwhm = float(img_fwhm)
        xi, yi = int(round(float(x))), int(round(float(y)))
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(fwhm) or fwhm <= 0:
        return float("nan")
    r = max(2, int(np.ceil(0.75 * fwhm)))
    x0, x1 = max(0, xi - r), min(nx, xi + r + 1)
    y0, y1 = max(0, yi - r), min(ny, yi + r + 1)
    st = a[y0:y1, x0:x1]
    fin = np.isfinite(st)
    if fin.sum() < 5:
        return float("nan")
    return float(np.nanmax(st[fin]))


def _safe_header_saturate(hdr):
    """Finite saturation limit from a FITS header, else the internal no-limit sentinel."""
    raw = None
    for key in ("SATURATE", "saturate", "SATLEVEL", "SATUR"):
        if hdr is not None and hdr.get(key) is not None:
            raw = hdr.get(key)
            break
    if raw is None:
        return SATURATE_INTERNAL_FALLBACK
    try:
        sat = float(raw)
    except (TypeError, ValueError):
        return SATURATE_INTERNAL_FALLBACK
    if not np.isfinite(sat) or sat <= 0 or sat >= SATURATE_SENTINEL_MIN:
        return SATURATE_INTERNAL_FALLBACK
    return sat


def _stamp_peak_snr(arr, x, y, r=6):
    """Rough SNR of the peak pixel in a small stamp (for ranking).

    Median/MAD over the stamp stand in for sky and noise; the star
    pixels are a small fraction of a 2*r+1 box so the median is a fair
    sky estimate.  Returns 0 when the stamp is unmeasurable.
    """
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2:
        return 0.0
    ny, nx = a.shape
    try:
        xi, yi = int(round(float(x))), int(round(float(y)))
    except (TypeError, ValueError):
        return 0.0
    x0, x1 = max(0, xi - r), min(nx, xi + r + 1)
    y0, y1 = max(0, yi - r), min(ny, yi + r + 1)
    st = a[y0:y1, x0:x1]
    fin = np.isfinite(st)
    if fin.sum() < 10:
        return 0.0
    med = float(np.nanmedian(st[fin]))
    mad = 1.4826 * float(np.nanmedian(np.abs(st[fin] - med)))
    if not np.isfinite(mad) or mad <= 0:
        mad = float(np.nanstd(st[fin]))
    pk = float(np.nanmax(st[fin]))
    if not np.isfinite(mad) or not np.isfinite(pk):
        return 0.0
    return max(0.0, (pk - med) / max(mad, 1e-30))


def _psf_model_enclosed_fraction(model, radius_px, target_xy=None):
    """Enclosed-energy fraction of a PSF model stamp inside radius_px.

    radius_px is in native pixels; the stamp's oversampling is divided
    out so the radius stays on the image-pixel scale.  For a gridded
    model (3-D .data) the cell nearest target_xy (or the grid mean)
    is used.  The stamp is recentred on its peak pixel because model
    loads/realizations can leave a sub-pixel offset.  Returns NaN when
    the model exposes no usable stamp - callers treat NaN as "cannot
    verify".
    """
    data = getattr(model, "data", None)
    if data is None:
        return float("nan")
    d = np.asarray(data, dtype=float)
    if d.ndim == 3:
        try:
            gxy = np.asarray(model.grid_xypos, dtype=float)
        except Exception as _e:
            logging.debug("Could not read gridded ePSF positions: %s", _e)
            return float("nan")
        if gxy.ndim != 2 or gxy.shape[0] != d.shape[0]:
            return float("nan")
        if target_xy is not None and np.all(np.isfinite(target_xy)):
            q = np.asarray(target_xy, dtype=float)
        else:
            q = np.nanmean(gxy, axis=0)
        d = d[int(np.nanargmin(np.sum((gxy - q) ** 2, axis=1)))]
    if d.ndim != 2 or not np.isfinite(d).any():
        return float("nan")
    try:
        osamp = max(1, int(np.atleast_1d(getattr(model, "oversampling", 1))[0]))
    except (TypeError, ValueError, IndexError):
        osamp = 1
    try:
        radius = float(radius_px)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(radius) or radius <= 0:
        return float("nan")
    pk = np.unravel_index(np.nanargmax(np.where(np.isfinite(d), d, -np.inf)), d.shape)
    yy, xx = np.indices(d.shape)
    rr = np.hypot(xx - pk[1], yy - pk[0]) / osamp
    fin = np.isfinite(d)
    tot = float(np.sum(d[fin]))
    if not np.isfinite(tot) or tot <= 0:
        return float("nan")
    frac = float(np.sum(d[fin & (rr <= radius)]) / tot)
    if not np.isfinite(frac):
        return float("nan")
    return float(np.clip(frac, 0.0, 1.0))


def _ap_resid_terms(input_yaml):
    """(resid, resid_err) for the rescaled diff-aperture correction.

    Returns (0.0, 0.0) when no residual was stored - e.g. no subtraction
    ran, the radius was never rescaled, or no diff-PSF model was usable.
    """
    try:
        r = float(input_yaml.get("aperture_correction_diff_resid", 0.0) or 0.0)
        e = float(input_yaml.get("aperture_correction_diff_resid_err", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not np.isfinite(r):
        r = 0.0
    if not np.isfinite(e):
        e = 0.0
    return r, e


def _vet_sparse_prior_candidates(
    cand_xy,
    image,
    template_image,
    fwhm_sci,
    fwhm_tpl,
    max_ratio,
    sat_sci=np.nan,
    sat_ref=np.nan,
    mask_sci=None,
    mask_ref=None,
):
    """Filter candidate kernel-prior positions by stamp morphology.

    A prior only constrains the kernel if BOTH images show a
    measurable, non-extended source at the position: each stamp's
    radial profile must reach a ~5-sigma peak (implicit in
    ``_stamp_radial_fwhm``) and be no wider than ``max_ratio`` x the
    frame PSF.  Optional saturation limits and bad-pixel masks reject
    sources whose catalog position looks stellar but whose stamp is
    unusable in either image.  Returns a boolean keep mask aligned
    with ``cand_xy``.
    """
    keep = np.zeros(len(cand_xy), dtype=bool)
    try:
        fs, ft = float(fwhm_sci), float(fwhm_tpl)
    except (TypeError, ValueError):
        return keep
    if not (np.isfinite(fs) and fs > 0) or not (np.isfinite(ft) and ft > 0):
        return keep

    def _bad_stamp(mask, img, x, y, r):
        if mask is None:
            return False
        m = np.asarray(mask, dtype=bool)
        if m.shape != np.asarray(img).shape:
            return False
        ny, nx = m.shape
        xi, yi = int(round(float(x))), int(round(float(y)))
        x0, x1 = max(0, xi - r), min(nx, xi + r + 1)
        y0, y1 = max(0, yi - r), min(ny, yi + r + 1)
        st = m[y0:y1, x0:x1]
        return st.size == 0 or float(np.mean(st)) > 0.10

    stamp_r = int(np.ceil(max(fs, ft)))
    for i, (x, y) in enumerate(cand_xy):
        if _bad_stamp(mask_sci, image, x, y, stamp_r) or _bad_stamp(
            mask_ref, template_image, x, y, stamp_r
        ):
            continue
        p_s = _stamp_peak_value(image, x, y, fs)
        p_t = _stamp_peak_value(template_image, x, y, ft)
        if np.isfinite(sat_sci) and sat_sci > 0:
            if not np.isfinite(p_s) or p_s >= 0.9 * float(sat_sci):
                continue
        if np.isfinite(sat_ref) and sat_ref > 0:
            if not np.isfinite(p_t) or p_t >= 0.9 * float(sat_ref):
                continue
        w_s = _stamp_radial_fwhm(image, x, y, fs)
        if not np.isfinite(w_s) or w_s > max_ratio * fs:
            continue
        w_t = _stamp_radial_fwhm(template_image, x, y, ft)
        if not np.isfinite(w_t) or w_t > max_ratio * ft:
            continue
        keep[i] = True
    return keep


def _sparse_prior_supplement(
    catalog_df,
    existing_xy,
    covered_xy,
    ban_xy,
    image,
    template_image,
    fwhm_sci,
    fwhm_tpl,
    max_ratio,
    dedup_pix=1.5,
    ban_pix=None,
    max_add=15,
    sat_sci=np.nan,
    sat_ref=np.nan,
    mask_sci=None,
    mask_ref=None,
):
    """Select catalog positions usable as extra kernel priors.

    Candidates are catalog ``(x, y)`` positions in-bounds with a stamp
    margin that are not already priors (``existing_xy``), are not
    covered by ANY science detection (``covered_xy`` - a catalog row
    matching a rejected detection would re-admit a source the
    consistency/refinement stages vetoed, e.g. a variable), and are
    outside the banned positions (target, known variables).  Survivors
    must look like a measurable, non-extended star in BOTH image
    stamps.  Returns an ``(N, 2)`` float array ranked by science stamp
    SNR, brightest first, capped at ``max_add``.
    """
    empty = np.empty((0, 2), dtype=float)
    if catalog_df is None or len(catalog_df) == 0:
        return empty
    if not {"x_pix", "y_pix"}.issubset(catalog_df.columns):
        return empty
    cx = pd.to_numeric(catalog_df["x_pix"], errors="coerce").to_numpy(dtype=float)
    cy = pd.to_numeric(catalog_df["y_pix"], errors="coerce").to_numpy(dtype=float)
    cand = np.column_stack([cx, cy])
    cand = cand[np.isfinite(cand).all(axis=1)]
    if len(cand) == 0:
        return empty
    arr = np.asarray(image, dtype=float)
    tpl = np.asarray(template_image, dtype=float)
    if arr.ndim != 2 or tpl.ndim != 2:
        return empty
    try:
        fs, ft = float(fwhm_sci), float(fwhm_tpl)
    except (TypeError, ValueError):
        return empty
    if not np.isfinite(fs) or fs <= 0:
        return empty
    if not np.isfinite(ft) or ft <= 0:
        ft = fs
    margin = int(np.ceil(2.5 * max(fs, ft)))
    ny, nx = arr.shape
    cand = cand[
        (cand[:, 0] >= margin)
        & (cand[:, 0] < nx - margin)
        & (cand[:, 1] >= margin)
        & (cand[:, 1] < ny - margin)
    ]
    if len(cand) == 0:
        return empty

    def _far_from(refs, r):
        refs = np.asarray(refs, dtype=float).reshape(-1, 2)
        refs = refs[np.isfinite(refs).all(axis=1)]
        if len(refs) == 0:
            return np.ones(len(cand), dtype=bool)
        d, _ = cKDTree(refs).query(cand, k=1)
        return d > r

    keep = _far_from(existing_xy, dedup_pix) & _far_from(covered_xy, dedup_pix)
    if ban_pix is None:
        ban_pix = 2.0 * max(fs, ft)
    keep &= _far_from(ban_xy, ban_pix)
    cand = cand[keep]
    if len(cand) == 0:
        return empty
    cand = cand[
        _vet_sparse_prior_candidates(
            cand,
            arr,
            tpl,
            fs,
            ft,
            max_ratio,
            sat_sci=sat_sci,
            sat_ref=sat_ref,
            mask_sci=mask_sci,
            mask_ref=mask_ref,
        )
    ]
    if len(cand) == 0:
        return empty
    snr = np.array([_stamp_peak_snr(arr, x, y) for x, y in cand])
    order = np.argsort(-snr, kind="stable")
    return cand[order][: int(max_add)]


def _additional_target_sfft_ban_xy(
    input_yaml, image_wcs, image_shape, image_fwhm, wcs_origin
):
    """Return 1-based additional-target positions for SFFT's prior ban."""
    try:
        ny, nx = image_shape
        border = 1.5 * float(image_fwhm)
    except (TypeError, ValueError):
        return []
    ban_xy = []
    for target in input_yaml.get("_additional_targets_resolved") or []:
        try:
            ra = float(target["ra"])
            dec = float(target["dec"])
            x, y = image_wcs.all_world2pix(ra, dec, wcs_origin)
        except Exception as _e:
            logging.debug(
                "Skipping additional-target ban position (WCS transform failed): %s",
                _e,
            )
            continue
        if (
            np.isfinite(x)
            and np.isfinite(y)
            and border <= x < nx - border
            and border <= y < ny - border
        ):
            ban_xy.append([float(x) + 1.0, float(y) + 1.0])
    return ban_xy


def _filter_sources_to_positions(sources_df, kept_xy):
    """Filter a source table to coordinate rows present in ``kept_xy``.

    ``ConsistentSources`` is often reduced to an ``(x, y)`` list; use this
    instead of rebuilding a two-column frame so provenance and diagnostics
    columns survive downstream pruning.
    """
    if sources_df is None or len(sources_df) == 0:
        return sources_df
    if not {"x_pix", "y_pix"}.issubset(sources_df.columns):
        return sources_df
    kept = {
        (round(float(x), 6), round(float(y), 6))
        for x, y in np.asarray(kept_xy, dtype=float).reshape(-1, 2)
        if np.isfinite(x) and np.isfinite(y)
    }
    if not kept:
        return sources_df.iloc[0:0].copy()
    xs = pd.to_numeric(sources_df["x_pix"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(sources_df["y_pix"], errors="coerce").to_numpy(dtype=float)
    mask = [
        (round(float(x), 6), round(float(y), 6)) in kept
        for x, y in zip(xs, ys)
    ]
    return sources_df.loc[mask].copy()


def _sources_far_from_positions(xy, banned_xy, radius):
    """Keep-mask: False only for rows within radius of a banned (x, y).

    Used to ban the transient position (and known variables) from the
    subtraction prior pool.  Rows with non-finite coordinates are kept
    - the helper vetoes positions measurably close to a ban, it does
    not double as a finite-coordinate filter.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(xy)
    if n == 0:
        return np.ones(0, dtype=bool)
    banned = np.asarray(banned_xy, dtype=float).reshape(-1, 2)
    banned = banned[np.isfinite(banned).all(axis=1)]
    if len(banned) == 0:
        return np.ones(n, dtype=bool)
    keep = np.ones(n, dtype=bool)
    finite = np.isfinite(xy).all(axis=1)
    if finite.any():
        dist, _ = cKDTree(banned).query(xy[finite], k=1)
        keep[np.flatnonzero(finite)] = dist > float(radius)
    return keep


def _header_numeric_value(cfg_value, header):
    """
    Resolve a telescope.yml keyword entry to a numeric value, or None.

    The entry is either a FITS keyword name ('RDNOISE') or a numeric literal
    ('8.2' / 8.2) - autophot-inspect-telescope accepts both at the confirmation
    prompts. Returns
    None when there is nothing usable: unknown keyword, non-numeric literal,
    or a header value that is not a number (MaxIm writes junk strings into
    RDNOISE/SATURATE on some cameras).
    """
    if cfg_value in (None, "", "not_given_by_user"):
        return None
    if isinstance(cfg_value, (int, float)) and not isinstance(cfg_value, bool):
        return float(cfg_value)
    key = str(cfg_value).strip()
    raw = header.get(key) if key else None
    if raw is None:
        try:
            return float(key)  # numeric literal written as a string
        except ValueError:
            return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _analytic_fallback_fwhm(value) -> Optional[float]:
    """Finite, positive FWHM for the analytic fallback, else None.

    ``ImageFWHM`` can reach the fallback as NaN or non-numeric (a failed
    FWHM measurement on a sparse field); the caller must then skip the
    model rather than let ``max(1.0, nan)`` silently build a 1-px PSF.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def _analytic_star_cutouts(image, sources, cutout_n, mask=None):
    """Extract NaN-padded star cutouts for the joint analytic-PSF fit.

    ``sources`` needs ``x_pix``/``y_pix`` columns in *image* pixel
    coordinates.  NaN-padded extraction keeps pool stars near the edge
    (photutils extract_stars drops them outright) and the composite fit
    masks non-finite pixels anyway.  Returns SimpleNamespace records
    understood by ``psf._fit_moffat_composite_full``.
    """
    from types import SimpleNamespace

    stars = []
    if sources is None or len(sources) == 0:
        return stars
    img = np.asarray(image)
    cutout_n = int(cutout_n)
    half = cutout_n // 2
    shape = (cutout_n, cutout_n)
    mask_arr = (
        np.asarray(mask)
        if mask is not None and np.shape(mask) == np.shape(img)
        else None
    )
    for row in sources.itertuples():
        cx = float(getattr(row, "x_pix", np.nan))
        cy = float(getattr(row, "y_pix", np.nan))
        if not (np.isfinite(cx) and np.isfinite(cy)):
            continue
        # Integer-centred extraction: output index `half` maps exactly
        # to (iy, ix), so the source's cutout centre is its offset from
        # that anchor.
        ix, iy = int(np.rint(cx)), int(np.rint(cy))
        try:
            src, dst = overlap_slices(
                img.shape, shape, (iy, ix), mode="partial"
            )
        except NoOverlapError:
            logging.debug(
                "Skipping off-frame analytic PSF source at (%s, %s)", cx, cy
            )
            continue
        cut = np.full(shape, np.nan, dtype=float)
        cut[dst] = img[src]
        mcut = None
        if mask_arr is not None:
            # Masked-region cutouts carry interpolated values that are
            # not stellar signal; the composite fit must not see them.
            mcut = np.ones(shape, dtype=bool)
            mcut[dst] = mask_arr[src]
        ok = np.isfinite(cut)
        if mcut is not None:
            ok &= ~mcut
        if ok.sum() < 30:
            continue
        stars.append(
            SimpleNamespace(
                data=cut,
                cutout_center=np.array([cx - (ix - half), cy - (iy - half)]),
                weights=ok.astype(float),
                mask=mcut,
                flux=np.nan,
            )
        )
    return stars


def _zogy_fwhm_fallback(*values):
    """First finite, positive value in *values*, else 5.0 px."""
    for v in (*values, 5.0):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            return v
    return 5.0


def _write_analytic_psf_stamp(
    out_path, fwhm_px, input_yaml, n_stars=0, stars=None, stamp=None
):
    """Write a native-resolution analytic PSF stamp FITS for ZOGY.

    ZOGY only needs a plausible PSF for its Fourier matched filter, so
    a composite-Moffat at the measured FWHM is a better fallback than
    dropping to SFFT on a starved field - and a fitted composite is a
    reasonable model outright when ePSF builds do not converge.

    ``stars`` are cutouts from ``_analytic_star_cutouts``: when given,
    the composite Moffat is fitted to them rather than written at its
    canonical profile.  ``stamp`` short-circuits the fit entirely - an
    already-built ImagePSF (e.g. the photometry analytic model) is
    serialized as-is.  The stamp carries OVERSAMP=1 so
    ``_load_psf_stamp_native`` reads it back unchanged, and PSFBUILD
    marks it analytic (photometry's empirical-only policy does not
    apply to subtraction PSFs).
    """
    from ..photometry.psf import _analytic_psf_stamp

    phot_cfg = input_yaml.get("photometry") or {}
    beta = max(1.1, float(phot_cfg.get("psf_init_moffat_beta", 4.765)))
    fwhm_px = max(1.0, float(fwhm_px))
    cutout_n = int(2 * np.ceil(6.0 * fwhm_px) + 1)
    try:
        _stamp_gain = float(resolve_gain_e_per_adu(None, input_yaml))
    except Exception as _e:
        logging.debug(
            "Could not resolve gain for analytic PSF stamp; assuming "
            "1.0 e-/ADU: %s",
            _e,
        )
        _stamp_gain = 1.0
    if not np.isfinite(_stamp_gain) or _stamp_gain <= 0:
        _stamp_gain = 1.0
    if stamp is None:
        stamp, _comps = _analytic_psf_stamp(
            fwhm_px,
            1,
            cutout_n,
            beta,
            stars=stars,
            phot_cfg=phot_cfg,
            gain=_stamp_gain,
        )
    data = np.asarray(stamp.data, dtype=float)
    hdr = fits.Header()
    hdr["OVERSAMP"] = (1, "PSF oversampling factor (native grid)")
    hdr["PSFNPIX"] = (int(data.shape[0]), "native-pixel cutout size")
    hdr["FWHM_PIX"] = (float(fwhm_px), "Image FWHM in native pixels")
    hdr["NPSFSTAR"] = (int(n_stars), "Stars used in PSF model build")
    hdr["PSFBUILD"] = (
        str(getattr(stamp, "_autophot_kind", "analytic-composite")),
        "PSF model construction method",
    )
    safe_fits_write(out_path, data, hdr)
    return out_path


def _trim_nan_boundaries(
    image_data, header, target_x=None, target_y=None, buffer_pixels=10
):
    """
    Trim NaN boundary regions; expand bounds if needed so the target stays in frame.

    Parameters
    ----------
    image_data : np.ndarray
        2D image array (can contain NaNs)
    header : fits.Header
        FITS header to update with new WCS after trimming
    target_x, target_y : float, optional
        Target position in pixels (0-indexed, numpy convention)
    buffer_pixels : int
        Minimum buffer around valid data region

    Returns
    -------
    trimmed_data : np.ndarray
        Image with NaN boundaries removed
    trimmed_header : fits.Header
        Updated header with corrected WCS
    trim_info : dict
        Information about trimming performed
    """
    nan_count = np.sum(np.isnan(image_data))
    total_pixels = image_data.size
    nan_pct = 100 * nan_count / total_pixels
    logging.info(
        "NaN boundary trimming: %s/%s pixels are NaN (%.1f%)",
        nan_count,
        total_pixels,
        nan_pct,
    )

    valid_mask = ~np.isnan(image_data)

    # Nothing to trim when there are no NaNs or no valid pixels.
    if not np.any(valid_mask) or np.all(valid_mask):
        return image_data, header, {"trimmed": False}

    rows_with_valid = np.any(valid_mask, axis=1)
    cols_with_valid = np.any(valid_mask, axis=0)

    if not np.any(rows_with_valid) or not np.any(cols_with_valid):
        return image_data, header, {"trimmed": False}

    y_min, y_max = np.where(rows_with_valid)[0][[0, -1]]
    x_min, x_max = np.where(cols_with_valid)[0][[0, -1]]

    y_min = max(0, y_min - buffer_pixels)
    y_max = min(image_data.shape[0] - 1, y_max + buffer_pixels)
    x_min = max(0, x_min - buffer_pixels)
    x_max = min(image_data.shape[1] - 1, x_max + buffer_pixels)

    # The target may sit in the NaN margin; expand bounds to keep it.
    expanded = False
    if target_x is not None and target_y is not None:
        # Coordinates are already 0-based (from all_world2pix with origin=0)
        tx_0idx, ty_0idx = target_x, target_y

        if tx_0idx < x_min:
            x_min = max(0, int(tx_0idx) - buffer_pixels)
            expanded = True
        if tx_0idx > x_max:
            x_max = min(image_data.shape[1] - 1, int(tx_0idx) + buffer_pixels)
            expanded = True
        if ty_0idx < y_min:
            y_min = max(0, int(ty_0idx) - buffer_pixels)
            expanded = True
        if ty_0idx > y_max:
            y_max = min(image_data.shape[0] - 1, int(ty_0idx) + buffer_pixels)
            expanded = True

        # Sanity check: the expansion should have put the target inside.
        if not (x_min <= tx_0idx <= x_max and y_min <= ty_0idx <= y_max):
            logging.warning(
                f"NaN boundary trimming: target at ({tx_0idx:.1f}, {ty_0idx:.1f}) is outside final bounds x=[{x_min},{x_max}], y=[{y_min},{y_max}]"
            )
            # Force include target by expanding bounds, then clamp to image.
            x_min = min(x_min, int(tx_0idx) - buffer_pixels)
            x_max = max(x_max, int(tx_0idx) + buffer_pixels)
            y_min = min(y_min, int(ty_0idx) - buffer_pixels)
            y_max = max(y_max, int(ty_0idx) + buffer_pixels)
            x_min = max(0, x_min)
            x_max = min(image_data.shape[1] - 1, x_max)
            y_min = max(0, y_min)
            y_max = min(image_data.shape[0] - 1, y_max)
            expanded = True
            logging.warning(
                "NaN boundary trimming: forced bounds to include target: x=[%s,%s], y=[%s,%s]",
                x_min,
                x_max,
                y_min,
                y_max,
            )
        elif expanded:
            logging.info(
                "NaN boundary trimming: successfully expanded bounds to include target"
            )

    logging.info(
        "NaN boundary trimming: final bounds x=[%s,%s] px, y=[%s,%s] px",
        x_min,
        x_max,
        y_min,
        y_max,
    )
    logging.info(
        "NaN boundary trimming: original shape %s, will trim to (%s, %s) px",
        image_data.shape,
        y_max - y_min + 1,
        x_max - x_min + 1,
    )

    # Perform trim using nan_crop to preserve WCS distortion keywords
    # (CD matrix, SIP, PV) that WCS round-trip can drop.
    cutout_x = (x_min + x_max) / 2.0
    cutout_y = (y_min + y_max) / 2.0
    cutout_ny = y_max - y_min + 1
    cutout_nx = x_max - x_min + 1

    from ..core.functions import nan_crop

    trimmed_header = header.copy()
    trimmed_data, trimmed_header = nan_crop(
        image_data, trimmed_header, cutout_x, cutout_y, cutout_ny, cutout_nx
    )

    trimmed_header.add_history(
        f"Trimmed: removed NaN boundaries [{x_min}:{x_max + 1},{y_min}:{y_max + 1}]"
    )

    trim_info = {
        "trimmed": True,
        "x_slice": (x_min, x_max + 1),
        "y_slice": (y_min, y_max + 1),
        "original_shape": image_data.shape,
        "trimmed_shape": trimmed_data.shape,
        "target_preserved": target_x is not None and target_y is not None,
    }

    return trimmed_data, trimmed_header, trim_info


def _content_seed(path: str) -> int:
    """Deterministic 31-bit RNG seed derived from file content.

    Byte-identical inputs (e.g. duplicated FITS under different names) map to
    the same seed, while different images get independent streams.  The hash
    is bounded (size + first and last 4 MiB) so seeding costs a fixed small
    I/O regardless of file size.
    """
    try:
        h = hashlib.blake2s(digest_size=8)
        size = os.path.getsize(path)
        h.update(size.to_bytes(8, "little"))
        with open(path, "rb") as fh:
            h.update(fh.read(4 << 20))
            if size > (8 << 20):
                fh.seek(-(4 << 20), os.SEEK_END)
                h.update(fh.read())
        return int.from_bytes(h.digest(), "little") % (2**31 - 1)
    except OSError:
        # Unreadable file: fall back to the path so the seed is still stable.
        return int.from_bytes(
            hashlib.blake2s(os.path.abspath(path).encode(), digest_size=8).digest(),
            "little",
        ) % (2**31 - 1)


# The detection decision is the pipeline's selection function; it lives in
# autophot/core/detection.py so the limiting-magnitude injection trials
# evaluate the identical gates.  The underscore aliases preserve the
# historical private import paths (tests included).
from ..core.detection import (
    decide_detection as _decide_detection,
    matched_filter_rescue as _matched_filter_rescue,
)


def _print_default_yaml_help() -> None:
    """
    Print available YAML options and their inline explanations.

    This reads `autophot/data/default_input.yml` and uses indentation to infer
    nested key paths. Explanations are taken from trailing `# ...` comments.
    """
    from ..core.functions import data_path

    yml_path = Path(data_path("default_input.yml"))
    if not yml_path.exists():
        print(f"[ERROR] Default YAML not found at: {yml_path}", file=sys.stderr)
        return

    lines = yml_path.read_text(encoding="utf-8", errors="replace").splitlines()

    # Parse mapping keys using indentation; keep comments as help text.
    key_stack: list[tuple[int, str]] = []
    out: list[tuple[str, str]] = []
    key_re = re.compile(
        r"^(?P<indent>[ \t]*)(?P<key>[A-Za-z0-9_\-]+)\s*:\s*(?P<rest>.*)$"
    )

    for raw in lines:
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue

        m = key_re.match(raw)
        if not m:
            continue

        indent = len(m.group("indent").replace("\t", "    "))
        key = m.group("key")
        rest = m.group("rest") or ""

        while key_stack and indent <= key_stack[-1][0]:
            key_stack.pop()
        key_stack.append((indent, key))

        expl = ""
        if "#" in rest:
            expl = rest.split("#", 1)[1].strip()
        else:
            if "#" in raw:
                expl = raw.split("#", 1)[1].strip()

        path = ".".join(k for _, k in key_stack)
        out.append((path, expl))

    if not out:
        print(f"[WARNING] No keys parsed from: {yml_path}", file=sys.stderr)
        return

    key_w = max(len(k) for k, _ in out)
    try:
        print(border_msg(f"AutoPhOT YAML options from: {yml_path}").lstrip("\n"))
        for k, expl in out:
            if expl:
                print(f"{k:<{key_w}}  {expl}")
            else:
                print(f"{k:<{key_w}}")
    except BrokenPipeError:
        # Allows piping to `head`/`less` without noisy tracebacks.
        return


# Nested helper so every WCS update re-syncs target pixel coords;
# origin=0 (0-based) matches numpy array convention.
def update_target_pixel_coords(input_yaml, imageWCS, wcs_origin=0):
    """Update target pixel coordinates after WCS changes. wcs_origin is WCS origin (0=0-based)."""
    target_x_pix, target_y_pix = imageWCS.all_world2pix(
        input_yaml["target_ra"],
        input_yaml["target_dec"],
        wcs_origin,
    )
    input_yaml["target_x_pix"] = target_x_pix
    input_yaml["target_y_pix"] = target_y_pix
    return target_x_pix, target_y_pix


def _remove_catalog_duplicates(catalog_df, method="pandas", sep_threshold=0.1):
    """
    Remove duplicate catalog entries using specified method.

    Parameters
    ----------
    catalog_df : pd.DataFrame
        Catalog with potential duplicates
    method : str
        'pandas' for RA/DEC based removal, 'astropy' for angular separation
    sep_threshold : float
        Separation threshold in arcsec for 'astropy' method

    Returns
    -------
    pd.DataFrame
        Deduplicated catalog
    """
    if catalog_df is None or len(catalog_df) == 0:
        return catalog_df

    n_pre = len(catalog_df)

    if method == "pandas" and {"RA", "DEC"}.issubset(catalog_df.columns):
        # Fast pandas method for exact duplicates
        catalog_df = (
            catalog_df.sort_values(["RA", "DEC"])
            .drop_duplicates(subset=["RA", "DEC"], keep="first")
            .reset_index(drop=True)
        )
    elif method == "pandas":
        # Pixel-space fallback
        if {"x_pix", "y_pix"}.issubset(catalog_df.columns):
            _rx = np.round(catalog_df["x_pix"].to_numpy(dtype=float), 2)
            _ry = np.round(catalog_df["y_pix"].to_numpy(dtype=float), 2)
            catalog_df = (
                catalog_df.assign(_rx=_rx, _ry=_ry)
                .sort_values(["_rx", "_ry"])
                .drop_duplicates(subset=["_rx", "_ry"], keep="first")
                .drop(columns=["_rx", "_ry"])
                .reset_index(drop=True)
            )
    elif method == "astropy" and {"RA", "DEC"}.issubset(catalog_df.columns):
        # Astropy method with angular separation.
        # nthneighbor=2 finds the nearest *other* source for each entry.
        # For each close pair (sep < threshold) we keep the lower-index member
        # and drop the higher-index one - this guarantees exactly one copy
        # survives rather than both being dropped.
        coords = SkyCoord(
            ra=catalog_df["RA"].values * u.degree,
            dec=catalog_df["DEC"].values * u.degree,
        )

        if len(coords) >= 2:
            idx_match, sep2, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
            thr = sep_threshold * u.arcsec
            # Vectorized: drop source i if its nearest neighbour j is closer
            # than the threshold AND has a lower index (j is the kept copy).
            drop = (sep2 <= thr) & (idx_match < np.arange(len(catalog_df)))
            catalog_df = catalog_df[~drop].reset_index(drop=True)
    else:
        # Astropy path not applicable; exact pandas dedupe.
        if {"RA", "DEC"}.issubset(catalog_df.columns):
            catalog_df = (
                catalog_df.sort_values(["RA", "DEC"])
                .drop_duplicates(subset=["RA", "DEC"], keep="first")
                .reset_index(drop=True)
            )
        elif {"x_pix", "y_pix"}.issubset(catalog_df.columns):
            _rx = np.round(catalog_df["x_pix"].to_numpy(dtype=float), 2)
            _ry = np.round(catalog_df["y_pix"].to_numpy(dtype=float), 2)
            catalog_df = (
                catalog_df.assign(_rx=_rx, _ry=_ry)
                .sort_values(["_rx", "_ry"])
                .drop_duplicates(subset=["_rx", "_ry"], keep="first")
                .drop(columns=["_rx", "_ry"])
                .reset_index(drop=True)
            )

    n_post = len(catalog_df)
    if n_post < n_pre:
        logging.info(
            f"Removed {n_pre - n_post} duplicate sources using {method} method"
        )

    return catalog_df


# =============================================================================
# Helper Function: Shorten Filename if Needed
# =============================================================================


def shorten_filename_if_needed(original_path, max_length=255):
    """
    Copy the file to a short random name when the full path exceeds
    max_length; return the (possibly unchanged) path and a flag.

    Returns:
        short_path (Path): Path to the shortened file (or original if no change)
        was_shortened (bool): Whether the file was shortened
    """
    original_path = Path(original_path).resolve()
    if len(str(original_path)) <= max_length:
        return original_path, False

    parent_dir = original_path.parent
    short_name = f"image_{uuid.uuid4().hex[:8]}{original_path.suffix}"
    short_path = parent_dir / short_name

    shutil.copy2(original_path, short_path)
    return short_path, True


def _run_sextractor_two_pass(config, fpath, mismatch_frac=0.25, **kwargs):
    """Run SExtractor with an optional FWHM refinement pass.

    Pass 1 sizes the detection kernel and DETECT_MINAREA from whatever
    FWHM is available up front (config default or header keyword); pass 2
    re-detects with the measured FWHM.  The second pass only runs when the
    measured FWHM disagrees with the kernel FWHM by more than
    ``mismatch_frac`` (relative) - e.g. a 3.0 px kernel assumed on a
    1.5 px image suppresses faint undersampled sources, while a
    well-matched kernel buys nothing from a re-run.

    Returns
    -------
    (fwhm, sources, scale, wrapper)
        ``wrapper`` is the last SExtractorWrapper used, so callers can
        read ``fwhm_err``/``fwhm_for_kernel``.
    """
    wrapper = SExtractorWrapper(config=config)
    fwhm, sources, scale = wrapper.run(fpath, **kwargs)
    kernel_fwhm = getattr(wrapper, "fwhm_for_kernel", np.nan)
    if (
        np.isfinite(fwhm)
        and fwhm > 0
        and not (
            np.isfinite(kernel_fwhm)
            and kernel_fwhm > 0
            and abs(fwhm - kernel_fwhm) / kernel_fwhm <= mismatch_frac
        )
    ):
        wrapper = SExtractorWrapper(config=config)
        fwhm, sources, scale = wrapper.run(fpath, use_FWHM=fwhm, **kwargs)
    return fwhm, sources, scale, wrapper


def _fwhm_mag_xy(_frame):
    """(inst_mag, fwhm) arrays for rows with usable measurements."""
    if (
        _frame is None
        or len(_frame) == 0
        or "fwhm" not in _frame.columns
        or "flux_AP" not in _frame.columns
    ):
        return None
    _fw = np.asarray(_frame["fwhm"], dtype=float)
    _fl = np.asarray(_frame["flux_AP"], dtype=float)
    # flux_AP is measured through different apertures per frame
    # (optimum radius for the catalog, 1.7xFWHM for the pool), so
    # the same star sits at different magnitudes in each.  flux_SEx
    # carries SExtractor FLUX_AUTO for both populations; prefer it
    # per row so they share one flux scale.
    if "flux_SEx" in _frame.columns:
        _fs = np.asarray(_frame["flux_SEx"], dtype=float)
        _fl = np.where(np.isfinite(_fs) & (_fs > 0), _fs, _fl)
    _ok = np.isfinite(_fw) & np.isfinite(_fl) & (_fl > 0) & (_fw > 0)
    if np.count_nonzero(_ok) < 3:
        return None
    return -2.5 * np.log10(_fl[_ok]), _fw[_ok]


def _coalesce_snr(f):
    s = None
    for _sc in ("SNR", "snr", "signal_to_noise", "flux_snr"):
        if _sc in f.columns:
            _v = pd.to_numeric(f[_sc], errors="coerce")
            s = _v if s is None else s.fillna(_v)
    return s


# Treat non-finite coefficients as "no color correction".
# Handle piecewise linear format: ((breakpoint,), (slope1, slope2), intercept)
def has_non_finite(coeffs):
    """Check if any coefficient value is non-finite, handling nested tuples."""
    if coeffs is None:
        return True

    # Flatten nested tuples and check each value
    def flatten(t):
        if isinstance(t, tuple):
            for item in t:
                yield from flatten(item)
        else:
            yield t

    return any(not np.isfinite(v) for v in flatten(coeffs))


def _fmt3(v):
    try:
        return f"{float(v):.3f}" if np.isfinite(float(v)) else "-"
    except (TypeError, ValueError):
        return "-"


# Helper: extract and validate a single cutout
def _extract_fft_cutout(img_arr, cx, cy, radius):
    """Extract cutout, validate, return (valid, cutout_clean)."""
    ny, nx = img_arr.shape
    y0 = max(0, int(cy) - radius)
    y1 = min(ny, int(cy) + radius + 1)
    x0 = max(0, int(cx) - radius)
    x1 = min(nx, int(cx) + radius + 1)
    cutout = img_arr[y0:y1, x0:x1]
    full = 2 * radius + 1
    if cutout.shape != (full, full):
        # Edge-truncated cutout: pad with NaN to
        # a fixed shape so the per-source stack
        # in _compute_fft_metrics stays uniform.
        padded = np.full((full, full), np.nan)
        py0 = y0 - (int(cy) - radius)
        px0 = x0 - (int(cx) - radius)
        padded[
            py0 : py0 + cutout.shape[0],
            px0 : px0 + cutout.shape[1],
        ] = cutout
        cutout = padded
    if (
        cutout.shape[0] < 5
        or cutout.shape[1] < 5
        or np.isfinite(cutout).sum() < cutout.size * 0.8
    ):
        return False, None
    med = np.nanmedian(cutout[np.isfinite(cutout)])
    clean = np.where(np.isfinite(cutout), cutout, med)
    # Check source is roughly centred
    cy_c = (cutout.shape[0] - 1) / 2.0
    cx_c = (cutout.shape[1] - 1) / 2.0
    peak_idx = np.unravel_index(np.nanargmax(clean), cutout.shape)
    peak_offset = np.hypot(peak_idx[1] - cx_c, peak_idx[0] - cy_c)
    if peak_offset > 0.3 * radius:
        return False, None
    # Normalize: subtract min, clip negatives
    c_min = np.nanmin(clean)
    c_norm = clean - c_min
    c_norm = np.where(c_norm < 0, 0, c_norm)
    return True, c_norm.astype(np.float64)


# Helper: compute per-source FFT deviation metrics
def _compute_fft_metrics(cutouts_list):
    """Given list of 2D arrays, return per-source
    median FFT deviation from the median spectrum."""
    valid_idxs = [i for i, c in enumerate(cutouts_list) if c is not None]
    if len(valid_idxs) < 4:
        return None, valid_idxs
    stacked = np.stack([cutouts_list[i] for i in valid_idxs])
    spectra = np.array([np.abs(np.fft.fft2(c)) ** 2 for c in stacked])
    spectra = np.fft.fftshift(spectra, axes=(1, 2))
    med_spec = np.nanmedian(spectra, axis=0)
    mad_spec = 1.4826 * np.nanmedian(np.abs(spectra - med_spec), axis=0)
    mad_spec = np.where(mad_spec > 1e-12, mad_spec, 1e-12)
    deviations = np.abs(spectra - med_spec) / mad_spec
    metrics = np.nanmedian(deviations, axis=(1, 2))
    return metrics, valid_idxs


def _finite_or(v, default):
    # fit_params may carry None for unfitted terms; keep the
    # arithmetic below free of None comparisons.
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if np.isfinite(f) else default


def _fmt6(v):
    # fit_params values may be None rather than NaN; a bare
    # f"{None:.6f}" raises TypeError and aborts the CALIB write
    # after the output CSV was already produced.
    try:
        f = float(v)
        return f"{f:.6f}"
    except (TypeError, ValueError):
        return "nan"


def _fnum(v, p=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"{f:.{p}f}" if np.isfinite(f) else "-"


def _pm(v, e, p=3):
    # value +/- err, or the bare value when err is missing
    if _fnum(e, p) == "-":
        return _fnum(v, p)
    return f"{_fnum(v, p)} +/- {_fnum(e, p)}"


def _fixed_radius_fwhm(
    image_fwhm,
    ap_size_fwhm,
    explicit_ap_px,
    crowded_field,
    optimum_radius_crowded,
):
    if explicit_ap_px is not None:
        return float(explicit_ap_px) / float(image_fwhm)
    if crowded_field:
        return float(optimum_radius_crowded)
    return ap_size_fwhm


def _psf_quality_cut(mask, min_keep, bad, metric, label):
    """Apply one PSF-quality cut bounded by the floor."""
    mask, n_removed, n_flagged = _keep_floor_cut(mask, bad, metric, min_keep)
    if n_flagged == 0:
        return mask
    if n_removed == n_flagged:
        logging.info(f"PSF {label} cut: removed {n_removed} sources")
    elif n_removed > 0:
        logging.info(
            f"PSF {label} cut: removed {n_removed} of "
            f"{n_flagged} flagged (min_keep={min_keep} "
            f"kept the best-ranked {n_flagged - n_removed})."
        )
    else:
        logging.info(
            f"PSF {label} cut skipped: {n_flagged} flagged "
            f"but pool is at min_keep={min_keep}."
        )
    return mask


def _science_psf_models_on_disk(write_dir, psf_base):
    roots = (Path(write_dir), Path(write_dir) / "PSF_MODELS")
    return [
        path
        for root in roots
        for path in root.glob("PSF_model_image*.fits")
        if path.stem.endswith("_" + psf_base) and "_cellx" not in path.name
    ]


def _write_sci_analytic_stamp(
    out_path,
    image_fwhm,
    phot_analytic,
    epsf_model,
    input_yaml,
    image,
    psf_source_pool,
    df_zogy_science,
    hardware_defects_mask,
):
    # Serialize the photometry analytic model verbatim
    # when it is already a native-resolution stamp;
    # otherwise fit the composite Moffat to the vetted
    # science pool (or the matched ZOGY stars).
    fwhm = _zogy_fwhm_fallback(image_fwhm)
    reuse = (
        phot_analytic
        and np.ndim(getattr(epsf_model, "data", None)) == 2
        and int(np.atleast_1d(getattr(epsf_model, "oversampling", 1))[0]) == 1
    )
    if reuse:
        _write_analytic_psf_stamp(
            out_path,
            fwhm,
            input_yaml,
            n_stars=len(getattr(epsf_model, "_autophot_star_fits", None) or []),
            stamp=epsf_model,
        )
        return fwhm, "photometry model reuse"
    pool = (
        psf_source_pool
        if psf_source_pool is not None and len(psf_source_pool) > 0
        else df_zogy_science
    )
    stars = _analytic_star_cutouts(
        image,
        pool,
        int(2 * np.ceil(6.0 * fwhm) + 1),
        mask=hardware_defects_mask,
    )
    _write_analytic_psf_stamp(
        out_path,
        fwhm,
        input_yaml,
        n_stars=len(stars),
        stars=stars or None,
    )
    return fwhm, "%d star cutouts" % len(stars)


def _merge_target_source_mask(
    hw_mask,
    src_mask,
    positions_xy,
    *,
    r_keep,
    r_self,
    r_fit,
    ann_in,
    ann_out,
    r_meas,
    image=None,
):
    """Merge the detected-source mask into the target mask.

    The union ``hw_mask | src_mask`` keeps residual light from detected
    host/neighbour footprints out of the aperture annulus and the PSF
    local background.  A detected component that touches a measured
    position, however, is part of what the fit is meant to measure - the
    transient itself on a difference image, or the host galaxy it is
    embedded in.  Masked inside the fit window it carves out the target's
    own wings; masked across the annulus it leaves no usable background
    pixels, and a host-embedded target then collapses to ~zero flux.
    This reopens only the target-associated component, inside the fit
    region first and - when the annulus or fit region would still be
    unusable - out to the measurement edge.  Components not touching a
    measured position stay masked throughout.

    ``positions_xy`` are (x, y) pixel positions in mask coordinates.
    ``r_keep`` is the always-unmasked disk radius, ``r_self`` the small
    disk used to identify the target's own component, ``r_fit`` the PSF
    fit-window radius, ``ann_in``/``ann_out`` the local-background annulus
    radii and ``r_meas`` the measurement-region edge.  ``image`` supplies
    non-finite/zero-pixel information for the unusable-fraction triggers;
    when absent or shape-mismatched the fractions come from the mask
    alone.

    Returns ``(mask, flags)`` where ``flags`` lists relaxation tokens
    (e.g. "target_srcmask_relaxed") for the output CSV.
    """
    flags = []
    hw = np.asarray(hw_mask, dtype=bool)
    src = np.asarray(src_mask, dtype=bool)
    merged = hw | src
    # Fully unmask a disk around each measured position: no mask may
    # overlap the target location.  Non-finite image values are still
    # vetoed by the aperture worker's own isfinite check, so this only
    # admits finite data.
    yy_m, xx_m = np.ogrid[: merged.shape[0], : merged.shape[1]]
    self_or = np.zeros(merged.shape, dtype=bool)
    fitreg_or = np.zeros(merged.shape, dtype=bool)
    annring_or = np.zeros(merged.shape, dtype=bool)
    meas_or = np.zeros(merged.shape, dtype=bool)
    for mx, my in positions_xy:
        d2_m = (xx_m - mx) ** 2 + (yy_m - my) ** 2
        merged[d2_m <= r_keep**2] = False
        self_or |= d2_m <= r_self**2
        fitreg_or |= d2_m <= r_fit**2
        annring_or |= (d2_m >= ann_in**2) & (d2_m < ann_out**2)
        meas_or |= d2_m <= r_meas**2
    n_added = int(np.count_nonzero(merged & ~hw))
    if n_added:
        logging.info(
            "Target mask: excluded %d detected-source pixel(s) "
            "(host/neighbour footprints) from the target "
            "aperture annulus and PSF fit.",
            n_added,
        )
    src_only = src & ~hw
    if not np.any(src_only):
        return merged, flags
    tgt_comp = np.zeros(merged.shape, dtype=bool)
    try:
        from scipy.ndimage import label as _ndi_label

        lab_t, _ = _ndi_label(src_only, structure=np.ones((3, 3), int))
        tl = np.unique(lab_t[self_or])
        tl = tl[tl > 0]
        if tl.size:
            tgt_comp = np.isin(lab_t, tl)
    except Exception as _lab_exc:
        logging.debug("Target-component labelling failed: %s", _lab_exc)
    if np.any(tgt_comp):
        reopen = tgt_comp & fitreg_or & merged
        if np.any(reopen):
            merged[reopen] = False
            flags.append("target_srcmask_relaxed")
            logging.info(
                "Target mask: reopened %d pixel(s) of the "
                "target's own detected footprint inside the "
                "fit region (r<%.1f px); unrelated detected "
                "sources stay masked.",
                int(np.count_nonzero(reopen)),
                r_fit,
            )
    # Fallback for a cannibalised measurement region: if the annulus
    # would fail (>50% unusable) or the fit region is gutted (>90%
    # unusable), first extend the target's own component out to the
    # annulus edge, then - as a last resort - drop every detected
    # footprint inside the measurement disk.  A flagged local estimate
    # is better than no measurement; masking outside the region is
    # untouched either way.
    if image is not None and np.shape(image) == merged.shape:
        image = np.asarray(image)
        unusable = merged | ~np.isfinite(image)
        # The aperture worker's annulus also rejects exact zeros
        # (SWarp padding), so count them too.
        ann_bad = unusable | (image == 0.0)
        frac_ann = float(
            np.count_nonzero(ann_bad & annring_or)
            / max(1, np.count_nonzero(annring_or))
        )
        frac_fit = float(
            np.count_nonzero(unusable & fitreg_or) / max(1, np.count_nonzero(fitreg_or))
        )
        if frac_ann > 0.5 or frac_fit > 0.9:
            reopen = tgt_comp & meas_or & merged
            n_reopen = int(np.count_nonzero(reopen))
            merged[reopen] = False
            unusable = merged | ~np.isfinite(image)
            ann_bad = unusable | (image == 0.0)
            frac_ann2 = float(
                np.count_nonzero(ann_bad & annring_or)
                / max(1, np.count_nonzero(annring_or))
            )
            frac_fit2 = float(
                np.count_nonzero(unusable & fitreg_or)
                / max(1, np.count_nonzero(fitreg_or))
            )
            dropped = 0
            if frac_ann2 > 0.5 or frac_fit2 > 0.9:
                src_still = merged & src_only & meas_or
                dropped = int(np.count_nonzero(src_still))
                merged[src_still] = False
            if n_reopen:
                flags.append("target_annulus_relaxed")
            if dropped:
                flags.append("target_neighbour_relaxed")
            logging.warning(
                "Target mask: %.0f%% of the annulus and %.0f%% "
                "of the fit region were still masked around "
                "the keep-disk; reopened %d pixel(s) of the "
                "target's own detected footprint to the "
                "annulus edge (r<%.0f px)%s. Flagged in "
                "output.",
                100.0 * frac_ann,
                100.0 * frac_fit,
                n_reopen,
                ann_out,
                (
                    f" and dropped {dropped} remaining "
                    "detected-source pixel(s) inside the "
                    "measurement region"
                    if dropped
                    else ""
                ),
            )
    return merged, flags


# =============================================================================
# Main Function: run_photometry
# =============================================================================
def run_photometry():
    """Main entry point for the AutoPhOT photometry pipeline.

    Checks for required Astromatic tools (SExtractor, SCAMP, SWarp), loads
    configuration, and orchestrates the full reduction workflow: header
    inspection, WCS solving, background subtraction, template handling,
    source detection, photometry, and light-curve generation.
    """
    # Use non-interactive backend during batch pipeline processing.
    # This is set here (not at module import) so that downstream code
    # (e.g. lightcurve.plot_lightcurve with show=True) can still switch
    # to an interactive backend for user-facing plots.
    import matplotlib

    matplotlib.use("Agg")
    # Hard guarantee for the per-image work: no plot call may pop a GUI
    # window during image iteration, even if a show flag ever leaks in.
    from ..core.plotting_utils import force_headless_plots

    force_headless_plots()

    # ---------------------------------------------------------------------
    # Check for optional Astromatic tools
    # ---------------------------------------------------------------------
    logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

    try:
        from ..subtraction.run_sex import get_sextractor_executable
    except (ModuleNotFoundError, ImportError):
        get_sextractor_executable = lambda: which_exe("sex") or which_exe("sextractor")
    sextractor_exe = get_sextractor_executable()
    scamp_exe = which_exe("scamp")
    swarp_exe = which_exe("swarp")

    missing_tools = []
    if not sextractor_exe:
        missing_tools.append("SExtractor (sex)")
    if not scamp_exe:
        missing_tools.append("SCAMP")
    if not swarp_exe:
        missing_tools.append("SWarp")

    if missing_tools:
        logger.warning(
            "Optional Astromatic tools not found on PATH: %s.\n"
            "    These are only required for advanced features (SCAMP for\n"
            "    TPV distortion, SWarp for image resampling). The pipeline\n"
            "    will fall back to alternative methods (astrometry.net for\n"
            "    WCS, AstroAlign/Reproject for template alignment).\n"
            "    To install: conda install -c conda-forge\n"
            "    astromatic-source-extractor astromatic-scamp astromatic-swarp",
            ", ".join(missing_tools),
        )

    # ---------------------------------------------------------------------
    # CLI parsing (must happen before heavy imports)
    # ---------------------------------------------------------------------

    parser = argparse.ArgumentParser(description="Perform photometry operations.")
    parser.add_argument(
        "--config-help",
        dest="config_help",
        action="store_true",
        help="Print all keys in autophot/data/default_input.yml with inline explanations, then exit.",
        default=False,
    )
    parser.add_argument("-f", dest="filepath", type=str, help="Filepath of FITS file")
    parser.add_argument(
        "-c", dest="input_yaml", type=str, help="Path to the input YAML file."
    )
    parser.add_argument(
        "-temp",
        dest="prepare_template",
        action="store_true",
        help="Flag to prepare a template.",
        default=False,
    )
    parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Verbose mode: show intermediate diagnostics (overrides global_verbose_level).",
        default=False,
    )
    parser.add_argument(
        "-q",
        "--quiet",
        dest="quiet",
        action="store_true",
        help="Quiet mode: warnings, errors, and the final result only (overrides global_verbose_level).",
        default=False,
    )
    parser.add_argument(
        "--verbose-level",
        dest="verbose_level",
        type=str,
        default=None,
        metavar="LEVEL",
        help="Set verbosity explicitly: 0/1/2/3 or quiet, normal, verbose, debug (overrides global_verbose_level).",
    )
    args = parser.parse_args()

    if bool(getattr(args, "config_help", False)):
        _print_default_yaml_help()
        return None

    science_file = args.filepath
    input_yaml_loc = args.input_yaml
    prepare_template = args.prepare_template

    # Use 0-based indexing to match numpy array convention
    wcs_origin = 0
    start = time.time()
    start_mem = _process_memory_gb()

    # Astropy warnings stay off the console but are preserved in the
    # per-image log: a bare "ignore" filter would drop them everywhere,
    # hiding which FITS cards were silently fixed.
    _prev_showwarning = warnings.showwarning

    def _showwarning(message, category, filename, lineno, file=None, line=None):
        if issubclass(category, AstropyWarning):
            logging.getLogger("py.warnings").debug(
                "%s:%d: %s: %s", filename, lineno, category.__name__, message
            )
            return
        _prev_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = _showwarning
    warnings.filterwarnings("default", category=AstropyWarning, append=True)

    try:
        with open(input_yaml_loc, "r") as file:
            input_yaml = yaml.safe_load(file)
    except FileNotFoundError:
        logging.getLogger(__name__.rsplit(".", 1)[-1]).error(
            "Input YAML file is missing: %s\n"
            "It looks like this file was deleted mid-run. The pipeline must be re-run.",
            str(input_yaml_loc),
        )
        raise SystemExit(2)

    # Fail fast on unaccepted options.  An unrecognised key used to be
    # ignored silently (a typo ran with the default), and several dispatch
    # options map a bad value to a fallback without any message
    # (forceconv -> REF, wcs.solver -> astrometry).  Runtime-injected slots
    # (``_``-prefixed keys, ``variable_sources``) and renamed-but-honoured
    # keys are exempt; everything else aborts before any work starts.
    try:
        _cfg_report = check_input_config(input_yaml)
    except Exception as _cfg_exc:
        # An unloadable schema must not block the run.
        logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
            "Config validation skipped: %s", _cfg_exc
        )
        _cfg_report = None
    if _cfg_report is not None:
        for _dep_key, _dep_new in _cfg_report["deprecated"]:
            logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
                "Deprecated config key %s in %s: rename to %s (still honoured).",
                _dep_key,
                input_yaml_loc,
                _dep_new,
            )
        for _rm_key in _cfg_report.get("removed", []):
            logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
                "Removed config key %s in %s: no longer used; safe to delete.",
                _rm_key,
                input_yaml_loc,
            )
        _cfg_errs = format_config_errors(_cfg_report, source=str(input_yaml_loc))
        if _cfg_errs:
            if strict_config_enabled():
                logging.getLogger(__name__.rsplit(".", 1)[-1]).error("%s", _cfg_errs)
                raise SystemExit(2)
            logging.getLogger(__name__.rsplit(".", 1)[-1]).warning("%s", _cfg_errs)

    # CLI verbosity flags override the YAML setting.  The resolved 0-3
    # value is written back so every sub-component sees a consistent level.
    _cli_verbose = None
    if getattr(args, "verbose", False):
        _cli_verbose = 2
    elif getattr(args, "quiet", False):
        _cli_verbose = 0
    elif getattr(args, "verbose_level", None) is not None:
        _cli_verbose = args.verbose_level
    if _cli_verbose is not None:
        input_yaml["global_verbose_level"] = _cli_verbose
        if isinstance(_cli_verbose, str) and not _cli_verbose.strip().isdigit():
            if _cli_verbose.strip().lower() not in VERBOSE_LEVELS:
                logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
                    "Unknown --verbose-level %r; falling back to normal (1).",
                    _cli_verbose,
                )
    input_yaml["global_verbose_level"] = resolve_verbose_level(
        input_yaml.get("global_verbose_level", 1)
    )

    # ap_n_jobs / lim_n_jobs are within-image parallelism (source loops,
    # injection trials); nCPU is separate and controls image-level
    # multiprocessing in driver/batch modes.
    ap_n_jobs = int((input_yaml.get("photometry") or {}).get("aperture_n_jobs", 1))
    ap_n_jobs = max(1, ap_n_jobs)
    lim_n_jobs = int((input_yaml.get("limiting_magnitude") or {}).get("n_jobs", 1))
    lim_n_jobs = max(1, lim_n_jobs)

    # Clear module-level caches so batch runs don't leak state between images.
    try:
        from ..analysis.limits import _flux_for_mag_cached

        _flux_for_mag_cached.cache_clear()
    except Exception as _e:
        logging.debug("Could not clear limiting-magnitude flux cache: %s", _e)
    try:
        from .background import _disk_structuring_element

        _disk_structuring_element.cache_clear()
    except Exception as _e:
        logging.debug("Could not clear background-element cache: %s", _e)

    # Require at least one target identifier.
    target_name = input_yaml.get("target_name")
    target_ra = input_yaml.get("target_ra")
    target_dec = input_yaml.get("target_dec")

    if target_name is None and target_ra is None and target_dec is None:
        logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
            "No target information provided: target_name, target_ra, and target_dec are all missing. "
            "Please provide at least one of these parameters to proceed."
        )
        raise SystemExit(
            "ERROR: Missing target information. "
            "Please set at least one of: target_name, target_ra, or target_dec in your configuration."
        )

    try:
        # None = the template-subtraction section was never reached (early
        # exit or an exception path that skipped it); the section itself
        # sets True/False.  Bound here so later code can read the flag
        # unconditionally instead of probing locals()/globals().
        PreformSubtraction = None

        #  Set Up Working Directory and Output
        # Resolve all working roots to absolute up front: fits_dir,
        # science_file, and the wdir scratch root can be relative when main
        # runs directly on a hand-written or snapshot YAML.
        fits_root = os.path.abspath(input_yaml["fits_dir"])
        input_yaml["fits_dir"] = fits_root
        if not os.path.isabs(str(input_yaml.get("wdir") or ".")):
            input_yaml["wdir"] = os.path.abspath(input_yaml.get("wdir") or ".")
        science_file = os.path.abspath(science_file)
        output_dir_suffix = "_" + input_yaml["outdir_name"]

        fits_basename = os.path.basename(fits_root)
        reduced_dir_name = fits_basename + output_dir_suffix
        new_output_dir = os.path.join(os.path.dirname(fits_root), reduced_dir_name)

        # Keep the original science location: get_template resolves
        # per-dataset <dataset>/templates folders from it, while fpath is
        # later repointed at the staged copy inside the output tree.
        input_yaml["science_dir"] = os.path.dirname(os.path.abspath(science_file))

        # In template-preparation mode, outputs go to the science file's
        # original directory, so we must NOT create new_output_dir (it would
        # be left empty).  Only create it for normal photometry runs.
        if not prepare_template:
            Path(new_output_dir).mkdir(parents=True, exist_ok=True)

        #  Check for Existing Output
        filename_with_ext = os.path.basename(science_file)
        base, file_extension = os.path.splitext(filename_with_ext)
        base = base.replace(" ", "_").replace(".", "_")
        if prepare_template:
            # In template-preparation mode, cur_dir is the science file's
            # original directory; do NOT create a per-image subdirectory
            # under new_output_dir (it would be unused and left empty).
            cur_dir = os.path.dirname(science_file)
        else:
            # Mirror the input layout under the output root so nested science
            # directories produce nested output directories:
            #   fits_dir/<dataset>/science/x.fits
            #     -> <fits_dir>_REDUCED/<dataset>/science/<base>/
            root = os.path.dirname(science_file)
            sub_dirs = root.replace(fits_root, "").split("/")
            sub_dirs = [i.replace(" ", "_") for i in sub_dirs]
            cur_dir = new_output_dir
            for i in range(len(sub_dirs)):
                if i:  # Skip the empty leading element from the leading "/".
                    subdir_path = os.path.join(cur_dir, sub_dirs[i])
                    Path(subdir_path).mkdir(parents=True, exist_ok=True)
                    cur_dir = subdir_path
            cur_dir = os.path.join(cur_dir, base)
            Path(cur_dir).mkdir(parents=True, exist_ok=True)
        # Standardized per-image outputs (must include the FITS filename stem).
        # In template-preparation mode, the completion marker is the generated
        # template catalog rather than the normal per-image output CSV.
        if prepare_template:
            output_csv_path = os.path.join(
                os.path.dirname(science_file), f"ImageCalib_Template_{base}.csv"
            )
        else:
            output_csv_path = os.path.join(cur_dir, f"Output_{base}.csv")
            calibration_file = os.path.join(cur_dir, f"Calib_{base}.csv")

        #  Store Base Filename in YAML
        input_yaml["base"] = base

        # Deterministic RNG when no explicit seed is configured: the seed is
        # derived from the file bytes so re-running the same image is
        # bit-identical (injection sites, uncal factor, blank-site FAP draws),
        # while different images keep independent streams.
        if input_yaml.get("rng_seed") is None:
            input_yaml["rng_seed"] = _content_seed(science_file)
            logging.info(
                "rng_seed unset - using deterministic per-image seed %d derived from file content",
                input_yaml["rng_seed"],
            )

        #  Skip if output exists and we are not restarting (resume mode).
        # restart=True (default): reprocess all files (redo even if OUTPUT exists).
        # restart=False: skip files that already have Output_{base}.csv (only process new/unprocessed).
        if (
            os.path.exists(output_csv_path)
            and not input_yaml.get("restart", True)
            and not prepare_template
        ):
            _out = (
                f"ImageCalib_Template_{base}.csv in {os.path.dirname(science_file)}"
                if prepare_template
                else f"Output_{base}.csv in {cur_dir}"
            )
            logging.log(
                STATUS,
                log_step(
                    f"Skip (restart=False): {os.path.basename(science_file)} - {_out}. "
                    "Set restart=True to reprocess."
                ),
            )
            return None

        # cur_dir already points at the per-image output directory for both
        # modes; only the restart cleanup remains here.
        if not prepare_template:
            # When restart=True, clear any existing content in the per-image
            # output directory.  Filenames can be shortened/truncated between
            # runs, so old outputs with different names would otherwise
            # accumulate and cause confusion.
            if input_yaml.get("restart", True):
                import shutil as _shutil_for_clean

                _stale = [
                    os.path.join(cur_dir, f)
                    for f in os.listdir(cur_dir)
                    if not f.startswith(".")
                ]
                if _stale:
                    logging.info(
                        "Clearing %d stale file(s) from previous run in %s",
                        len(_stale),
                        cur_dir,
                    )
                    for _f in _stale:
                        try:
                            if os.path.isdir(_f):
                                _shutil_for_clean.rmtree(_f)
                            else:
                                os.remove(_f)
                        except Exception as _e:
                            logging.debug(
                                "Could not remove stale path %s: %s", _f, _e
                            )

        #  Set Up Logging
        # Close and remove existing handlers to avoid duplicate log output.
        for handler in logging.root.handlers[:]:
            handler.close()
            logging.root.removeHandler(handler)

        # Global verbosity control (0=quiet, 1=normal, 2=verbose, 3=debug).
        # The console handler is level-gated by the tier; the per-image log
        # file keeps INFO+ by default so a run reads top to bottom.  The
        # full DEBUG diagnostic record (per-bin, per-star, per-trial lines)
        # is written only on an explicit debug run (verbosity >= 3); bulk
        # coordinate/column dumps go to *_debug_dump.log instead.
        vlevel = resolve_verbose_level(input_yaml.get("global_verbose_level", 1))
        console_level = verbose_to_console_level(vlevel)

        # Plain formatter for the file log (no ANSI codes).
        log_file = os.path.join(cur_dir, f"LOG_{input_yaml['base']}.log")
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG if vlevel >= 3 else logging.INFO)
        # No per-line timestamp: the run's wall-clock start/end are logged
        # explicitly, so the level tag is the only prefix kept in the file.
        plain_formatter = PlainFormatter(
            fmt="%(levelname)s - %(message)s",
        )
        # PlainFormatter normalizes file lines itself.
        file_handler.setFormatter(plain_formatter)

        root_logger = logging.getLogger("")
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(file_handler)

        console = logging.StreamHandler()
        console.setLevel(logging.DEBUG)  # level enforced by ConsoleLevelFilter
        console.addFilter(ConsoleLevelFilter(console_level))

        # ColoredLevelFormatter normalizes console lines itself (level-aware
        # so the "[LEVEL] " tag stays inside the budget when one is set).
        formatter = ColoredLevelFormatter(use_color=True)
        console.setFormatter(formatter)

        logging.getLogger("").addHandler(console)

        # WARNING records get a stable [TAG] prefix and mark their
        # pipeline stage as warned.
        install_warning_tagger()
        reset_run_state()

        # Library DEBUG output (matplotlib findfont alone emits ~50k lines
        # per image) would flood the DEBUG-level log file.
        silence_noisy_loggers()

        # Prevents logging errors from crashing the program.
        logging.raiseExceptions = False

        # Wall-clock bracket for the whole run; the console formatter prints
        # no per-line timestamp, so the run's start/end live in the log itself.
        log_status(
            "Started: %s",
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
        )

        #  Handle Template or Science File
        replaced = False
        if prepare_template:
            fpath = science_file
            if os.path.exists(fpath + ".original"):
                # Restore the original file saved by a previous template-prep run.
                replaced = True
                os.remove(fpath)
                shutil.copyfile(fpath + ".original", fpath)
            elif not os.path.exists(fpath.replace(".original", "")):
                # Only pre-reduced file found - copy and save.
                logging.info("Pre-reduced file found; copying and saving.")
                shutil.copyfile(fpath, fpath.replace(".original", ""))
                fpath = fpath.replace(".original", "")
            elif ".original" in fpath:
                # Strip the ".original" suffix to recover the pre-template file.
                shutil.copyfile(fpath, fpath.replace(".original", ""))
                fpath = fpath.replace(".original", "")
            else:
                logging.info("Copying template for recovery.")
                shutil.copyfile(fpath, fpath + ".original")
        else:
            fpath = os.path.join(cur_dir, base + file_extension).replace(" ", "_")
            shutil.copyfile(science_file, fpath)

        # A delivered '<base>.weight<ext>' next to the input file is a
        # reduction-pipeline depth map (SWarp inverse-variance
        # convention); record it so it can be folded into the RMS weight
        # map written for this image below.
        _sb, _se = os.path.splitext(science_file)
        _ext_w = f"{_sb}.weight{_se}"
        input_yaml["science_extweight"] = _ext_w if os.path.isfile(_ext_w) else None

        fpath, was_shortened = shorten_filename_if_needed(fpath)

        #  Set Up File Paths and Logging
        input_yaml["fpath"] = fpath
        base_filename = os.path.basename(fpath)
        write_dir = (cur_dir + "/").replace(" ", "_")
        input_yaml["write_dir"] = write_dir
        # Run-opening block: version, input, start time, key config -
        # the RUN header that pairs with the RUN SUMMARY at the end.
        _cat_cfg = input_yaml.get("catalog", {}) or {}
        _ts_cfg_hdr = input_yaml.get("template_subtraction", {}) or {}
        _run_cfg = [
            ("Verbosity", "debug" if vlevel >= 3 else vlevel),
            ("nCPU", input_yaml.get("nCPU")),
            ("Catalog", _cat_cfg.get("use_catalog")),
            ("ForceConv", _ts_cfg_hdr.get("forceconv")),
        ]
        _run_cfg = [(k, v) for k, v in _run_cfg if v is not None]
        log_status(
            run_header(
                AUTOPHOT_VERSION,
                base_filename,
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
                _run_cfg,
            )
        )
        logging.info(
            "Report any issues at: https://github.com/Astro-Sean/autophot/issues"
        )
        if was_shortened or replaced:
            logging.info("Using pre-processed file")
        # Header facts collected here and rendered as one table below.
        _img_kv = []

        # When processing a template, ensure TELESCOP/INSTRUME/FILTER exist (e.g. after restore from .original)
        # Create a copy in the science directory to avoid crosstalk when multiple images use the same template
        if prepare_template and "templates" in os.path.normpath(fpath):
            try:
                # Copy template to science directory to avoid modifying shared template file
                sci_dir = Path(fpath).parent
                template_name = Path(fpath).name
                template_copy = str(sci_dir / f"template_{template_name}")
                shutil.copy2(fpath, template_copy)
                fpath = template_copy

                with fits.open(fpath, mode="update") as hdul:
                    h = hdul[0].header
                    if not h.get("TELESCOP") or not str(h.get("TELESCOP", "")).strip():
                        norm = os.path.normpath(fpath)
                        # Support both modern (r_template) and legacy (rp_template)
                        # folder names for ugriz template directories.
                        folder_band = None
                        for part in norm.split(os.sep):
                            if not part.endswith("_template"):
                                continue
                            prefix = part.split("_")[0]
                            if prefix in {"u", "g", "r", "i", "z"}:
                                folder_band = prefix
                                break
                            if prefix in {"up", "gp", "rp", "ip", "zp"}:
                                folder_band = prefix[:-1]
                                break

                        if folder_band is not None:
                            tele, inst = "SDSS", "SDSS"
                            h["TELESCOP"], h["INSTRUME"], h["FILTER"] = (
                                tele,
                                inst,
                                folder_band,
                            )
                        else:
                            for folder, (tele, inst, band) in [
                                ("J_template", "2MASS", "2MASS", "J"),
                                ("H_template", "2MASS", "2MASS", "H"),
                                ("K_template", "2MASS", "2MASS", "K"),
                            ]:
                                if folder in norm:
                                    h["TELESCOP"], h["INSTRUME"], h["FILTER"] = (
                                        tele,
                                        inst,
                                        band,
                                    )
                                    break
                        hdul.flush()
                # Invalidate FITS cache so subsequent reads see the updated header
                try:
                    from ..core.functions import invalidate_fits_cache

                    invalidate_fits_cache(fpath)
                except Exception as _e:
                    logging.debug(
                        "Could not invalidate FITS cache for %s: %s", fpath, _e
                    )
            except Exception as e:
                logging.debug("Could not ensure template headers: %s", e)

        # =============================================================================
        # Image and Header Processing
        # =============================================================================
        #  Load Image and Header Data (single open to avoid repeated file I/O)
        image, header = get_image_and_header(fpath)

        if np.issubdtype(image.dtype, np.integer):
            # Promote to float32 early so NaNs can be represented without
            # doubling memory (float64) for full-frame images.
            image = image.astype(np.float32)
            safe_fits_write(fpath, image, header)

        #  Extract Instrument, Telescope, and Filter metadata
        telescope_key = "TELESCOP"
        instrument_key = "INSTRUME"
        filter_key = "FILTER"
        telescope = header.get(telescope_key)
        instrument = header.get(instrument_key)
        filt = header.get(filter_key)

        # For template images that may lack TELESCOP/INSTRUME/FILTER, set a
        # generic telescope/instrument and infer the filter from the template
        # folder name (e.g. .../V_template/ -> FILTER='V'), then write them into
        # the FITS header before enforcing the requirement.
        is_template = "templates" in os.path.normpath(fpath)
        if is_template and (
            not telescope
            or str(telescope).strip() == ""
            or not instrument
            or str(instrument).strip() == ""
            or not filt
            or str(filt).strip() == ""
        ):
            # Generic placeholders for templates without explicit telescope/instrument.
            if not telescope or str(telescope).strip() == "":
                header[telescope_key] = "Unknown_reference"
                telescope = "Unknown_reference"
            if not instrument or str(instrument).strip() == "":
                header[instrument_key] = "Unknown_instrument"
                instrument = "Unknown_instrument"

            # Infer filter from the template folder name, e.g. V_template, gp_template.
            if not filt or str(filt).strip() == "":
                norm_path = os.path.normpath(fpath)
                filt_candidate = None
                for part in norm_path.split(os.sep):
                    if part.endswith("_template"):
                        base = part.split("_")[0]
                        # gp_template -> g, zp_template -> z, otherwise use as-is.
                        if base.endswith("p") and len(base) > 1:
                            filt_candidate = base[:-1]
                        else:
                            filt_candidate = base
                        break
                if filt_candidate:
                    header[filter_key] = filt_candidate
                    filt = filt_candidate

            # Persist inferred keywords back into the template file
            # Fix header card ordering and ensure NAXIS values are valid
            try:
                header["NAXIS"] = 2
                header["NAXIS1"] = image.shape[1]
                header["NAXIS2"] = image.shape[0]

                # FITS rejects None/non-int NAXIS cards; repair or drop them.
                for key in ["NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "NAXIS4"]:
                    if key in header:
                        val = header[key]
                        if val is None or not isinstance(val, int):
                            if key == "NAXIS":
                                header[key] = 2
                            elif key == "NAXIS1":
                                header[key] = image.shape[1]
                            elif key == "NAXIS2":
                                header[key] = image.shape[0]
                            else:
                                del header[key]

                safe_fits_write(fpath, image, header)
            except Exception as e:
                logging.warning("Header write failed: %s, using minimal header", e)
                minimal_header = fits.Header()
                minimal_header["NAXIS"] = 2
                minimal_header["NAXIS1"] = image.shape[1]
                minimal_header["NAXIS2"] = image.shape[0]
                # Copy essential WCS keywords if they exist
                for wcs_key in [
                    "CRPIX1",
                    "CRPIX2",
                    "CRVAL1",
                    "CRVAL2",
                    "CD1_1",
                    "CD1_2",
                    "CD2_1",
                    "CD2_2",
                    "CTYPE1",
                    "CTYPE2",
                ]:
                    if wcs_key in header:
                        minimal_header[wcs_key] = header[wcs_key]
                safe_fits_write(fpath, image, minimal_header)

        if not telescope or str(telescope).strip() == "":
            logging.warning(
                "FITS header missing or empty TELESCOP keyword; using 'unknown'. Image: %s",
                fpath,
            )
            telescope = "unknown"
        if not instrument or str(instrument).strip() == "":
            logging.warning(
                "FITS header missing or empty INSTRUME keyword; using 'unknown'. Image: %s",
                fpath,
            )
            instrument = "unknown"
        telescope = str(telescope).strip()
        instrument = str(instrument).strip()

        #  Load Telescope Configuration from YAML (built-in merged if telescope.yml missing; supports INSTRUME only)
        telescope_data = load_telescope_config(input_yaml["wdir"])
        instrument_key, telescope_config = get_instrument_config(
            telescope_data, telescope, instrument
        )
        if telescope_config is None and (
            telescope == "unknown" or instrument == "unknown"
        ):
            # Mixed case (e.g. real TELESCOP with missing INSTRUME) with no
            # matching entry: fall back to the built-in unknown/unknown config.
            instrument_key, telescope_config = get_instrument_config(
                telescope_data, "unknown", "unknown"
            )
            if telescope_config is not None:
                telescope, instrument = "unknown", "unknown"
        if telescope_config is None:
            raise ValueError(
                f"No telescope.yml entry found for telescope '{telescope}' and instrument '{instrument}'. "
                f"Please add an entry to telescope.yml or run `autophot-inspect-telescope` to build the database. "
                f"Supported telescopes/instruments can be found in telescope.yml."
            )

        #  Handle Modified Julian Date (MJD)
        # Try telescope.yml mjd keyword, then common alternates, then date conversion.
        mjd_key = telescope_config.get("mjd", "MJD-OBS")
        date_key = telescope_config.get("date", "DATE-OBS")
        date_mjd = np.nan
        # Which header keyword produced the MJD (recorded in the Calib
        # header so downstream time corrections know the convention).
        mjd_key_used = None
        try:
            if mjd_key and mjd_key != "not_given_by_user" and mjd_key in header:
                mjd_value = header[mjd_key]
                date_mjd = float(mjd_value) if mjd_value is not None else np.nan
                if np.isfinite(date_mjd) and date_mjd != 0:
                    mjd_key_used = mjd_key
        except (TypeError, ValueError):
            pass
        if not np.isfinite(date_mjd) or date_mjd == 0:
            for alt in ("MJD", "OBSMJD", "MJDSTART", "MJD-OBS", "MJD_OBS"):
                if alt != mjd_key and alt in header:
                    try:
                        mjd_value = header[alt]
                        date_mjd = float(mjd_value) if mjd_value is not None else np.nan
                        if np.isfinite(date_mjd) and date_mjd != 0:
                            logging.info("MJD from keyword %r: %.3f", alt, date_mjd)
                            mjd_key_used = alt
                            break
                    except (TypeError, ValueError):
                        pass
        if not np.isfinite(date_mjd) or date_mjd == 0:
            try:
                if date_key and date_key != "not_given_by_user" and date_key in header:
                    date_iso = header[date_key]
                    date_mjd = convert_to_mjd_astropy(date_iso)
                    if np.isfinite(date_mjd) and date_mjd != 0:
                        mjd_key_used = date_key
            except Exception as e:
                logging.warning(
                    "Failed to convert date from header key %s: %s", date_key, e
                )
        if telescope == "MPI-2.2" and "TDP-MID" in header:
            date_mjd = header["TDP-MID"]
            mjd_key_used = "TDP-MID"
            logging.info("MPI-2.2MM detected (TDP-MID); MJD: %.3f", date_mjd)
        if not np.isfinite(date_mjd) or date_mjd == 0:
            date_mjd = Time.now().mjd
            logging.info(
                "Invalid MJD detected; setting MJD to today's value: %.1f", date_mjd
            )

        # Observation epoch for downstream consumers.  "mjd" feeds
        # proper-motion propagation of reference-frame calibrators
        # (autophot/calibration/epoch_propagation.py); "MJD" is read when
        # writing other-source records and was previously never set.
        input_yaml["mjd"] = float(date_mjd)
        input_yaml["MJD"] = float(date_mjd)

        # DISABLED: Gain correction removed for consistency.
        # The image stays in ADU; gain is applied internally within photometry
        # functions (e.g. aperture.py) so there is no ambiguity about units.
        # (The retired heuristic multiplied the image by gain when the median
        # was < 1e-6 and gain > 1e6.)

        # Keep NaNs (chip gaps); the background estimator masks them.
        safe_fits_write(fpath, image, header)

        #  Handle Saturation (telescope.yml may use saturate: not_given_by_user)
        # Priority:
        #   1) telescope.yml explicit keyword if valid and present in header
        #   2) fallback to standard 'SATURATE' header key if present
        #   3) otherwise, treat as effectively no hard saturation (inf)
        # Note: Use module-level constants for consistent SATURATE handling

        saturate_key = telescope_config.get("saturate", "SATURATE")
        if (
            saturate_key
            and saturate_key != "not_given_by_user"
            and saturate_key in header
        ):
            saturate = header[saturate_key]
        elif "SATURATE" in header:
            saturate = header["SATURATE"]
        else:
            # No usable saturation keyword provided; assume effectively no hard
            # saturation so downstream masks do not classify the entire frame
            # as saturated.
            saturate = SATURATE_INTERNAL_FALLBACK

        # Non-numeric SATURATE -> treat as no limit.
        try:
            saturate = float(saturate)
        except (TypeError, ValueError):
            logging.warning(
                f"SATURATE keyword has invalid value '{saturate}' (not a number); "
                f"falling back to no saturation limit."
            )
            saturate = SATURATE_INTERNAL_FALLBACK

        # A finite value this large is a stored "no limit" placeholder (the
        # FITS sentinel this pipeline writes, or an upstream 1e30), not a real
        # detector level.  Map it to the internal no-limit so SExtractor and
        # masking do not treat it as a physical threshold.
        if np.isfinite(saturate) and saturate >= SATURATE_SENTINEL_MIN:
            logging.info(
                f"SATURATE value {saturate:g} is a no-limit placeholder, not a "
                f"detector level; proceeding without saturation checks."
            )
            saturate = SATURATE_INTERNAL_FALLBACK

        input_yaml["saturate"] = saturate
        # FITS headers cannot store inf; only write saturate when it is finite.
        if np.isfinite(saturate):
            header["saturate"] = float(saturate)
        else:
            # FITS needs a finite stand-in when saturate is inf.
            header["saturate"] = SATURATE_FITS_FALLBACK

        #  Handle Read Noise and Airmass (telescope.yml may use not_given_by_user)
        # MaxIm and similar writers store junk strings in numeric metadata
        # keywords; coerce here so a string never reaches numeric comparisons.
        rn_key = telescope_config.get("readnoise", "RDNOISE")
        readnoise = _header_numeric_value(rn_key, header)
        if readnoise is None:
            if rn_key not in (None, "", "not_given_by_user") and str(rn_key) in header:
                logging.warning(
                    f"Read-noise keyword {rn_key} has invalid value "
                    f"'{header[str(rn_key)]}' (not a number); using 0."
                )
            readnoise = 0.0

        am_key = telescope_config.get("airmass", "AIRMASS")
        airmass = _header_numeric_value(am_key, header)
        if airmass is None or airmass <= 0:
            if (
                airmass is None
                and am_key not in (None, "", "not_given_by_user")
                and str(am_key) in header
            ):
                logging.warning(
                    f"Airmass keyword {am_key} has invalid value "
                    f"'{header[str(am_key)]}' (not a number); using 1."
                )
            airmass = 1.0

        input_yaml["read_noise"] = readnoise
        input_yaml["airmass"] = airmass
        header["RDNOISE"] = readnoise

        #  Handle Exposure Time - coadds and reference templates often omit EXPTIME.
        # Fall back to default_input exposure_time (30 s) and warn rather than fail.
        primary_key = telescope_config.get("exptime", "EXPTIME")
        pref = [] if primary_key == "not_given_by_user" else [primary_key]
        try:
            exposure_time, used_exptime_key = exposure_seconds_from_header(header, pref)
        except ValueError as exc:
            fallback = float(input_yaml.get("exposure_time", 30.0) or 30.0)
            if not (np.isfinite(fallback) and fallback > 0):
                fallback = 30.0
            exposure_time = fallback
            if is_template:
                used_exptime_key = "default_input.exposure_time (template)"
            else:
                used_exptime_key = "default_input.exposure_time (assumed)"
            logging.warning(
                "No usable exposure time in FITS header for %s; assuming %.3g s "
                "from default_input.exposure_time. Set EXPTIME in the header to "
                "override. (%s)",
                fpath,
                float(exposure_time),
                exc,
            )
            header["EXPTIME"] = float(exposure_time)
            if "EXPOSURE" not in header:
                header["EXPOSURE"] = float(exposure_time)
        header["exptime"] = float(exposure_time)
        _img_kv.append(
            ("Exposure time", f"{float(exposure_time):.5g} s ({used_exptime_key})")
        )

        ImageFWHM = None

        # =============================================================================
        #          Populate Output Dictionary
        # =============================================================================

        # Removed dead code - first output = OrderedDict assignment was completely replaced later

        #  Update Input YAML with Instrument Metadata
        input_yaml.update(
            {
                "tele": telescope,
                "inst": instrument,
                "instrument_key": instrument_key,
            }
        )

        # =============================================================================
        # Filter and Pixel Scale
        # =============================================================================
        #  Find Correct Filter Key
        avoid_keys = NON_FILTER_VALUES

        if is_template:
            # For templates, trust the FILTER keyword (or common variants) directly.
            for fk in FILTER_HEADER_CANDIDATES:
                if fk in header and str(header[fk]).strip().lower() not in avoid_keys:
                    input_yaml["filter_key"] = fk
                    raw_filter = str(header[fk]).strip()
                    imageFilter = raw_filter
                    break
            else:
                raise Exception(
                    f"Template image {fpath} is missing a usable FILTER keyword."
                )
            # If we have a telescope.yml mapping for this telescope/instrument, apply it for templates too.
            try:
                mapping = telescope_data[telescope][instrument_key][instrument]
                if isinstance(mapping, dict):
                    _meta = {
                        "Name",
                        "filter_key_0",
                        "mjd",
                        "date",
                        "gain",
                        "saturate",
                        "readnoise",
                        "airmass",
                        "exptime",
                        "pixel_scale",
                    }
                    m = mapping.get(imageFilter)
                    # Single-letter bands skip the normalized match: 'i'
                    # normalizes to 'I' but they are different systems,
                    # so a single-char token needs an exact key.
                    if m is None and len(str(imageFilter).strip()) != 1:
                        _if_norm = _norm_filter_token(imageFilter)
                        for k, v in mapping.items():
                            if (
                                k not in _meta
                                and isinstance(v, str)
                                and _norm_filter_token(k) == _if_norm
                            ):
                                m = v
                                break
                    if m is not None:
                        imageFilter = m
            except Exception as e:
                logging.warning(
                    "Failed to apply telescope.yml filter mapping for template: %s", e
                )
        else:
            # Science images: resolve filter via telescope.yml filter_key_* mappings.
            _inst = telescope_data[telescope][instrument_key][instrument]
            _filter_meta = {
                "Name",
                "filter_key_0",
                "mjd",
                "date",
                "gain",
                "saturate",
                "readnoise",
                "airmass",
                "exptime",
                "pixel_scale",
            }
            filter_keys = sorted(
                (i for i in _inst if str(i).startswith("filter_key_")),
                key=lambda i: (
                    int(str(i).rsplit("_", 1)[1])
                    if str(i).rsplit("_", 1)[1].isdigit()
                    else 0
                ),
            )
            # First usable filter keyword wins: the instrument's configured
            # filter_key_* entries are tried before the canonical list, so
            # instruments whose band lives in ESO/NOT-style keywords resolve
            # even when FILTER is absent.
            header_key_candidate = find_filter_header_key(
                header, extra_keys=[_inst[fk] for fk in filter_keys]
            )
            if header_key_candidate is None:
                raise Exception("Cannot determine image filter from header.")

            #  Get Image Filter
            input_yaml["filter_key"] = header_key_candidate
            raw_filter = str(header[header_key_candidate]).strip()
            # Use telescope.yml mapping if available; otherwise use heuristics
            imageFilter = None
            if telescope in telescope_data and instrument_key in telescope_data.get(
                telescope, {}
            ):
                mapping = telescope_data[telescope][instrument_key].get(instrument, {})
                imageFilter = mapping.get(raw_filter)
                # Single-letter bands skip the normalized match: 'i'
                # normalizes to 'I' but they are different systems,
                # so a single-char token needs an exact key.
                if imageFilter is None and len(raw_filter) != 1:
                    _rf_norm = _norm_filter_token(raw_filter)
                    for k, v in mapping.items():
                        if (
                            k not in _filter_meta
                            and isinstance(v, str)
                            and _norm_filter_token(k) == _rf_norm
                        ):
                            imageFilter = v
                            break

            # Telescope-blind: if no mapping found, use heuristic to derive filter
            if imageFilter is None:
                imageFilter = _heuristic_filter_mapping(raw_filter)
                if imageFilter != raw_filter:
                    logging.info(
                        f"Filter '{raw_filter}' mapped to '{imageFilter}' via heuristic (no telescope.yml entry)"
                    )
            elif str(imageFilter).strip().lower() not in _KNOWN_BAND_TOKENS:
                # A configured mapping can still resolve to a non-band token
                # (identity entries like 'g_sdss: g_sdss' written by older
                # scans). Give the heuristic a pass so the worker resolves it
                # the same way check_filters did.
                mapped_heuristic = _heuristic_filter_mapping(str(imageFilter))
                if (
                    str(mapped_heuristic).strip().lower()
                    != str(imageFilter).strip().lower()
                ):
                    logging.info(
                        f"Filter '{raw_filter}' maps to '{imageFilter}' in telescope.yml; "
                        f"resolved to '{mapped_heuristic}'"
                    )
                    imageFilter = mapped_heuristic
            if str(imageFilter).strip().lower() not in _KNOWN_BAND_TOKENS:
                logging.warning(
                    f"Filter '{raw_filter}' not recognised by telescope.yml or heuristics; "
                    "passing it through unmapped (catalog calibration may not match a band)."
                )

        # =============================================================================
        # Pixel Scale
        # =============================================================================
        # Prefer pixel scale from existing WCS when available; otherwise fall back
        # to the telescope.yml value (science images) or leave None (templates).

        pixel_scale = None
        try:
            with SuppressStdout():
                imageWCS = get_wcs(header)  # WCS values, may raise if no valid WCS
                if imageWCS is None:
                    # Debug: show what WCS keywords are present
                    wcs_keys = [
                        k
                        for k in header.keys()
                        if k.startswith(
                            (
                                "CRPIX",
                                "CRVAL",
                                "CDELT",
                                "CTYPE",
                                "CD1_",
                                "CD2_",
                                "PC1_",
                                "PC2_",
                                "PV",
                            )
                        )
                    ]
                    logging.debug("WCS keywords in header: %s", wcs_keys)
                    logging.debug(
                        "CTYPE1/CTYPE2: %s, %s",
                        header.get("CTYPE1", "N/A"),
                        header.get("CTYPE2", "N/A"),
                    )
                    # astropy rejected the header WCS, but some products
                    # (e.g. pswarp) still carry valid CD/CDELT cards - the
                    # raw matrix still beats the telescope.yml value, so
                    # try it before falling back.
                    pixel_scale_candidate = np.nan
                    try:
                        if all(
                            k in header for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
                        ):
                            _det = abs(
                                float(header["CD1_1"]) * float(header["CD2_2"])
                                - float(header["CD1_2"]) * float(header["CD2_1"])
                            )
                            if _det > 0:
                                pixel_scale_candidate = _det**0.5 * 3600.0
                        if (
                            not np.isfinite(pixel_scale_candidate)
                            and "CDELT1" in header
                        ):
                            pixel_scale_candidate = (
                                abs(float(header["CDELT1"])) * 3600.0
                            )
                    except (TypeError, ValueError):
                        pixel_scale_candidate = np.nan
                else:
                    xy_pixel_scales = proj_plane_pixel_scales(imageWCS)
                    if xy_pixel_scales is not None and len(xy_pixel_scales) > 0:
                        pixel_scale_candidate = (
                            float(xy_pixel_scales[0]) * 3600.0
                        )  # arcsec/pixel
                    else:
                        pixel_scale_candidate = np.nan
        except Exception as e:
            log_exception(e)
            pixel_scale_candidate = np.nan

        # Accept WCS-derived value only if it looks sensible
        if np.isfinite(pixel_scale_candidate) and 0 < pixel_scale_candidate <= 5:
            pixel_scale = pixel_scale_candidate
            _img_kv.append(("Pixel scale", f"{pixel_scale:.3f} arcsec/px (WCS)"))
        else:
            if not is_template:
                # Fallback: use telescope.yml pixel_scale if defined
                ps = telescope_data[telescope][instrument_key][instrument].get(
                    "pixel_scale"
                )
                if ps is not None:
                    try:
                        pixel_scale = float(ps)
                        _img_kv.append(
                            (
                                "Pixel scale",
                                f"{pixel_scale:.3f} arcsec/px (telescope.yml)",
                            )
                        )
                    except Exception:
                        pixel_scale = None
            if pixel_scale is None:
                logging.warning(
                    "Could not determine pixel scale from WCS or telescope.yml; leaving as None."
                )

        #  Special Case for MPI+GROND in the IR
        if telescope == "MPI-2.2":
            if "BACKMEAN" in header:
                backmean_val = float(header["BACKMEAN"])
                image += backmean_val
                logging.info(
                    "MPI-2.2 / GROND: added BACKMEAN = %.3e to image (restoring raw level before our background subtraction).",
                    backmean_val,
                )
            if imageFilter in ["J", "H", "K"]:
                IR_gain_key = f"{imageFilter}_GAIN"
                if IR_gain_key in header:
                    logging.info(
                        "Detected GROND IR; setting GAIN key to %s", IR_gain_key
                    )
                    header["gain"] = header[IR_gain_key]

        #  Handle Gain - after instrument-specific header patches (e.g. GROND IR).
        # telescope.yml gain can be either a numeric value (e-/ADU) or a header keyword.
        primary_gain = telescope_config.get("gain", "GAIN")

        # Check if telescope.yml gain is a numeric value (direct gain in e-/ADU)
        if isinstance(primary_gain, (int, float)) and primary_gain > 0:
            gain = float(primary_gain)
            gain_header_key = f"telescope.yml_gain_{primary_gain}"
            _img_kv.append(("Gain", f"{gain:.5g} e-/ADU (telescope.yml)"))
        elif primary_gain == "not_given_by_user":
            # No gain specified in telescope.yml, use header lookup
            try:
                gain, gain_header_key = gain_e_per_adu_from_header(header, [])
                _img_kv.append(
                    ("Gain", f"{float(gain):.5g} e-/ADU ({gain_header_key})")
                )
            except ValueError as exc:
                img_type = "template" if is_template else "science"
                logging.warning(
                    "%s image has no usable GAIN in FITS header (%s). "
                    "Falling back to input_yaml['gain']=%.2f e-/ADU. "
                    "Set 'gain' in input YAML or telescope.yml if this is incorrect.",
                    img_type.capitalize(),
                    exc,
                    float(input_yaml.get("gain", 1.0)),
                )
                gain = float(resolve_gain_e_per_adu(None, input_yaml))
                gain_header_key = f"fallback_from_yaml_gain_{gain:.2f}"
                _img_kv.append(("Gain", f"{gain:.5g} e-/ADU (input_yaml fallback)"))
        else:
            # telescope.yml gain is a header keyword string
            pref_gain = [primary_gain]
            try:
                gain, gain_header_key = gain_e_per_adu_from_header(header, pref_gain)
                _img_kv.append(
                    ("Gain", f"{float(gain):.5g} e-/ADU ({gain_header_key})")
                )
            except ValueError as exc:
                img_type = "template" if is_template else "science"
                logging.warning(
                    "%s image has no usable GAIN in FITS header (%s). "
                    "Falling back to input_yaml['gain']=%.2f e-/ADU. "
                    "Set 'gain' in input YAML or telescope.yml if this is incorrect.",
                    img_type.capitalize(),
                    exc,
                    float(input_yaml.get("gain", 1.0)),
                )
                gain = float(resolve_gain_e_per_adu(None, input_yaml))
                gain_header_key = f"fallback_from_yaml_gain_{gain:.2f}"
                _img_kv.append(("Gain", f"{gain:.5g} e-/ADU (input_yaml fallback)"))

        #  Update WCS Pixel Scale
        input_yaml["wcs"]["pixel_scale"] = pixel_scale

        #  Update Target Coordinates
        if input_yaml["target_name"] is not None:
            target_ra = input_yaml["target_ra"]
            target_dec = input_yaml["target_dec"]
            if target_ra is None or target_dec is None:
                logging.error(
                    f"Target name '{input_yaml['target_name']}' provided but "
                    f"target_ra={target_ra}, target_dec={target_dec}. "
                    "Please provide valid coordinates or remove target_name."
                )
                raise ValueError(
                    f"Missing coordinates for target '{input_yaml['target_name']}'. "
                    "Provide target_ra/target_dec or remove target_name."
                )
            target_coords = SkyCoord(
                target_ra, target_dec, unit=(u.deg, u.deg), frame="icrs"
            )
            input_yaml["target_ra"] = target_coords.ra.degree
            input_yaml["target_dec"] = target_coords.dec.degree
        elif (
            input_yaml["target_ra"] is not None and input_yaml["target_dec"] is not None
        ):
            target_coords = SkyCoord(
                input_yaml["target_ra"],
                input_yaml["target_dec"],
                unit=(u.deg, u.deg),
                frame="icrs",
            )
            input_yaml["target_ra"] = target_coords.ra.degree
            input_yaml["target_dec"] = target_coords.dec.degree
        else:
            try:
                use_hdr = input_yaml.get("use_header_radec", False)
                if use_hdr:
                    # Allow True (use default keys) or an explicit (RA_KEY, DEC_KEY) mapping.
                    ra_key, dec_key = "CAT-RA", "CAT-DEC"
                    if isinstance(use_hdr, (list, tuple)) and len(use_hdr) >= 2:
                        ra_key, dec_key = (
                            str(use_hdr[0]).strip(),
                            str(use_hdr[1]).strip(),
                        )
                    elif isinstance(use_hdr, str) and "," in use_hdr:
                        parts = [p.strip() for p in use_hdr.split(",") if p.strip()]
                        if len(parts) >= 2:
                            ra_key, dec_key = parts[0], parts[1]

                    if ra_key in header and dec_key in header:
                        ra_val = header[ra_key]
                        dec_val = header[dec_key]

                        # Heuristic units:
                        # - sexagesimal RA strings -> hourangle
                        # - numeric values -> degrees
                        ra_is_str = isinstance(ra_val, str)
                        dec_is_str = isinstance(dec_val, str)
                        ra_unit = (
                            u.hourangle if (ra_is_str and ":" in ra_val) else u.deg
                        )
                        dec_unit = u.deg

                        target_coords = SkyCoord(
                            ra_val,
                            dec_val,
                            unit=(ra_unit, dec_unit),
                            frame="icrs",
                        )
                        input_yaml["target_ra"] = float(target_coords.ra.degree)
                        input_yaml["target_dec"] = float(target_coords.dec.degree)
                        logging.info(
                            "Using target RA/Dec from header keys %s/%s: RA=%.6f deg, Dec=%.6f deg",
                            ra_key,
                            dec_key,
                            float(target_coords.ra.degree),
                            float(target_coords.dec.degree),
                        )
                    else:
                        logging.info(
                            "use_header_radec enabled but header keys not found: RA_KEY=%s present=%s, DEC_KEY=%s present=%s",
                            ra_key,
                            ra_key in header,
                            dec_key,
                            dec_key in header,
                        )
            except Exception as e:
                logging.info("No RA/DEC keywords found (%s).", e)

        #  Set Target Name - canonical_target_name applies the same
        #  fallback as the driver pre-fetch so catalog cache keys agree.
        #  Keep the user-facing name (with its SN/AT prefix) for plot
        #  labels: canonical_target_name strips the prefix for cache keys.
        #  Prefer the TNS-resolved name_prefix + objname when present.
        input_yaml["target_name_display"] = display_target_name(input_yaml)
        input_yaml["target_name"] = canonical_target_name(input_yaml)

        #  Update Input YAML with Image and Filter Metadata
        input_yaml["imageFilter"] = imageFilter
        input_yaml["pixel_scale"] = pixel_scale
        input_yaml["exposure_time"] = float(exposure_time)
        input_yaml["saturate"] = saturate
        input_yaml["gain"] = gain

        #  Log Telescope and Instrument Metadata
        date = Time([date_mjd], format="mjd", scale="utc")
        date_str = date.iso[0].split(" ")[0]
        time_str = date.iso[0].split(" ")[1]

        # e.g. "8:00pm"
        try:
            time_obj = datetime.datetime.strptime(time_str, "%H:%M:%S.%f")
            time_obj = datetime.datetime.strptime(
                time_obj.strftime("%H:%M:%S"), "%H:%M:%S"
            )
            formatted_time = time_obj.strftime("%-I%p").lower()
        except Exception as _e:
            logging.debug(
                "Could not reformat observation time %r: %s", time_str, _e
            )
            formatted_time = time_str

        # dd-mm-year
        try:
            date_obj = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            formatted_date = date_obj.strftime("%d-%m-%Y")
        except Exception as _e:
            logging.debug(
                "Could not reformat observation date %r: %s", date_str, _e
            )
            formatted_date = date_str  # Fallback to original format if parsing fails

        _img_kv.append(
            (
                "Observation",
                f"{formatted_date} {formatted_time} | {telescope} | "
                f"{instrument} | {imageFilter}",
            )
        )

        if pixel_scale:
            input_yaml["pixel_scale"] = pixel_scale

        if np.isfinite(saturate) and saturate != SATURATE_INTERNAL_FALLBACK:
            _img_kv.append(("Saturation", f"{saturate:.1f} ADU"))
        else:
            _img_kv.append(("Saturation", "not available (no limit)"))

        if readnoise > 0:
            _img_kv.append(("Read noise", f"{readnoise:.3f} e-"))

        if "airmass" in input_yaml and input_yaml["airmass"]:
            _img_kv.append(("Airmass", f"{input_yaml['airmass']:.3f}"))

        header["gain"] = gain
        # saturate and RDNOISE were already written to the header above.

        log_status(ascii_kv("IMAGE", _img_kv, framed=True))

        # =============================================================================
        # Image Preprocessing
        # =============================================================================
        begin_stage("Image preprocessing")

        # -------------------------------------------------------------------------
        # Trim NaN boundaries (chip gaps / no-coverage edges)
        # -------------------------------------------------------------------------
        trim_nan_edges = input_yaml["preprocessing"].get("trim_nan_edges", True)
        if trim_nan_edges:
            try:
                # Get target pixel coordinates to ensure target stays in image.
                target_x, target_y = None, None
                if "target_ra" in input_yaml and "target_dec" in input_yaml:
                    try:
                        # Reuse the pipeline WCS (imageWCS) when available;
                        # only rebuild from header if imageWCS is missing.
                        wcs = (
                            imageWCS
                            if imageWCS is not None
                            else get_wcs(header, silent=True)
                        )
                        if wcs is not None and wcs.has_celestial:
                            target_x, target_y = wcs.all_world2pix(
                                float(input_yaml["target_ra"]),
                                float(input_yaml["target_dec"]),
                                0,
                            )
                            target_x, target_y = float(target_x), float(target_y)
                            logging.debug(
                                "Target position for NaN trimming: (%.1f, %.1f) px",
                                target_x,
                                target_y,
                            )
                    except Exception as wcs_exc:
                        logging.warning(
                            "Could not get target pixel coords for NaN trimming: %s",
                            wcs_exc,
                        )

                buffer = input_yaml["preprocessing"].get("nan_trim_buffer", 10)
                image, header, trim_info = _trim_nan_boundaries(
                    image,
                    header,
                    target_x=target_x,
                    target_y=target_y,
                    buffer_pixels=buffer,
                )
                if trim_info.get("trimmed", False):
                    logging.info(
                        "Trimmed NaN boundaries: %s -> %s",
                        trim_info.get("original_shape"),
                        trim_info.get("trimmed_shape"),
                    )
                    safe_fits_write(fpath, image, header)

                    # Refresh WCS and recalculate target pixel coordinates.
                    # Update imageWCS in-place so all downstream code uses the
                    # post-trim WCS consistently.
                    try:
                        imageWCS = _safe_wcs_from_header(header, silent=True)
                        if (
                            imageWCS is not None
                            and "target_ra" in input_yaml
                            and "target_dec" in input_yaml
                        ):
                            new_target_x, new_target_y = imageWCS.all_world2pix(
                                float(input_yaml["target_ra"]),
                                float(input_yaml["target_dec"]),
                                0,
                            )
                            input_yaml["target_x_pix"] = float(new_target_x)
                            input_yaml["target_y_pix"] = float(new_target_y)
                            logging.debug(
                                "Target pixel coordinates refreshed after trimming: (%.1f, %.1f) px",
                                float(new_target_x),
                                float(new_target_y),
                            )
                        elif imageWCS is None:
                            logging.warning(
                                "WCS not available after trimming; cannot refresh target coordinates"
                            )
                    except Exception as wcs_refresh_exc:
                        logging.warning(
                            "Could not refresh target coordinates after trimming: %s",
                            wcs_refresh_exc,
                        )
            except Exception as trim_exc:
                logging.warning("NaN boundary trimming failed: %s", trim_exc)

        #  Image Trimming
        trim_image = input_yaml["preprocessing"].get("trim_image", 0)
        do_trim = trim_image > 0

        if do_trim:
            try:
                pixel_scale = float(input_yaml.get("pixel_scale", 0.0))  # arcsec/pixel
            except (ValueError, TypeError):
                pixel_scale = 0.0
            if not np.isfinite(pixel_scale) or pixel_scale <= 0:
                # A guessed plate scale would silently crop the wrong size.
                logging.warning(
                    "trim_image: pixel_scale unavailable; assuming 1.0 arcsec/pixel"
                )
                pixel_scale = 1.0

            image_width_arcmin = image.shape[1] * pixel_scale / 60.0
            image_height_arcmin = image.shape[0] * pixel_scale / 60.0
            min_image_dim_arcmin = min(image_width_arcmin, image_height_arcmin)

            # Skip trimming when the requested size would cover the whole image.
            if trim_image >= min_image_dim_arcmin:
                logging.warning(
                    f"Requested trim size ({trim_image} arcmin) is larger than image "
                    f"({image_width_arcmin:.1f} x {image_height_arcmin:.1f} arcmin). "
                    f"Skipping trim operation."
                )
                do_trim = False

        if do_trim:
            try:
                logging.log(
                    STATUS,
                    log_step(
                        f"Trim: {base_filename} to {trim_image} arcmin (target center)"
                    ),
                )
                imageWCS = get_wcs(header)

                if (
                    imageWCS is None
                    or not hasattr(imageWCS, "celestial")
                    or imageWCS.celestial is None
                ):
                    logging.warning(
                        "WCS is not suitable for celestial coordinates, using pixel-based trimming"
                    )
                    # Fall back to pixel-based trimming using target pixel coords.
                    if "target_x_pix" in input_yaml and "target_y_pix" in input_yaml:
                        center_x = input_yaml["target_x_pix"]
                        center_y = input_yaml["target_y_pix"]
                    else:
                        # Use image center as fallback
                        center_x, center_y = image.shape[1] // 2, image.shape[0] // 2

                    # Calculate trim size in pixels (assume 1 arcsec/pixel if no scale)
                    try:
                        pixel_scale = float(
                            input_yaml.get("pixel_scale", 1.0)
                        )  # arcsec/pixel
                    except (ValueError, TypeError):
                        pixel_scale = 1.0
                    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
                        pixel_scale = 1.0
                    trim_pixels = int(
                        (trim_image * 60) / pixel_scale
                    )  # Convert arcmin to pixels

                    # Create pixel-based cutout using nan_crop to preserve WCS
                    # (nan_crop promotes non-float dtypes itself).
                    from ..core.functions import nan_crop

                    image, header = nan_crop(
                        image,
                        header,
                        center_x,
                        center_y,
                        trim_pixels,
                        trim_pixels,
                    )
                else:
                    # Use WCS to find pixel center, then nan_crop
                    target_x_px, target_y_px = imageWCS.all_world2pix(
                        input_yaml["target_ra"], input_yaml["target_dec"], 0
                    )
                    trim_pixels = int((trim_image * 60) / pixel_scale)
                    from ..core.functions import nan_crop

                    image, header = nan_crop(
                        image,
                        header,
                        target_x_px,
                        target_y_px,
                        trim_pixels,
                        trim_pixels,
                    )

                safe_fits_write(fpath, image, header)
                logging.info("New image shape after trimming: %s", image.shape)

                # nan_crop pads with NaN (fill_value=np.nan); re-trim before
                # background subtraction.  Keep the cutout's own centre as the
                # target point: numpy 0-based centre is (nx-1)/2, (ny-1)/2.
                center_x = (image.shape[1] - 1) / 2.0
                center_y = (image.shape[0] - 1) / 2.0
                logging.info(
                    "Attempting NaN boundary trimming after %.1f arcmin cutout: center=(%.1f, %.1f)",
                    trim_image,
                    center_x,
                    center_y,
                )
                buffer = input_yaml["preprocessing"].get("nan_trim_buffer", 10)
                image, header, trim_info = _trim_nan_boundaries(
                    image,
                    header,
                    target_x=center_x,
                    target_y=center_y,
                    buffer_pixels=buffer,
                )
                logging.info(
                    "NaN boundary trimming result: trimmed=%s, trim_info=%s",
                    trim_info["trimmed"],
                    trim_info,
                )
                if trim_info["trimmed"]:
                    logging.info(
                        f"Trimmed NaN boundaries after {trim_image} arcmin cutout: {trim_info['original_shape']} -> {trim_info['trimmed_shape']}"
                    )
                    safe_fits_write(fpath, image, header)
                else:
                    logging.warning(
                        "NaN boundary trimming returned trimmed=False - no NaNs removed"
                    )
            except Exception as e:
                logging.warning("Could not trim image: %s; ignoring the operation.", e)

        # =============================================================================
        # Image Recropping (if needed)
        # =============================================================================
        # Exclude uniform edge rows/columns, working on the in-memory
        # image/header from the previous step (no re-open).
        try:
            imageWCS = get_wcs(header)

            center_y, center_x, top_row, bottom_row, left_col, right_col = Templates(
                input_yaml=input_yaml
            ).find_non_uniform_center(image)

            # find_non_uniform_center returns inclusive bounds, so add 1.
            height = bottom_row - top_row + 1
            width = right_col - left_col + 1

            if (height < image.shape[0] - 1) or (width < image.shape[1] - 1):
                logging.log(
                    STATUS,
                    log_step(
                        f"Recrop: {base_filename} (remove uniform edge rows/cols)"
                    ),
                )
                position = (center_x, center_y)  # (x, y) position
                # Use nan_crop to preserve WCS distortion keywords.
                from ..core.functions import nan_crop

                image, header = nan_crop(
                    image, header, center_x, center_y, height, width
                )

                safe_fits_write(fpath, image, header)
                logging.info("New image shape after recropping: %s", image.shape)

            # Use the in-memory image/header (already updated) to refresh YAML
            # dimensions instead of re-opening the FITS file.
            input_yaml["NAXIS1"] = image.shape[1]
            input_yaml["NAXIS2"] = image.shape[0]
        except Exception as e:
            log_exception(e)
            logging.warning("Could not recrop the image; operation ignored.")

        # Refresh WCS and target pixel coordinates after all trimming
        # This ensures catalog lookup uses correct coordinates for trimmed image
        try:
            imageWCS = get_wcs(header)
            if (
                imageWCS is not None
                and hasattr(imageWCS, "celestial")
                and imageWCS.celestial is not None
            ):
                if "target_ra" in input_yaml and "target_dec" in input_yaml:
                    target_ra = float(input_yaml["target_ra"])
                    target_dec = float(input_yaml["target_dec"])
                    target_x_pix, target_y_pix = imageWCS.all_world2pix(
                        target_ra, target_dec, 0
                    )
                    input_yaml["target_x_pix"] = float(target_x_pix)
                    input_yaml["target_y_pix"] = float(target_y_pix)
                    logging.debug(
                        f"Target pixel coordinates refreshed after trimming: "
                        f"({target_x_pix:.1f}, {target_y_pix:.1f}) px"
                    )
        except Exception as wcs_refresh_exc:
            logging.warning(
                "Could not refresh target coordinates after trimming: %s",
                wcs_refresh_exc,
            )

        # =============================================================================
        #   Check if target is in NaN region (chip gap)
        # =============================================================================
        if "target_x_pix" in input_yaml and "target_y_pix" in input_yaml:
            try:
                # `image` is the preprocessed science frame already in memory;
                # re-reading it from disk via get_image(fpath) is redundant.
                check_image = image
                tx = int(round(float(input_yaml["target_x_pix"])))
                ty = int(round(float(input_yaml["target_y_pix"])))

                if 0 <= ty < check_image.shape[0] and 0 <= tx < check_image.shape[1]:
                    if np.isnan(check_image[ty, tx]):
                        logging.error(
                            f"Target pixel ({tx}, {ty}) is NaN (chip gap). "
                            f"Skipping image {os.path.basename(fpath)}."
                        )
                        return
                else:
                    logging.error(
                        f"Target pixel ({tx}, {ty}) is outside image bounds "
                        f"({check_image.shape[1]}, {check_image.shape[0]}). "
                        f"Skipping image {os.path.basename(fpath)}."
                    )
                    return
            except Exception as check_exc:
                logging.warning("Could not check target pixel value: %s", check_exc)

        # Stage-closing summary: what the preprocessing pass produced.
        end_stage(
            "%dx%d px, trim %.1f arcmin, NaN-edge-trim %s",
            image.shape[1],
            image.shape[0],
            float(input_yaml["preprocessing"].get("trim_image", 0) or 0),
            "on" if trim_nan_edges else "off",
        )

        # =============================================================================
        #   Optional: optical distortion correction (SCAMP + SWarp)
        # =============================================================================
        # Removes field distortion (e.g. telescope flexure) before source
        # detection so catalogs, masks and photometry all share the
        # undistorted pixel grid. Requires a header WCS (SCAMP seed) and
        # scamp+swarp executables; any failure keeps the original image.
        if (input_yaml.get("wcs") or {}).get("correct_distortion", False):
            begin_stage("Distortion correction: SCAMP + SWarp")
            try:
                _dc_wcs = get_wcs(header)
                if _dc_wcs is None or not getattr(_dc_wcs, "has_celestial", False):
                    log_result("[SKIP] no usable header WCS (SCAMP needs a WCS seed)")
                else:
                    _idc = run_IDC.ImageDistortionCorrector(input_yaml=input_yaml)
                    _dc_out = _idc.undistort_image(
                        fpath,
                        output_dir=os.path.join(write_dir, "distortion"),
                        resampling_type=(input_yaml.get("wcs") or {}).get(
                            "correct_distortion_resampling_type", "LANCZOS3"
                        ),
                    )
                    if _dc_out:
                        from ..core.functions import (
                            invalidate_fits_cache,
                            update_header_from_wcs,
                        )

                        with fits.open(_dc_out) as _dc_hdul:
                            # Preserve the stored precision - SWarp writes
                            # float64 on some paths and there is no reason
                            # to add a quantization step here.
                            _dc_data = np.asarray(_dc_hdul[0].data, dtype=np.float64)
                            _dc_wcs_new = get_wcs(_dc_hdul[0].header)
                        if _dc_wcs_new is None:
                            log_result(
                                "[SKIP] corrected image has no usable WCS; "
                                "keeping original"
                            )
                        else:
                            # SWarp COPY_KEYWORDS keeps only a small key
                            # list; merge the corrected WCS into the full
                            # header so instrument metadata is preserved.
                            update_header_from_wcs(header, _dc_wcs_new)
                            safe_fits_write(fpath, _dc_data, header)
                            invalidate_fits_cache(fpath)
                            image = _dc_data
                            input_yaml["NAXIS1"] = image.shape[1]
                            input_yaml["NAXIS2"] = image.shape[0]
                            if "target_ra" in input_yaml and "target_dec" in input_yaml:
                                _dtx, _dty = _dc_wcs_new.all_world2pix(
                                    float(input_yaml["target_ra"]),
                                    float(input_yaml["target_dec"]),
                                    0,
                                )
                                input_yaml["target_x_pix"] = float(_dtx)
                                input_yaml["target_y_pix"] = float(_dty)
                            log_result(
                                "[OK] %s resampled onto undistorted grid",
                                base_filename,
                            )
                    else:
                        log_result(
                            "[SKIP] SCAMP/SWarp unavailable or failed; "
                            "keeping original image"
                        )
            except Exception as _dc_exc:
                log_exception(
                    _dc_exc,
                    "Distortion correction failed - continuing with original image",
                )

        # =============================================================================
        #   Run SExtractor
        # =============================================================================
        begin_stage("Source detection and FWHM")
        _fwhm_err = np.nan
        try:
            # Two-pass: the first run's kernel is sized from a guessed FWHM
            # (config default 3.0 or a header keyword), which mismatches on
            # undersampled fields and suppresses faint point sources via
            # DETECT_MINAREA; the second pass re-detects with the measured
            # FWHM when the two disagree materially.
            (
                ImageFWHM,
                FWHMSources,
                scale,
                _sex_wrapper,
            ) = _run_sextractor_two_pass(
                config=input_yaml,
                fpath=fpath,
                crowded=input_yaml.get("photometry", {}).get("crowded_field", False),
            )
            _fwhm_err = getattr(_sex_wrapper, "fwhm_err", np.nan)
        except Exception as e:
            log_exception(e, "SEXtractor failed - trying pythonic source detection")

            image = get_image(fpath)

            _find_fwhm = Find_FWHM(input_yaml=input_yaml)
            ImageFWHM, FWHMSources, scale = _find_fwhm.measure_image(
                image=image,
            )
            _fwhm_err = getattr(_find_fwhm, "fwhm_err", np.nan)

        # Store FWHM uncertainty for downstream modules (calibration, output).
        input_yaml["fwhm_err"] = (
            float(_fwhm_err) if np.isfinite(_fwhm_err) else float("nan")
        )

        # Snapshot the full detected-source table before the FWHM-only
        # NaN-edge filter below: the solver's source count and xylist feed
        # should describe every detection, not the FWHM-isolated subset.
        detections_for_solve = FWHMSources

        # Filter sources near NaN/masked regions to improve FWHM accuracy.
        # A non-finite ImageFWHM makes the 2xFWHM radius meaningless --
        # `> 2*nan` is False everywhere and would silently drop every
        # source -- so skip the cut entirely in that case.
        if FWHMSources is not None and len(FWHMSources) > 0 and np.isfinite(ImageFWHM):
            nan_mask = np.isnan(image)
            if np.any(nan_mask):
                from scipy.ndimage import distance_transform_edt

                # EDT gives the true distance to the nearest NaN pixel in
                # O(N); argwhere+cKDTree allocates an (N_nan, 2) array and
                # an O(N log N) tree for the same answer.
                distmap = distance_transform_edt(~nan_mask)
                source_coords = FWHMSources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                _xi = np.clip(
                    np.rint(source_coords[:, 0]).astype(int), 0, nan_mask.shape[1] - 1
                )
                _yi = np.clip(
                    np.rint(source_coords[:, 1]).astype(int), 0, nan_mask.shape[0] - 1
                )
                min_distances = distmap[_yi, _xi]
                del distmap
                n_before = len(FWHMSources)
                FWHMSources = FWHMSources[min_distances > 2 * ImageFWHM]
                n_excluded = n_before - len(FWHMSources)
                if n_excluded > 0:
                    logging.info(
                        f"Excluded {n_excluded} sources within 2xFWHM of NaN/masked regions for FWHM calculation"
                    )

        # =============================================================================
        # Measuring the background statistics (don't remove it)
        # =============================================================================
        begin_stage("Background: initial pass")

        bg_remover = BackgroundSubtractor(input_yaml)
        result = bg_remover.remove(image, plot=False, fwhm=ImageFWHM)

        # Keep large background products in float32/bool to reduce memory footprint.
        background_surface = np.asarray(result["background"], dtype=np.float32)
        background_rms = np.asarray(result["background_rms"], dtype=np.float32)
        defects_mask = np.asarray(result["defects_mask"], dtype=bool)
        hardware_defects_mask = np.asarray(result["hardware_defects_mask"], dtype=bool)
        maximask_spike_mask = result.get("maximask_spike_mask")
        # Drop the result dict - it holds references to 4-6 full-image arrays
        # (background, rms, defects_mask, hardware_defects_mask, source_mask,
        # subtracted image) that are no longer needed here.  Without this the
        # dict keeps all of them alive until a new `result =` assignment.
        del result

        _seeing_arcsec = (
            float(ImageFWHM) * pixel_scale if np.isfinite(ImageFWHM) else float("nan")
        )
        logging.info("Preliminary FWHM: %.1f pixels", ImageFWHM)
        log_result("Image seeing: %.2f arcsec", _seeing_arcsec)

        # Save the initially measured FWHM for the post-alignment inflation
        # check.  input_yaml["fwhm"] may still hold the config default (e.g.,
        # 3.0) at this point, so we must use the measured value directly.
        _initial_measured_fwhm = float(ImageFWHM) if np.isfinite(ImageFWHM) else None
        # BUG 118: Store pre-alignment source count for post-alignment FWHM
        # inflation check.  When pre-alignment had significantly more sources,
        # require more post-alignment sources to trust an inflated FWHM.
        _pre_align_fwhm_n_sources = len(FWHMSources) if FWHMSources is not None else 0

        # Global undersampled-mode flag for consistent behavior across modules.
        phot_cfg = input_yaml.get("photometry", {}) or {}
        undersampled_thr = float(phot_cfg.get("undersampled_fwhm_threshold", 2.5))
        input_yaml["undersampled_mode"] = bool(
            np.isfinite(ImageFWHM) and float(ImageFWHM) <= undersampled_thr
        )
        # 4-tier sampling regime classification (extends the binary flag).
        from ..core.functions import classify_sampling_regime

        _sampling_regime = classify_sampling_regime(
            float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0, input_yaml
        )
        input_yaml["sampling_regime"] = _sampling_regime
        log_result(
            "Sampling regime %s (FWHM %.2f px; undersampled if <= %.2f px)",
            _sampling_regime,
            float(ImageFWHM),
            undersampled_thr,
        )

        # Only write FWHM to header if it's finite (FITS headers reject NaN)
        if np.isfinite(ImageFWHM):
            header["fwhm"] = ImageFWHM

        # Set WCS profile to "crowded" from initial FWHM/background when crowded_auto is True.
        # Uses source count and density from the same run that produced ImageFWHM/FWHMSources.
        wcs_cfg = input_yaml.get("wcs") or {}
        if wcs_cfg.get("crowded_auto", True):
            profile = str(wcs_cfg.get("profile", "default")).strip().lower()
            if profile in ("auto", "default"):
                n_src = 0
                if FWHMSources is not None and hasattr(FWHMSources, "__len__"):
                    n_src = len(FWHMSources)
                pixel_scale_arcsec = input_yaml.get("pixel_scale") or 0
                if not pixel_scale_arcsec and header.get("CDELT1") is not None:
                    try:
                        pixel_scale_arcsec = abs(float(header["CDELT1"])) * 3600.0
                    except (TypeError, KeyError):
                        pass
                area_sq_arcmin = 0.0
                if pixel_scale_arcsec and pixel_scale_arcsec > 0:
                    ny, nx = image.shape[0], image.shape[1]
                    area_sq_arcmin = (nx * ny) * (pixel_scale_arcsec / 60.0) ** 2
                # Extremely conservative defaults: only the very most crowded
                # images should switch WCS to crowded mode automatically.
                n_min = wcs_cfg.get("crowded_auto_n_sources_min", 1500)
                density_min = wcs_cfg.get("crowded_auto_sources_per_arcmin2_min", 200.0)
                density = (n_src / area_sq_arcmin) if area_sq_arcmin > 0 else 0.0
                is_crowded = n_src >= n_min or (
                    area_sq_arcmin > 0 and density >= density_min
                )
                # Optional: high background RMS (e.g. nebulosity, dense field) can also trigger crowded.
                bg_rms_min = wcs_cfg.get("crowded_auto_background_rms_min")
                if bg_rms_min is not None and background_rms is not None:
                    try:
                        med_rms = float(np.nanmedian(background_rms))
                        if np.isfinite(med_rms) and med_rms >= float(bg_rms_min):
                            is_crowded = True
                    except Exception as e:
                        logging.debug("Failed to check crowded field condition: %s", e)
                if is_crowded:
                    input_yaml.setdefault("wcs", {})["profile"] = "crowded"
                    logging.info(
                        "WCS crowded_auto: using crowded profile (initial FWHM check: %d sources, %.2f per sq arcmin).",
                        n_src,
                        density if area_sq_arcmin > 0 else 0.0,
                    )
                elif profile == "auto":
                    input_yaml.setdefault("wcs", {})["profile"] = "default"

        # =============================================================================
        #          Cosmic Ray Removal
        # =============================================================================
        # Removes cosmic rays from the image if enabled. Skipped if header has
        # CRAY_RMD or CRSTATUS indicating prior cleaning (see default_input.yml).
        cosmic_rays_mask = np.zeros(image.shape, dtype=bool)
        cosmic_rays_defect_mask = np.zeros(image.shape, dtype=bool)
        _cr_protect_positions: list = []
        _cr_status = header.get("CRSTATUS")
        _cr_status = (
            _cr_status[0] if isinstance(_cr_status, tuple) else _cr_status
        ) or ""
        already_cleaned = (
            header.get("CRAY_RMD", False) is not False
            or str(_cr_status).strip().lower() == "success"
        )
        if (
            input_yaml["cosmic_rays"].get("remove_cmrays", False)
            and not already_cleaned
        ):
            logging.log(
                STATUS, log_step(f"Remove cosmic rays / streaks: {base_filename}")
            )
            use_lacosmic = input_yaml["cosmic_rays"].get("use_lacosmic", False)
            _cr_cfg = input_yaml.get("cosmic_rays", {})
            _cr_plot = bool(_cr_cfg.get("cr_plot", False))
            _cr_sigclip = float(_cr_cfg.get("cr_sigclip", 4.5))
            _cr_sigfrac = float(_cr_cfg.get("cr_sigfrac", 0.3))
            _cr_objlim = float(_cr_cfg.get("cr_objlim", 10.0))
            _cr_dilate_factor = float(_cr_cfg.get("cr_dilate_factor", 1.0))
            _cr_dilate_iters = int(_cr_cfg.get("cr_dilate_iterations", 2))
            _cr_defect_margin = float(_cr_cfg.get("cr_defect_margin_px", 2.0))
            # A failed FWHM measurement must not disable CR cleaning:
            # int(ceil(3*nan)) inside remove() would raise and the whole
            # step would abort.  Fall back to the module default.
            _cr_psf_fwhm = float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0
            # Positions that must survive CR cleaning: the target plus any
            # resolved additional targets.  An isolated point source on an
            # undersampled image reads as a CR cluster; flagging it erases
            # flux via median interpolation and seeds the defect mask that
            # nulls it in the difference image.
            if _cr_cfg.get("cr_protect_target", True):
                try:
                    _cr_wcs = (
                        imageWCS
                        if imageWCS is not None
                        else get_wcs(header, silent=True)
                    )
                except Exception as _e:
                    logging.debug(
                        "Could not build WCS for CR target protection: %s",
                        _e,
                    )
                    _cr_wcs = None
                try:
                    _cr_tx = input_yaml.get("target_x_pix")
                    _cr_ty = input_yaml.get("target_y_pix")
                    if _cr_tx is not None and _cr_ty is not None:
                        _cr_protect_positions.append((float(_cr_tx), float(_cr_ty)))
                except (TypeError, ValueError):
                    pass
                if not _cr_protect_positions and _cr_wcs is not None:
                    try:
                        _cr_tx, _cr_ty = _cr_wcs.all_world2pix(
                            float(input_yaml["target_ra"]),
                            float(input_yaml["target_dec"]),
                            0,
                        )
                        if np.isfinite(_cr_tx) and np.isfinite(_cr_ty):
                            _cr_protect_positions.append((float(_cr_tx), float(_cr_ty)))
                    except Exception as _e:
                        logging.debug(
                            "Target-position WCS projection for CR protection failed: %s",
                            _e,
                        )
                if _cr_wcs is not None:
                    for _at in input_yaml.get("_additional_targets_resolved") or []:
                        try:
                            _ax, _ay = _cr_wcs.all_world2pix(
                                float(_at["ra"]), float(_at["dec"]), 0
                            )
                            if np.isfinite(_ax) and np.isfinite(_ay):
                                _cr_protect_positions.append((float(_ax), float(_ay)))
                        except Exception as _e:
                            logging.debug(
                                "Additional-target WCS projection for CR protection failed: %s",
                                _e,
                            )
                            continue
                if not _cr_protect_positions:
                    logging.warning(
                        "cr_protect_target is enabled but no target pixel "
                        "position could be resolved for this image; CR "
                        "protection is inactive - a point-source target can "
                        "still be flagged as a cosmic ray."
                    )
            # Floor: an undersampled source (< ~1.5 px FWHM) still needs a
            # disk that covers its flaggable core.
            _cr_protect_radius_px = max(
                3.0,
                float(_cr_cfg.get("cr_protect_target_radius_fwhm", 2.0)) * _cr_psf_fwhm,
            )
            # On undersampled images, extend protection to detected field
            # stars: a star's >5-sigma core spans only 1-3 px, below the
            # >=4 px connected-region floor of the bright-source mask, so
            # calibrators and ePSF-pool stars could be flagged and
            # median-interpolated without it.  High-S/N sources only - a
            # protected position cannot be cleaned, so shielding the whole
            # faint end would also shield real CRs that masquerade as
            # marginal detections.
            _cr_star_positions: list = []
            _cr_star_radius_px = 0.0
            if (
                _cr_cfg.get("cr_protect_stars", True)
                and input_yaml.get("undersampled_mode")
                and FWHMSources is not None
                and len(FWHMSources) > 0
            ):
                try:
                    _cr_snr_min = float(
                        _cr_cfg.get("cr_protect_stars_min_snr", 10.0)
                    )
                    _cr_star_max = int(
                        _cr_cfg.get("cr_protect_stars_max", 500)
                    )
                    _star_snr = _coalesce_snr(FWHMSources)
                    if _star_snr is not None:
                        _star_ok = np.isfinite(_star_snr) & (
                            _star_snr >= _cr_snr_min
                        )
                        _star_df = FWHMSources[_star_ok]
                        if len(_star_df) > _cr_star_max:
                            _star_df = _star_df.assign(
                                _snr=_star_snr[_star_ok]
                            ).nlargest(_cr_star_max, "_snr")
                        _cr_star_positions = [
                            (float(_sx), float(_sy))
                            for _sx, _sy in zip(
                                _star_df["x_pix"].values,
                                _star_df["y_pix"].values,
                            )
                            if np.isfinite(_sx) and np.isfinite(_sy)
                        ]
                        _cr_star_radius_px = max(
                            2.0,
                            float(
                                _cr_cfg.get(
                                    "cr_protect_stars_radius_fwhm", 1.5
                                )
                            )
                            * _cr_psf_fwhm,
                        )
                        if _cr_star_positions:
                            logging.info(
                                "CR: protecting %d detected stars "
                                "(SNR>=%.0f, radius %.1f px) on "
                                "undersampled image",
                                len(_cr_star_positions),
                                _cr_snr_min,
                                _cr_star_radius_px,
                            )
                except Exception as _cr_star_exc:
                    logging.debug(
                        "CR star protection skipped: %s", _cr_star_exc
                    )
                    _cr_star_positions = []
            image, cosmic_rays_mask, cosmic_rays_defect_mask = RemoveCosmicRays(
                input_yaml=input_yaml,
                fpath=fpath,
                image=image,
                header=header,
                use_lacosmic=use_lacosmic,
                cr_backend=_cr_cfg.get("cr_backend", None),
            ).remove(
                bkg=background_surface,
                bkg_rms=background_rms,
                gain=gain,
                readnoise=readnoise,
                satlevel=saturate,
                psf_fwhm=_cr_psf_fwhm,
                sigclip=_cr_sigclip,
                sigfrac=_cr_sigfrac,
                objlim=_cr_objlim,
                dilate_factor=_cr_dilate_factor,
                dilate_iterations=_cr_dilate_iters,
                defect_margin_px=_cr_defect_margin,
                protect_positions=_cr_protect_positions,
                protect_radius_px=_cr_protect_radius_px,
                protect_stars_positions=_cr_star_positions,
                protect_stars_radius_px=_cr_star_radius_px,
                plot=_cr_plot,
            )
            # A compact flagged blob sitting exactly on a known source is a
            # suspect flag, not a data hole (e.g. a flag just outside the
            # protected disk whose defect margin still reaches the target).
            # Drop it so the defect mask cannot null the target's pixels.
            # Both the compactness extent and the area cap scale with the
            # image FWHM: a mis-flagged source footprint grows with the
            # PSF, while a real elongated defect (column, trail) crossing
            # the position is kept by the extent check.
            if _cr_protect_positions and np.any(cosmic_rays_defect_mask):
                from ..core.functions import drop_mask_components_at_positions

                _cr_rescue_extent = (
                    float(_cr_cfg.get("cr_defect_target_extent_fwhm", 2.5))
                    * _cr_psf_fwhm
                    + _cr_defect_margin
                )
                _cr_rescue_max_area = max(
                    int(_cr_cfg.get("cr_defect_target_component_max_px", 150)),
                    int(np.ceil(np.pi * _cr_rescue_extent**2)),
                )
                cosmic_rays_defect_mask, _dropped_cr = (
                    drop_mask_components_at_positions(
                        cosmic_rays_defect_mask,
                        _cr_protect_positions,
                        max_area_px=_cr_rescue_max_area,
                        max_extent_px=_cr_rescue_extent,
                        reference_image=image,
                    )
                )
                if _dropped_cr:
                    logging.warning(
                        "Dropped %d small CR-defect component(s) covering a "
                        "target position - suspect flag, not a data hole; "
                        "those pixels stay usable for photometry.",
                        len(_dropped_cr),
                    )
            # Persist the CR-cleaned image immediately so the CRAY_RMD header
            # keyword and cleaned data survive a pipeline crash before the
            # next FITS write (which is after the second background pass).
            safe_fits_write(fpath, image, header)
            log_result(
                "[OK] cosmic-ray cleaning masked %d px (%.2f%%)",
                int(cosmic_rays_mask.sum()),
                100.0 * cosmic_rays_mask.sum() / cosmic_rays_mask.size,
            )
        elif input_yaml["cosmic_rays"].get("remove_cmrays", False):
            log_result("[SKIP] cosmic rays already cleaned")

        # =============================================================================
        #          Check for Existing WCS
        # =============================================================================
        begin_stage("WCS: check header and plate solve")

        existingWCS = False
        updated_header = None

        try:
            with SuppressStdout():
                WCSvalues_old = get_wcs(header)
            if WCSvalues_old is None:
                raise ValueError(
                    "get_wcs returned None (missing required WCS keywords)"
                )
            existingWCS = True
            logging.info("Pre-existing WCS found in header")
        except Exception as e:
            log_exception(e, "No pre-existing WCS found")

        with SuppressStdout():
            imageWCS_obj = WCSSolver(
                fpath=fpath,
                image=image,
                header=header,
                default_input=input_yaml,
            )

        # =============================================================================
        #         Attempts WCS redo if requested.
        # =============================================================================
        # An adopted WCS solution is always written back to the FITS file -
        # redo_wcs (or a missing WCS) means the on-disk astrometry is
        # untrusted, so keeping it would leave disk and memory inconsistent.
        wcs_updated = False
        # With redo_wcs=False the header WCS is trusted as-is; the
        # verify_input_wcs gate (decided inside plate_solve) still lets a
        # detected-source vs catalog check veto it and force a solve.
        _verify_input_gate = bool(
            input_yaml["wcs"].get("verify_input_wcs", False)
        ) and existingWCS
        while input_yaml["wcs"].get("redo_wcs", False) or _verify_input_gate:
            allow_fallback_on_fail = bool(
                input_yaml.get("wcs", {}).get(
                    "allow_fallback_to_existing_on_solve_fail", False
                )
            )
            with SuppressStdout():
                try:
                    updated_header = imageWCS_obj.plate_solve(
                        solvefield_exe=input_yaml["wcs"].get("solve_field_exe_loc"),
                        n_detected_sources=(
                            len(detections_for_solve)
                            if detections_for_solve is not None
                            else None
                        ),
                        # x_pix/y_pix detections feed the optional
                        # verify-input-WCS skip gate (wcs.verify_input_wcs).
                        detected_xy=detections_for_solve,
                    )
                except Exception as solve_exc:
                    # A crashing solver must not kill a frame that already
                    # carries usable astrometry; fall back to it.
                    if existingWCS and allow_fallback_on_fail:
                        logging.warning(
                            "Plate solve raised %r; falling back to pre-existing WCS",
                            solve_exc,
                        )
                        from ..core.functions import update_header_from_wcs

                        update_header_from_wcs(header, WCSvalues_old)
                        invalidate_wcs_cache()
                        updated_header = header
                    else:
                        raise
            if updated_header is None or (
                isinstance(updated_header, float) and np.isnan(updated_header)
            ):
                logging.info("Plate solve returned NaN or None")
                if existingWCS and allow_fallback_on_fail:
                    logging.info("Falling back to pre-existing WCS")
                    from ..core.functions import update_header_from_wcs

                    update_header_from_wcs(header, WCSvalues_old)
                    invalidate_wcs_cache()  # WCS keywords changed after fallback
                    break
                else:
                    raise Exception(
                        "WCS solve failed and fallback to existing WCS is disabled."
                    )
            else:
                _new_solve = bool(getattr(imageWCS_obj, "solved_new_wcs", False))
                log_result(
                    "[OK] plate solve adopted new WCS"
                    if _new_solve
                    else "[OK] plate solve kept existing WCS"
                )
                header = updated_header
                safe_fits_write(fpath, image, header)
                invalidate_wcs_cache()  # WCS keywords changed after plate solve
                break
        # A freshly adopted solution counts as updated.
        wcs_updated = wcs_updated or bool(
            getattr(imageWCS_obj, "solved_new_wcs", False)
        )
        # Use current header (solved or original) for rest of pipeline
        imageWCS = get_wcs(header)
        if imageWCS is None and updated_header is not None:
            # Try the solved header object if present.
            try:
                imageWCS = get_wcs(updated_header)
                if imageWCS is not None:
                    header = updated_header
                    safe_fits_write(fpath, image, header)
                    invalidate_wcs_cache()  # WCS keywords changed after recovery
                    logging.info(
                        "Recovered usable WCS from solved header and wrote it to FITS."
                    )
            except Exception:
                imageWCS = None

        if imageWCS is None:
            # Graceful fallback: allow pipeline to continue with a configured pixel scale.
            fallback = input_yaml.get("pixel_scale", None)
            if fallback is None:
                fallback = (input_yaml.get("wcs", {}) or {}).get(
                    "pixel_scale_arcsec", None
                )
            try:
                pixel_scale = float(fallback) if fallback is not None else float("nan")
            except Exception:
                pixel_scale = float("nan")
            if not np.isfinite(pixel_scale) or pixel_scale <= 0:
                logging.error(
                    "Failed to create WCS from header after solve and no valid fallback "
                    "pixel_scale is configured. Missing keywords likely include CRPIX/CRVAL."
                )
                raise Exception("WCS is None after solve - cannot compute pixel scale")
            logging.warning(
                "WCS unavailable after solve (missing CRPIX/CRVAL etc). "
                "Falling back to configured pixel_scale=%.6g arcsec/px; "
                "WCS-dependent features may be degraded.",
                pixel_scale,
            )
            # Optional hard stop: some workflows (transient astrometry,
            # cross-matching, template alignment) cannot produce sound results
            # without a WCS.  Set wcs.require_wcs=true to make this fatal.
            _require_wcs = (
                str((input_yaml.get("wcs", {}) or {}).get("require_wcs", False))
                .strip()
                .lower()
            )
            if _require_wcs in ("1", "true", "yes", "y", "on"):
                raise RuntimeError(
                    "wcs.require_wcs=true but no WCS could be obtained for "
                    f"{fpath}; aborting."
                )
        else:
            xy_pixel_scales = proj_plane_pixel_scales(imageWCS)
            try:
                # astropy may return a Quantity (degrees) or a bare float.
                pixel_scale = float(xy_pixel_scales[0] * 3600.0)
            except (TypeError, ValueError):
                try:
                    from .wcs import _pixel_scales_deg

                    pixel_scale = float(_pixel_scales_deg(imageWCS)[0]) * 3600.0
                except Exception as _e:
                    logging.debug(
                        "Pixel-scale extraction from WCS failed: %s", _e
                    )
                    pixel_scale = float("nan")

        # dx/dy: allowed PSF centroid wander during fitting.  Fall back when
        # the measurement failed -- np.ceil(nan) would store NaN into the
        # config and poison every downstream use.
        _wander_fwhm = float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0
        input_yaml["dx"] = np.ceil(_wander_fwhm)
        input_yaml["dy"] = np.ceil(_wander_fwhm)

        input_yaml["pixel_scale"] = pixel_scale

        # Stage-closing summary for the WCS section.
        _wcs_state = (
            "solved" if wcs_updated else ("existing" if existingWCS else "none")
        )
        if _wcs_state == "none":
            log_result(
                "[SKIP] no WCS; pixel scale %.3f arcsec/px (configured fallback)",
                pixel_scale,
            )
        else:
            end_stage(
                "%s WCS, pixel scale %.3f arcsec/px",
                _wcs_state,
                pixel_scale,
            )

        # =============================================================================
        # WCS Refinement (optional: enable via wcs.refine_after_solve if needed)
        # =============================================================================
        if input_yaml.get("wcs", {}).get("refine_after_solve", False) and wcs_updated:
            logging.warning(
                "wcs.refine_after_solve=True but refine_image is not implemented; "
                "skipping WCS refinement pass."
            )

        # =============================================================================
        # Variable Sources
        # =============================================================================
        imageWCS = get_wcs(header)

        if "variable_sources" in input_yaml:
            variable_sources_lst = input_yaml["variable_sources"]
            variable_sources = pd.DataFrame(
                variable_sources_lst,
                columns=[
                    "RA",
                    "DEC",
                    "OTYPE",
                    "MAIN_ID",
                    "OTYPE_LABEL",
                    "OTYPE_opt",
                    "separation_arcmin",
                    "galdim_majaxis",
                    "galdim_minaxis",
                    "galdim_angle",
                ],
            )
            logging.info(
                f"Loaded {len(variable_sources)} variable sources from input_yaml."
            )
        else:
            variable_sources = pd.DataFrame([])
            logging.info("No variable sources found in input_yaml.")
        if not variable_sources.empty:
            coords = SkyCoord(
                ra=variable_sources["RA"].values * u.deg,
                dec=variable_sources["DEC"].values * u.deg,
                frame="icrs",
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    x_pix, y_pix = imageWCS.world_to_pixel(coords)
            except Exception as exc:
                log_warning_from_exception(
                    logging.getLogger(),
                    "Variable-source WCS transform failed for bulk conversion; "
                    "retrying per source and skipping non-convergent points",
                    exc,
                )
                # Try bulk conversion with quiet=True so WCS returns NaN for
                # non-convergent sources instead of raising (avoids per-source loop).
                ra_arr = variable_sources["RA"].to_numpy(dtype=float)
                dec_arr = variable_sources["DEC"].to_numpy(dtype=float)
                try:
                    xy = imageWCS.all_world2pix(
                        np.column_stack([ra_arr, dec_arr]), 0, quiet=True
                    )
                    x_pix = xy[:, 0].astype(float)
                    y_pix = xy[:, 1].astype(float)
                except Exception as _e:
                    logging.debug(
                        "Bulk variable-source WCS conversion failed "
                        "entirely; marking all positions NaN: %s",
                        _e,
                    )
                    x_pix = np.full(len(variable_sources), np.nan, dtype=float)
                    y_pix = np.full(len(variable_sources), np.nan, dtype=float)
                n_failed = int(
                    np.count_nonzero(~np.isfinite(x_pix) | ~np.isfinite(y_pix))
                )
                if n_failed > 0:
                    logging.warning(
                        "Skipped %d/%d variable sources due to non-convergent WCS distortion inversion.",
                        n_failed,
                        len(variable_sources),
                    )
            height, width = image.shape
            inside_mask = (
                np.isfinite(x_pix)
                & np.isfinite(y_pix)
                & (x_pix >= 0)
                & (x_pix < width)
                & (y_pix >= 0)
                & (y_pix < height)
            )
            variable_sources = variable_sources.loc[inside_mask].copy()
            variable_sources["x_pix"] = x_pix[inside_mask]
            variable_sources["y_pix"] = y_pix[inside_mask]
            if len(variable_sources) == 0:
                logging.info("No variable sources found within image boundaries.")
            else:
                logging.info(
                    f"Variable sources within image boundaries ({len(variable_sources)}):"
                )
        else:
            logging.info(
                "Variable sources DataFrame is empty; no sources to check for image boundaries."
            )

        # =============================================================================
        #          TNS Position Check
        # =============================================================================
        # origin=0 for consistent 0-based indexing (matching numpy arrays)
        target_x_expected, target_y_expected = imageWCS.all_world2pix(
            input_yaml["target_ra"], input_yaml["target_dec"], 0
        )
        logging.info(
            stat_pairs(
                [
                    (
                        "TNS check:",
                        input_yaml.get("target_name_display", "Transient"),
                    ),
                    (
                        "RA/Dec:",
                        f"{input_yaml['target_ra']:.6f}, "
                        f"{input_yaml['target_dec']:.6f}",
                    ),
                    (
                        "Pixel:",
                        f"({target_x_expected:.2f}, {target_y_expected:.2f})",
                    ),
                ]
            )
        )

        # =============================================================================
        # Remove the background
        # =============================================================================
        begin_stage("Background: masked pass (variable sources, SIMBAD)")

        result = bg_remover.remove(
            image,
            header=header,
            plot=True,
            fwhm=ImageFWHM,
            galaxies=variable_sources,
            mask_simbad_galaxies=True,
            # CR-repaired pixels are smooth interpolants with near-zero
            # local scatter - leaving them in the mesh stats biases the
            # local RMS estimate low.
            mask=(
                cosmic_rays_defect_mask
                if cosmic_rays_defect_mask.shape == image.shape
                else None
            ),
        )

        background_surface = np.asarray(result["background"], dtype=np.float32)
        background_rms = np.asarray(result["background_rms"], dtype=np.float32)
        defects_mask = np.asarray(result["defects_mask"], dtype=bool)
        hardware_defects_mask = np.asarray(result["hardware_defects_mask"], dtype=bool)
        maximask_spike_mask = result.get("maximask_spike_mask")
        background_method = str(result.get("background_method", "mesh"))
        background_fallback = bool(result.get("background_fallback"))
        background_sparse_nodes = bool(result.get("background_sparse_nodes"))
        background_residual_sigma = float(
            result.get("background_residual_sigma", np.nan)
        )
        background_residual_ratio = float(
            result.get("background_residual_ratio", np.nan)
        )
        del result

        if background_fallback:
            logging.warning(
                "Background mesh fit failed on this image; a flat global-median "
                "surface was subtracted and the RMS map is a single constant. "
                "Per-pixel error models and detection thresholds on this frame "
                "are approximate - inspect masked fraction and residuals."
            )
        elif background_sparse_nodes:
            logging.warning(
                "Background mesh only succeeded after accepting nodes with up to "
                "98%% masked/clipped pixels (method=%s); treat per-pixel RMS and "
                "residual background structure as degraded on this frame.",
                background_method,
            )
        if np.isfinite(background_residual_ratio) and (
            background_residual_ratio > 1.5 or background_residual_ratio < 0.5
        ):
            logging.warning(
                "Background residual scatter / mesh RMS = %.2f on this frame; "
                "the delivered background_rms is pre-subtraction box scatter, "
                "not a complete residual-noise model.",
                background_residual_ratio,
            )

        # OR the cosmic-ray defect mask (flagged pixels + small margin) into
        # the hardware defects mask so that downstream photometry (aperture,
        # PSF fitting, ePSF build) and the subtraction mask treat interpolated
        # pixels as invalid.  The FWHM-scale dilated cosmic_rays_mask is a
        # source-exclusion halo, not a pixel-invalid mask: it is applied
        # separately via distance checks, and most of its area is real data
        # that must not be nulled in the difference image.
        if cosmic_rays_defect_mask is not None and np.any(cosmic_rays_defect_mask):
            if hardware_defects_mask.shape == cosmic_rays_defect_mask.shape:
                hardware_defects_mask = hardware_defects_mask | cosmic_rays_defect_mask
                logging.info(
                    "Combined cosmic ray defect mask (%d px) into hardware "
                    "defects mask (%d px total masked; exclusion halo %d px).",
                    int(np.sum(cosmic_rays_defect_mask)),
                    int(np.sum(hardware_defects_mask)),
                    int(np.sum(cosmic_rays_mask)),
                )
            else:
                logging.warning(
                    "Cosmic ray defect mask shape %s != hardware defects mask "
                    "shape %s; skipping CR mask propagation to photometry.",
                    cosmic_rays_defect_mask.shape,
                    hardware_defects_mask.shape,
                )

        # Fold a delivered per-pixel depth map (a SWarp-style
        # '<base>.weight.fits' companion of the input image) into the
        # measured sky RMS so every downstream error model - aperture and
        # PSF photometry, limiting magnitudes, the ePSF error array, and
        # the weight map written below - shares one noise field.  The
        # delivered map supplies spatial structure only; the measured RMS
        # keeps the absolute scale (external_weight_to_rms is median-
        # normalised and returns None when no usable companion exists).
        _folded = external_weight_to_rms(
            input_yaml.get("science_extweight"), background_rms, header
        )
        if _folded is not None:
            background_rms = _folded

        # Cache background results for potential reuse after template subtraction
        fpath_before_subtraction = fpath
        # These arrays can be full-frame (many MB). Keep a single shared copy
        # and avoid duplicating them unless we truly need to mutate them.
        background_surface_cached = background_surface
        background_rms_cached = background_rms
        defects_mask_cached = defects_mask
        hardware_defects_mask_cached = hardware_defects_mask

        # Subtract the background surface only; no other flux scaling is applied.
        image -= background_surface

        safe_fits_write(fpath, image, header)
        # Weight-map filename convention: '.weight' inserted before the suffix.
        # External consumers (HOTPANTS -ini, SFFT/ZOGY internals, SExtractor
        # MAP_RMS) read this map as delivered: it is per-pixel scatter of
        # possibly resampled, noise-correlated data - not independent-pixel
        # variance.  The pipeline's own error inflation (empirical noise
        # factor, DIFFAINF) is applied to photometric errors, not to this file.
        base, ext = os.path.splitext(fpath)
        weight_fpath = f"{base}.weight{ext}"
        weight_header = header.copy()
        weight_header["MAPTYPE"] = (
            "RMS",
            "per-pixel sigma (ADU); scatter of possibly correlated data",
        )
        safe_fits_write(weight_fpath, background_rms, weight_header)
        # Stage-closing summary for the masked background pass.
        end_stage(
            "sky %.3e ADU, RMS %.3e ADU (%.1f%% of pixels masked)",
            float(np.nanmedian(background_surface)),
            float(np.nanmedian(background_rms)),
            100.0
            * np.count_nonzero(hardware_defects_mask)
            / hardware_defects_mask.size,
        )
        del background_surface

        # =============================================================================
        # Target Position
        # =============================================================================

        imageWCS = get_wcs(header)
        xy_pixel_scales = proj_plane_pixel_scales(imageWCS)
        pixel_scale = xy_pixel_scales[0] * 3600

        # Target position priority: user coords -> TNS name -> header keys ->
        # image centre; logged once at the end.
        tname = input_yaml.get("target_name") or "Transient"
        section_title = (
            f"Target position ({tname})"
            if (tname and str(tname).strip() != "Transient")
            else "Target position"
        )
        begin_stage(section_title)

        if (input_yaml["target_name"] is None) or (
            input_yaml["target_name"] == "Transient"
        ):
            if input_yaml["target_ra"] is None and input_yaml["target_dec"] is None:
                # Use image center when no target information is provided.
                # Correct numpy 0-based center is (nx-1)/2, (ny-1)/2.
                center_pix = ((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2)
                center = imageWCS.all_pix2world([center_pix[0]], [center_pix[1]], 0)
                target_coords = SkyCoord(
                    center[0][0],
                    center[1][0],
                    unit=(u.deg, u.deg),
                    frame="icrs",
                )
                input_yaml["target_ra"] = target_coords.ra.degree
                input_yaml["target_dec"] = target_coords.dec.degree
                input_yaml["target_x_pix"] = center_pix[0]
                input_yaml["target_y_pix"] = center_pix[1]
                target_x_pix, target_y_pix = center_pix[0], center_pix[1]
            else:
                # User-provided RA/Dec.
                target_ra = input_yaml["target_ra"]
                target_dec = input_yaml["target_dec"]
                target_coords = SkyCoord(
                    target_ra,
                    target_dec,
                    unit=(u.deg, u.deg),
                    frame="icrs",
                )
                target_x_pix, target_y_pix = update_target_pixel_coords(
                    input_yaml, imageWCS, wcs_origin
                )
                if not (
                    (0 <= target_x_pix < image.shape[1])
                    and (0 <= target_y_pix < image.shape[0])
                ):
                    logging.warning(
                        "Target outside image bounds (0,0)-(%d,%d)",
                        image.shape[1],
                        image.shape[0],
                    )
        elif input_yaml["target_name"] is not None:
            try:
                target_ra = input_yaml["target_ra"]
                target_dec = input_yaml["target_dec"]
                target_coords = SkyCoord(
                    target_ra,
                    target_dec,
                    unit=(u.deg, u.deg),
                    frame="icrs",
                )
                target_x_pix, target_y_pix = imageWCS.all_world2pix(
                    target_ra, target_dec, wcs_origin
                )
                input_yaml["target_ra"] = target_ra
                input_yaml["target_dec"] = target_dec
                input_yaml["target_x_pix"] = target_x_pix
                input_yaml["target_y_pix"] = target_y_pix
                if not (
                    (0 <= target_x_pix < image.shape[1])
                    and (0 <= target_y_pix < image.shape[0])
                ):
                    logging.error("Target is OUTSIDE image bounds!")
                    raise Exception(
                        f"Target {input_yaml['target_name_display']} is outside image boundaries "
                        f"at pixel ({target_x_pix:.1f}, {target_y_pix:.1f})"
                    )
            except Exception as e:
                log_exception(
                    e,
                    f"FAILED to determine target position for {input_yaml['target_name_display']}",
                )
                raise Exception(
                    f"{e}\nFailed to converge on target position!\n"
                    f"Are you sure {input_yaml['target_name_display']} is in this image?"
                )
        else:
            try:
                if "RA" not in header or "DEC" not in header:
                    raise KeyError("RA/DEC not found in header")
                target_coords = SkyCoord(
                    header["RA"],
                    header["DEC"],
                    unit=(u.deg, u.deg),
                    frame="icrs",
                )
                input_yaml["target_ra"] = target_coords.ra.degree
                input_yaml["target_dec"] = target_coords.dec.degree
                target_x_pix, target_y_pix = update_target_pixel_coords(
                    input_yaml, imageWCS, wcs_origin
                )
            except Exception as e:
                logging.error("FAILED to get coordinates from FITS header: %s", e)
                logging.exception("NO RA/DEC keywords found")
                raise

        # Structured summary: easier to scan than a single long line.
        nx, ny = image.shape[1], image.shape[0]
        ra = input_yaml["target_ra"]
        dec = input_yaml["target_dec"]
        x = input_yaml["target_x_pix"]
        y = input_yaml["target_y_pix"]
        in_bounds = (0 <= x < nx) and (0 <= y < ny)
        target_label = str(
            input_yaml.get(
                "target_name_display",
                input_yaml.get("target_name", "Transient"),
            )
        )
        x_center = 0.5 * (nx - 1)
        y_center = 0.5 * (ny - 1)
        dx_center = float(x - x_center)
        dy_center = float(y - y_center)
        border_margin_px = float(min(x, y, (nx - 1) - x, (ny - 1) - y))
        logging.info(
            stat_pairs(
                [
                    ("Target:", target_label),
                    ("Sky:", f"RA {ra:.6f}, Dec {dec:.6f}"),
                    ("Pixel:", f"({x:.2f}, {y:.2f})"),
                    ("Image:", f"{nx}x{ny} px"),
                    ("Offset:", f"dx={dx_center:+.2f}, dy={dy_center:+.2f} px"),
                    (
                        "Bounds:",
                        f"{'within bounds' if in_bounds else 'OUTSIDE bounds'}"
                        f" (margin {border_margin_px:.2f} px)",
                    ),
                ]
            )
        )
        end_stage(
            "target at (%.2f, %.2f) px, %s",
            x,
            y,
            "within bounds" if in_bounds else "OUTSIDE bounds",
        )

        # =============================================================================
        # Source Masking
        # =============================================================================
        # Ensure target pixel coordinates are consistent with the final WCS.
        target_x_pix, target_y_pix = update_target_pixel_coords(
            input_yaml, imageWCS, wcs_origin
        )
        input_yaml["target_x_pix"] = target_x_pix
        input_yaml["target_y_pix"] = target_y_pix

        # =============================================================================
        # Template Subtraction
        # =============================================================================
        template_functions = Templates(input_yaml)

        templateFpath = None
        template_weight_path = None
        template_available = False
        science_path_original = fpath
        scienceFpath_cutout = fpath
        if (
            input_yaml["template_subtraction"].get("do_subtraction", False)
            and not prepare_template
        ):
            begin_stage("Template: locate, align, and match")
            _sub_method_cfg = (
                str(
                    input_yaml["template_subtraction"].get("method", "sfft")
                    or "sfft"
                )
                .strip()
                .lower()
            )
            if _sub_method_cfg == "lutra":
                # LUTRA consumes the <band>_template folder directly as a
                # set of undersampled reference frames sharing the science
                # grid modulo sub-pixel shifts.  No staging, no alignment:
                # resampling a frame would erase the dither information
                # the method is built on, so fpath stays the original
                # science image.
                try:
                    template_set = template_functions.get_template_set()
                    if not template_set:
                        # An empty band folder is not fatal for LUTRA when
                        # lutra_reference_dir is configured: subtract()
                        # discovers same-band frames there.  Only then is
                        # the stage skipped here.
                        _ref_dir = input_yaml["template_subtraction"].get(
                            "lutra_reference_dir"
                        )
                        if not _ref_dir:
                            raise Exception("Template file not found")
                        templateFpath = None
                        logging.info(
                            "LUTRA: no frames in the band template folder; "
                            "references will be discovered under %s",
                            _ref_dir,
                        )
                    else:
                        templateFpath = template_set[0]
                    template_available = True
                except Exception as e:
                    logging.warning("Template acquisition failed: %s", e)
                    template_available = False
                    input_yaml["template_subtraction"]["do_subtraction"] = False
            else:
                try:
                    templateFpath = template_functions.get_template()
                    if templateFpath is None:
                        template_available = False
                        raise Exception("Template file not found")
                    try:
                        templateDir = os.path.dirname(templateFpath)
                    except Exception:
                        raise Exception("Failed to copy template PSF")

                    # Stage the template next to the science file.
                    dest_dir = os.path.dirname(fpath)
                    dest_path = os.path.join(dest_dir, os.path.basename(templateFpath))

                    if os.path.exists(dest_path):
                        os.remove(dest_path)
                    shutil.copyfile(templateFpath, dest_path)

                    if not os.path.exists(dest_path):
                        raise FileNotFoundError(
                            f"Failed to copy template to {dest_path}"
                        )

                    # Handle the weight map (same '.weight' filename
                    # convention).  It lives next to the ORIGINAL template,
                    # so derive the name before templateFpath is repointed
                    # at the staged copy.
                    base, ext = os.path.splitext(templateFpath)
                    src_weight_path = f"{base}.weight{ext}"

                    templateFpath = dest_path

                    if os.path.exists(src_weight_path):
                        dest_weight_path = os.path.join(
                            dest_dir, os.path.basename(src_weight_path)
                        )

                        if os.path.abspath(src_weight_path) != os.path.abspath(
                            dest_weight_path
                        ):
                            if os.path.exists(dest_weight_path):
                                os.remove(dest_weight_path)
                            shutil.copyfile(src_weight_path, dest_weight_path)

                            if not os.path.exists(dest_weight_path):
                                raise FileNotFoundError(
                                    f"Failed to copy weight map to {dest_weight_path}"
                                )
                        template_weight_path = dest_weight_path

                    if not templateFpath:
                        input_yaml["template_subtraction"]["do_subtraction"] = False
                        template_available = False
                        logging.log(
                            STATUS, log_step("No template images - skip subtraction")
                        )
                    else:
                        align_result = template_functions.align(
                            scienceFpath=fpath,
                            templateFpath=templateFpath,
                            method=input_yaml["template_subtraction"][
                                "alignment_method"
                            ],
                        )
                        _aligned_sci_path = getattr(align_result, "science_path", None)
                        _aligned_tpl_path = getattr(align_result, "template_path", None)
                        if not _aligned_sci_path or not _aligned_tpl_path:
                            raise RuntimeError(
                                "Template alignment failed: %s"
                                % getattr(align_result, "message", "no output")
                            )
                        # Only repoint fpath/templateFpath after the result is
                        # verified - a failed alignment must leave fpath on the
                        # original science image so the run can continue with
                        # subtraction disabled.
                        fpath = _aligned_sci_path
                        templateFpath = _aligned_tpl_path
                        template_available = True

                        # The template weight map was staged pre-alignment and
                        # is still on the template's native grid; resample it
                        # to the aligned grid and convert the delivered
                        # inverse-variance weight to an RMS map scaled by the
                        # aligned template's own noise.  Failure leaves
                        # template_weight_path unchanged - _validate_noise_map
                        # then drops any mismatched map as before.
                        if template_weight_path is not None and os.path.isfile(
                            template_weight_path
                        ):
                            try:
                                _atpl_img, _atpl_hdr = get_image_and_header(
                                    templateFpath
                                )
                                # Biweight, not MAD: SWarp coadds are often
                                # quantized by compression and MAD staircases
                                # to a biased scale on them.
                                _tpl_sigma = float(biweight_sky_sigma(_atpl_img))
                                _tw = None
                                if np.isfinite(_tpl_sigma) and _tpl_sigma > 0:
                                    _tw = external_weight_to_rms(
                                        template_weight_path,
                                        np.full(
                                            _atpl_img.shape,
                                            _tpl_sigma,
                                            dtype=np.float32,
                                        ),
                                        _atpl_hdr,
                                    )
                                if _tw is not None:
                                    _tb, _te = os.path.splitext(templateFpath)
                                    _tw_path = f"{_tb}.weight{_te}"
                                    _tw_hdr = _atpl_hdr.copy()
                                    _tw_hdr["MAPTYPE"] = (
                                        "RMS",
                                        "RMS sigma map (ADU)",
                                    )
                                    safe_fits_write(_tw_path, _tw, _tw_hdr)
                                    template_weight_path = _tw_path
                                    logging.info(
                                        "Template weight map resampled to "
                                        "aligned grid: %s",
                                        os.path.basename(_tw_path),
                                    )
                            except Exception as _wt_e:
                                logging.warning(
                                    "Template weight map could not be "
                                    "resampled to the aligned grid: %s",
                                    _wt_e,
                                )

                        if getattr(align_result, "quality", "pass") != "pass":
                            logging.warning(
                                "Template alignment quality=%s (%s); "
                                "subtraction proceeds but the difference "
                                "image is marked alignment-degraded.",
                                align_result.quality,
                                align_result.message or "no details",
                            )

                        # Diagnostic plot: source alignment after template alignment
                        try:
                            makePlots = Plot(input_yaml=input_yaml)
                            makePlots.plot_alignment_offset(
                                sci_fpath=fpath,
                                template_fpath=templateFpath,
                            )
                        except Exception as exc:
                            logging.warning("Alignment offset plot failed: %s", exc)

                        # BUG 107: Measure template FWHM if header value is stale.
                        # Pre-built templates (e.g., gp_template.fits) often have
                        # FWHM=3.0 (the config default) in their header, not the
                        # actual measured value.  This causes SFFT kernel sizing
                        # to use the wrong FWHM, producing kernels that are too
                        # small for the actual PSF.  After alignment (which may
                        # resample the template), measure the FWHM if the header
                        # value matches the config default.
                        #
                        # Also re-measure after SWarp resampling (scamp_swarp),
                        # because SWarp's LANCZOS3 interpolation combined with
                        # SCAMP's PV distortion correction can broaden the PSF
                        # significantly (e.g., 7.92 -> 10.65 px).  Using the
                        # pre-resampling FWHM for kernel sizing causes incorrect
                        # kernel sizing and flux scaling mismatches (dipoles).
                        try:
                            _tmpl_hdr = fits.getheader(templateFpath)
                            _tmpl_fwhm_hdr = float(
                                _tmpl_hdr.get("FWHM", _tmpl_hdr.get("fwhm", 0.0))
                            )
                            _config_fwhm_default = float(input_yaml.get("fwhm", 3.0))
                            _fwhm_stale = (
                                abs(_tmpl_fwhm_hdr - _config_fwhm_default) < 0.01
                            )
                            _am = str(
                                input_yaml.get("template_subtraction", {}).get(
                                    "alignment_method", ""
                                )
                            ).lower()
                            # Re-measure whenever the template was actually
                            # resampled.  ALIGMETH records the method that
                            # really ran (the configured method may differ
                            # after a cascade fallback); any resampling can
                            # broaden or distort the PSF, not only SWarp.
                            _am_used = (
                                str(_tmpl_hdr.get("ALIGMETH", "")).strip().lower()
                            )
                            _was_swarp = (_am_used not in ("", "none")) or _am in (
                                "swarp",
                                "scamp_swarp",
                            )
                            if _fwhm_stale or _was_swarp:
                                _tmpl_img = get_image(templateFpath)
                                _tmpl_fwhm_measured, _, _ = Find_FWHM(
                                    input_yaml=input_yaml
                                ).measure_image(image=_tmpl_img)
                                if (
                                    np.isfinite(_tmpl_fwhm_measured)
                                    and _tmpl_fwhm_measured > 0
                                ):
                                    _old_fwhm = _tmpl_fwhm_hdr
                                    _tmpl_hdr["FWHM"] = float(_tmpl_fwhm_measured)
                                    safe_fits_write(templateFpath, _tmpl_img, _tmpl_hdr)
                                    logging.info(
                                        "Template FWHM measured after alignment: "
                                        "%.2f px (header had %.2f px, %s).",
                                        float(_tmpl_fwhm_measured),
                                        float(_old_fwhm),
                                        (
                                            "stale default"
                                            if _fwhm_stale
                                            else "post-%s resampling"
                                            % (_am_used or _am)
                                        ),
                                    )
                                    del _tmpl_img
                        except Exception as e:
                            logging.debug("Template FWHM re-measurement failed: %s", e)

                except Exception as e:
                    log_exception(e, "Template alignment failed")
                    template_available = False
                    input_yaml["template_subtraction"]["do_subtraction"] = False

        # =============================================================================
        # Source Masking
        # =============================================================================
        # Ensure target pixel coordinates are consistent with the final WCS.

        # Reload in case template alignment overwrote fpath (single open for both).
        image, header = get_image_and_header(fpath)

        # Convert SWarp-padded zeros to NaN in the science image.
        # In common_grid mode, both science and template are SWarp-resampled
        # and can have zero-padded uncovered regions. Converting before
        # background subtraction ensures the background estimator and all
        # downstream code handle them correctly.
        if fpath != science_path_original:
            _n_sci_zeros = int(np.count_nonzero(image == 0))
            if _n_sci_zeros > 0:
                image = image.astype(np.float32, copy=True)
                image[image == 0] = np.nan
                logging.info(
                    f"Converted {_n_sci_zeros} zero-padded pixels in aligned "
                    f"science image to NaN ({_n_sci_zeros / image.size * 100:.1f}%)"
                )
                safe_fits_write(fpath, image, header)

        imageWCS = get_wcs(header)

        target_x_pix, target_y_pix = update_target_pixel_coords(
            input_yaml, imageWCS, wcs_origin
        )
        input_yaml["target_x_pix"] = target_x_pix
        input_yaml["target_y_pix"] = target_y_pix

        # =============================================================================
        # Get background statistics after subtraction
        # =============================================================================
        begin_stage("Calibration stage: image, background, and weight")

        # Reuse cached background results if fpath hasn't changed
        if fpath == fpath_before_subtraction:
            background_surface = background_surface_cached
            background_rms = background_rms_cached
            defects_mask = defects_mask_cached
            hardware_defects_mask = hardware_defects_mask_cached
            logging.info("Reusing cached background results (fpath unchanged)")
        else:
            result = bg_remover.remove(
                image,
                header=header,
                plot=False,
                fwhm=ImageFWHM,
                galaxies=variable_sources,
                mask_simbad_galaxies=True,
                # CR-repaired pixels carry near-zero local scatter - keep
                # them out of the mesh stats (see the main pass above).
                mask=(
                    cosmic_rays_defect_mask
                    if cosmic_rays_defect_mask.shape == image.shape
                    else None
                ),
            )

            background_surface = np.asarray(result["background"], dtype=np.float32)
            background_rms = np.asarray(result["background_rms"], dtype=np.float32)
            defects_mask = np.asarray(result["defects_mask"], dtype=bool)
            hardware_defects_mask = np.asarray(
                result["hardware_defects_mask"], dtype=bool
            )
            maximask_spike_mask = result.get("maximask_spike_mask")
            background_method = str(result.get("background_method", background_method))
            background_fallback = bool(result.get("background_fallback"))
            background_sparse_nodes = bool(result.get("background_sparse_nodes"))
            background_residual_sigma = float(
                result.get("background_residual_sigma", np.nan)
            )
            background_residual_ratio = float(
                result.get("background_residual_ratio", np.nan)
            )
            if background_fallback:
                logging.warning(
                    "Background mesh fit failed on the resampled image; "
                    "flat global-median fallback applied."
                )
            del result

            # Re-apply cosmic ray defect mask to the new hardware defects
            # mask.  The dilated exclusion halo stays in cosmic_rays_mask.
            if cosmic_rays_defect_mask is not None and np.any(cosmic_rays_defect_mask):
                if hardware_defects_mask.shape == cosmic_rays_defect_mask.shape:
                    hardware_defects_mask = (
                        hardware_defects_mask | cosmic_rays_defect_mask
                    )

            # The image may have been resampled since the first pass;
            # refold the delivered weight map onto the current grid
            # (external_weight_to_rms reprojects it as needed).  The
            # cached path above already holds the folded map.
            _folded = external_weight_to_rms(
                input_yaml.get("science_extweight"), background_rms, header
            )
            if _folded is not None:
                background_rms = _folded

        # Weight-map filename convention: '.weight' inserted before the suffix.
        # Same caveat as the earlier write: per-pixel scatter of possibly
        # correlated data, delivered raw to external consumers.
        base, ext = os.path.splitext(fpath)
        weight_fpath = f"{base}.weight{ext}"
        weight_header = header.copy()
        weight_header["MAPTYPE"] = (
            "RMS",
            "per-pixel sigma (ADU); scatter of possibly correlated data",
        )
        safe_fits_write(weight_fpath, background_rms, weight_header)
        # Stage-closing summary for the calibration stage.
        end_stage(
            "sky %.3e ADU, RMS %.3e ADU; weight map %s",
            float(np.nanmedian(background_surface)),
            float(np.nanmedian(background_rms)),
            os.path.basename(weight_fpath),
        )

        # =============================================================================
        #     Get a Reference catalog
        # =============================================================================
        begin_stage("Reference photometric catalog")
        Calibrate_Catalog = Catalog(input_yaml=input_yaml)

        selected_catalog_name = Calibrate_Catalog._require_catalog_selected(
            input_yaml["catalog"].get("use_catalog")
        )

        # Report the photometric system of the calibrating magnitudes so
        # the printout and output.csv agree on abmag/vegamag provenance.
        _ref_cat_label = (
            "combined"
            if input_yaml["catalog"].get("build_catalog", False)
            else str(selected_catalog_name or "")
        )
        _ref_magsys = catalog_magsys(_ref_cat_label, input_yaml.get("imageFilter"))
        log_result(
            "Using %s catalog%s",
            _ref_cat_label,
            f" ({_ref_magsys})" if _ref_magsys != "unknown" else "",
        )

        # The catalog cone must cover the detector footprint, not just a
        # fixed patch around the target - corner regions need calibrators
        # too, and a narrow field should not pay for the default-wide cone.
        # The driver may have set per-catalog query regions
        # (catalog_query_regions: footprint-bounds-centred box + cone per
        # catalog) or the scalar catalog_query_radius_arcmin from the
        # footprint union; otherwise size it from this image's WCS, or its
        # pixel scale when the image carries no WCS.
        # The query bounds honor the same region_min/max_arcmin config
        # the driver applies when it sizes footprint regions, so a tuned
        # bound is not silently re-clamped here.
        _cat_cfg_rb = input_yaml.get("catalog", {}) or {}
        try:
            _cat_rmin = float(_cat_cfg_rb.get("region_min_arcmin", 2.0))
        except (TypeError, ValueError):
            _cat_rmin = 2.0
        try:
            _cat_rmax = float(_cat_cfg_rb.get("region_max_arcmin", 60.0))
        except (TypeError, ValueError):
            _cat_rmax = 60.0
        if not (np.isfinite(_cat_rmin) and _cat_rmin > 0):
            _cat_rmin = 2.0
        if not (np.isfinite(_cat_rmax) and _cat_rmax >= _cat_rmin):
            _cat_rmax = 60.0

        _cat_radius_arcmin = input_yaml.get("catalog", {}).get(
            "catalog_query_radius_arcmin"
        )
        if _cat_radius_arcmin is None:
            _cat_radius_arcmin = _catalog_cone_radius_arcmin(
                [
                    {
                        "wcs": imageWCS,
                        "shape": getattr(image, "shape", None),
                        "pixscale": input_yaml.get("pixel_scale"),
                    }
                ],
                target_coords,
                default_arcmin=10.0,
            )
        else:
            try:
                _cat_radius_arcmin = float(_cat_radius_arcmin)
            except (TypeError, ValueError):
                _cat_radius_arcmin = np.nan
            if not np.isfinite(_cat_radius_arcmin):
                _cat_radius_arcmin = 10.0
            else:
                _cat_radius_arcmin = min(max(_cat_radius_arcmin, _cat_rmin), _cat_rmax)

        # Per-catalog query region persisted by the driver; the selected
        # catalog's name is normalized so "panstarrs"/"pan_starrs" aliases
        # resolve to the same entry.  "default" covers catalogs not listed.
        _cat_regions = input_yaml.get("catalog", {}).get("catalog_query_regions") or {}
        _cat_region = None
        if isinstance(_cat_regions, dict) and _cat_regions:
            _sel_key = Catalog._normalize_catalog_name(str(selected_catalog_name or ""))
            _cat_region = _cat_regions.get(_sel_key) or _cat_regions.get("default")
            if isinstance(_cat_region, dict):
                try:
                    _rr = float(_cat_region.get("radius_arcmin"))
                    if np.isfinite(_rr) and _rr > 0:
                        _cat_radius_arcmin = min(max(_rr, _cat_rmin), _cat_rmax)
                except (TypeError, ValueError):
                    pass
            else:
                _cat_region = None

        if input_yaml["catalog"].get("build_catalog", False):
            unCatalogSources = Calibrate_Catalog.build_complete_catalog(
                target_coords=target_coords,
                catalog_list=["refcat", "sdss", "pan_starrs", "apass", "2mass"],
                max_separation=5,
                radius=_cat_radius_arcmin,
                regions=_cat_regions,
            )
        else:
            unCatalogSources = Calibrate_Catalog.download(
                target_coords=target_coords,
                target_name=input_yaml["target_name"],
                catalogName=selected_catalog_name,
                catalog_custom_fpath=input_yaml["catalog"].get(
                    "catalog_custom_fpath", None
                ),
                radius=_cat_radius_arcmin,
                region=_cat_region,
            )

        #  Clean Catalog
        width = image.shape[1]
        height = image.shape[0]
        border = 11

        # Recalculate catalog pixel coordinates using post-alignment WCS
        # The catalog was downloaded before alignment, so its pixel coordinates
        # are based on the pre-alignment WCS. After SCAMP+SWarp alignment,
        # the image is resampled and the WCS changes, so we must recalculate.
        if "RA" in unCatalogSources.columns and "DEC" in unCatalogSources.columns:
            try:
                logging.info(
                    "Projecting %d catalog positions to pixels via image WCS...",
                    len(unCatalogSources),
                )
                coords = SkyCoord(
                    ra=unCatalogSources["RA"].values * u.deg,
                    dec=unCatalogSources["DEC"].values * u.deg,
                    frame="icrs",
                )
                x_pix, y_pix = imageWCS.world_to_pixel(coords)
                unCatalogSources["x_pix"] = np.asarray(x_pix, dtype=float).ravel()
                unCatalogSources["y_pix"] = np.asarray(y_pix, dtype=float).ravel()
                logging.info(
                    "Recalculated catalog pixel coordinates using post-alignment WCS"
                )
            except Exception as e:
                logging.warning("Failed to recatalog pixel coordinates: %s", e)

        logging.info(
            "Cleaning %s catalog (%d rows): quality cuts, cross-match, field limits...",
            str(selected_catalog_name).upper(),
            len(unCatalogSources),
        )
        CatalogSources = Calibrate_Catalog.clean(
            selectedCatalog=unCatalogSources,
            image_wcs=imageWCS,
            catalogName=selected_catalog_name,
            get_local_sources=False,
            border=border,
        )
        logging.info(
            "Catalog cleaning done: %d sequence sources retained.",
            len(CatalogSources) if CatalogSources is not None else 0,
        )
        # Deduplicate immediately after cleaning to prevent duplicates from propagating
        if CatalogSources is not None and len(CatalogSources) > 0:
            n_pre = len(CatalogSources)
            CatalogSources = _remove_catalog_duplicates(
                CatalogSources, method="astropy", sep_threshold=0.1
            )
            n_post = len(CatalogSources)
            if n_post < n_pre:
                logging.info(
                    "Removed %s duplicates from cleaned catalog", n_pre - n_post
                )
        if CatalogSources is None or len(CatalogSources) == 0:
            logging.warning(
                "Catalog '%s' yielded no usable sources for band %s: every "
                "row was dropped during cleaning (often an all-NaN band "
                "column in a stale cache, or a band the catalog does not "
                "cover). Skipping catalog-based calibration for this image.",
                str(selected_catalog_name).upper(),
                imageFilter,
            )
            if not input_yaml.get("validate_fits_headers_non_interactive", False):
                try:
                    print(
                        f"No catalog sources for band {imageFilter} "
                        f"from '{selected_catalog_name}'. Continue "
                        "without catalog calibration? [Y/n]: ",
                        file=sys.stderr,
                        end="",
                        flush=True,
                    )
                    _resp = input().strip().lower()
                except (EOFError, OSError):
                    _resp = ""
                if _resp in ("n", "no"):
                    raise RuntimeError(
                        f"Aborted: catalog '{selected_catalog_name}' has no "
                        f"usable {imageFilter} sources."
                    )
            CatalogSources = None
        else:
            if ("x_pix" not in CatalogSources.columns) or (
                "y_pix" not in CatalogSources.columns
            ):
                logging.warning(
                    "Catalog sources missing x_pix/y_pix after cleaning; skipping catalog border filter."
                )
                CatalogSources = None
            else:
                mask_x = (CatalogSources["x_pix"].values >= border) & (
                    CatalogSources["x_pix"].values < width - border
                )
                mask_y = (CatalogSources["y_pix"].values >= border) & (
                    CatalogSources["y_pix"].values < height - border
                )
                mask = (mask_x) & (mask_y)
                n_before = len(CatalogSources)
                CatalogSources_filtered = CatalogSources[mask]
                n_after = len(CatalogSources_filtered)
                removed_fraction = (
                    (n_before - n_after) / n_before if n_before > 0 else 0
                )

                if n_after < n_before:
                    logging.info(
                        f"Border filtering: removed {n_before - n_after} sources outside border, {n_after} sources remaining"
                    )

                # Skip border filtering if it removes more than 50% of sources
                # This can happen when WCS alignment changes the image geometry significantly
                if removed_fraction > 0.5:
                    logging.warning(
                        f"Border filtering removed {removed_fraction * 100:.1f}% of sources; skipping border filter to preserve catalog sources"
                    )
                    CatalogSources = CatalogSources  # Keep original unfiltered catalog
                elif n_after == 0:
                    logging.warning(
                        f"All catalog sources removed by border filter (border={border}, image={width}x{height}); skipping border filter"
                    )
                    CatalogSources = CatalogSources  # Keep original unfiltered catalog
                else:
                    CatalogSources = CatalogSources_filtered
                    n_pre_dedup = len(CatalogSources)
                    CatalogSources = _remove_catalog_duplicates(CatalogSources)
                    n_post_dedup = len(CatalogSources)
                    if n_post_dedup < n_pre_dedup:
                        logging.info(
                            "Catalog de-duplication: dropped %d duplicate entries (%d -> %d).",
                            int(n_pre_dedup - n_post_dedup),
                            int(n_pre_dedup),
                            int(n_post_dedup),
                        )

            # Snapshot the cleaned in-frame catalog for sparse-field prior
            # supplementation.  The ZP cleaning below keeps only the few best
            # calibrators, but every catalogued star is a candidate kernel
            # prior: a prior position needs astrometry, not photometry.
            CatalogPriorsPool = (
                CatalogSources.copy() if CatalogSources is not None else None
            )

        end_stage(
            "%d catalog sources in field",
            0 if CatalogSources is None else len(CatalogSources),
        )

        # =============================================================================
        # Run source detection on final calibrated image
        # =============================================================================
        begin_stage("Source detection on calibrated image")

        _pre_remeasure_fwhm = (
            _initial_measured_fwhm  # use measured FWHM, not config default
        )
        try:
            sex_crowded = input_yaml.get("photometry", {}).get("crowded_field", False)
            (
                ImageFWHM,
                FWHMSources,
                scale,
                _sex_wrapper_2,
            ) = _run_sextractor_two_pass(
                config=input_yaml,
                fpath=fpath,
                pixel_scale=pixel_scale,
                masked_sources=variable_sources,
                weight_path=weight_fpath,
                crowded=sex_crowded,
            )
            _fwhm_err = getattr(_sex_wrapper_2, "fwhm_err", _fwhm_err)
            input_yaml["fwhm_err"] = (
                float(_fwhm_err) if np.isfinite(_fwhm_err) else float("nan")
            )
        except Exception as e:
            log_exception(e, "Issue with SExtractor")

            _find_fwhm_2 = Find_FWHM(input_yaml=input_yaml)
            # Exclude pixel defects only: masking detected-source footprints
            # here would prevent the fallback finder from re-detecting real
            # sources and starve the FWHM sample.
            ImageFWHM, FWHMSources, scale = _find_fwhm_2.measure_image(
                image=image,
                mask=hardware_defects_mask,
            )
            _fwhm_err = getattr(_find_fwhm_2, "fwhm_err", _fwhm_err)
            input_yaml["fwhm_err"] = (
                float(_fwhm_err) if np.isfinite(_fwhm_err) else float("nan")
            )

        input_yaml["fwhm"] = ImageFWHM
        # Measured science-frame seeing FWHM (pixels); same quantity as output `image_fwhm`.
        input_yaml["science_fwhm"] = (
            float(ImageFWHM) if np.isfinite(ImageFWHM) else None
        )
        input_yaml["scale"] = scale
        phot_cfg = input_yaml.get("photometry", {}) or {}
        undersampled_thr = float(phot_cfg.get("undersampled_fwhm_threshold", 2.5))
        input_yaml["undersampled_mode"] = bool(
            np.isfinite(ImageFWHM) and float(ImageFWHM) <= undersampled_thr
        )
        # Update 4-tier sampling regime after post-alignment FWHM re-measurement.
        input_yaml["sampling_regime"] = classify_sampling_regime(
            float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0, input_yaml
        )
        if input_yaml["sampling_regime"] == "oversampled":
            logging.warning(
                "Oversampled regime (FWHM=%.2f px > 5 px): SNR is inefficient. "
                "Consider 2x2 binning if read noise permits. Using larger apertures.",
                float(ImageFWHM),
            )

        # Preserve the initial FWHM if the post-alignment re-measurement is
        # inflated.  The initial "Source detection and FWHM" step (above)
        # runs on the original image with ~20-30 point sources and produces a
        # reliable FWHM (e.g., 7.35 px).  This post-alignment re-run on the
        # aligned image often finds far fewer sources (9-12) due to resampling
        # and masking changes, and galaxy contamination can inflate the FWHM.
        # Using the inflated value causes SFFT to select the wrong kernel size.
        #
        # However, the initial measurement can also be biased low when many
        # faint sources have truncated profiles (SExtractor underestimates
        # FWHM_IMAGE at low S/N).  When the post-alignment measurement has
        # sufficient sources (>=20), it is more reliable because the image has
        # been resampled and the source detection is more stable.  In that
        # case, use the larger FWHM - an overestimate is safe (slightly larger
        # kernel), but an underestimate is dangerous (wrong sharpening/
        # broadening direction, flux scaling mismatch, dipoles).
        _post_align_n_sources = len(FWHMSources) if FWHMSources is not None else 0
        _align_method = str(
            input_yaml.get("template_subtraction", {}).get("alignment_method", "")
        ).lower()
        _was_swarp_resampled = _align_method in ("swarp", "scamp_swarp", "spalipy")
        _fwhm_inflation_factor = float(
            phot_cfg.get("fwhm_inflation_max_factor", 1.5) or 1.5
        )
        if (
            _pre_remeasure_fwhm is not None
            and np.isfinite(_pre_remeasure_fwhm)
            and np.isfinite(ImageFWHM)
            and float(ImageFWHM) > 1.5 * float(_pre_remeasure_fwhm)
        ):
            _inflation_ratio = float(ImageFWHM) / float(_pre_remeasure_fwhm)
            _pre_align_n_sources = _pre_align_fwhm_n_sources

            # With very few post-alignment sources (< 10), the FWHM measurement
            # is dominated by galaxy contamination and is completely unreliable.
            # Always preserve the initial measurement in this case.
            if _post_align_n_sources < 10:
                logging.warning(
                    "Post-alignment FWHM %.2f px from only %d sources is unreliable "
                    "(initial: %.2f px from %d sources) - preserving initial FWHM.",
                    float(ImageFWHM),
                    _post_align_n_sources,
                    float(_pre_remeasure_fwhm),
                    _pre_align_n_sources,
                )
                ImageFWHM = float(_pre_remeasure_fwhm)
                input_yaml["fwhm"] = ImageFWHM
                input_yaml["science_fwhm"] = ImageFWHM
            elif _inflation_ratio > _fwhm_inflation_factor:
                # Beyond the inflation cap (default 1.5x), the measurement is
                # almost certainly contaminated by galaxies/extended sources.
                # SWarp LANCZOS3 broadens FWHM by ~30-50%; spalipy spline
                # warping by up to ~70%. 1.5x is at the upper end of physical
                # resampling broadening.
                logging.warning(
                    "Post-alignment FWHM %.2f px is %.1fx initial %.2f px (>%.1fx cap) - "
                    "preserving initial FWHM. Alignment: %s, sources: %d.",
                    float(ImageFWHM),
                    _inflation_ratio,
                    float(_pre_remeasure_fwhm),
                    _fwhm_inflation_factor,
                    _align_method,
                    _post_align_n_sources,
                )
                ImageFWHM = float(_pre_remeasure_fwhm)
                input_yaml["fwhm"] = ImageFWHM
                input_yaml["science_fwhm"] = ImageFWHM
            elif _post_align_n_sources >= 30 and _was_swarp_resampled:
                # Sufficient sources (>=30) and SWarp resampling: genuine PSF
                # broadening. Use the post-alignment FWHM.
                logging.info(
                    "Post-alignment FWHM %.2f px > 1.5 x initial %.2f px (%.1fx), but "
                    "post-alignment has %d sources and image was resampled (%s) - "
                    "using post-alignment FWHM.",
                    float(ImageFWHM),
                    float(_pre_remeasure_fwhm),
                    _inflation_ratio,
                    _post_align_n_sources,
                    _align_method,
                )
            else:
                logging.warning(
                    "Post-alignment FWHM %.2f px is inflated (> 1.5 x initial %.2f px); "
                    "preserving initial FWHM for subtraction kernel sizing.",
                    float(ImageFWHM),
                    float(_pre_remeasure_fwhm),
                )
                ImageFWHM = float(_pre_remeasure_fwhm)
                input_yaml["fwhm"] = ImageFWHM
                input_yaml["science_fwhm"] = ImageFWHM

        # Only write FWHM to header if it's finite (FITS headers reject NaN)
        if np.isfinite(ImageFWHM):
            header["fwhm"] = ImageFWHM

        # Adaptive crowded-field detection (source density + background coverage)
        try:
            ny, nx = image.shape[0], image.shape[1]
            pixel_scale_arcsec = float(proj_plane_pixel_scales(imageWCS)[0] * 3600.0)
        except Exception as _e:
            logging.debug(
                "Could not read pixel scale from WCS for crowded-field "
                "estimate; assuming 0.3 arcsec/px: %s",
                _e,
            )
            pixel_scale_arcsec = 0.3
        _seeing_arcsec = (
            float(ImageFWHM) * pixel_scale_arcsec
            if np.isfinite(ImageFWHM)
            else float("nan")
        )
        log_result(
            stat_pairs(
                [
                    ("Image FWHM:", f"{float(ImageFWHM):.2f} px"),
                    ("Image seeing:", f"{_seeing_arcsec:.2f} arcsec"),
                ]
            )
        )
        area_sq_arcmin = (
            (ny * nx) * (pixel_scale_arcsec / 60.0) ** 2 if pixel_scale_arcsec else 0.0
        )
        # Use the raw SExtractor detection count (before filtering/downsampling)
        # when estimating how much of the image is covered by stars. The
        # filtered FWHMSources table is optimised for PSF/FWHM work and can
        # significantly undercount in very crowded fields.
        phot_cfg = input_yaml.get("photometry", {}) or {}
        raw_detect_count = int(phot_cfg.get("last_source_detection_raw_count", 0))
        n_src = (
            len(FWHMSources)
            if FWHMSources is not None and hasattr(FWHMSources, "__len__")
            else 0
        )
        # Estimate how much of the image is covered by source profiles using
        # the measured FWHM and image size. This is a crude proxy for the
        # fraction of pixels that remain as "empty" background.
        try:
            fwhm_pix = float(ImageFWHM)
        except Exception as _e:
            logging.debug("Could not coerce ImageFWHM to float: %s", _e)
            fwhm_pix = np.nan
        coverage_est = 0.0
        if np.isfinite(fwhm_pix) and fwhm_pix > 0 and ny > 0 and nx > 0:
            # Assume each source effectively occupies a disk of radius 1.0 x FWHM.
            # For coverage, use the *raw* detection count; this better reflects
            # true stellar packing and makes the crowded-field trigger respond
            # correctly when the image is effectively filled with stars, while
            # being less aggressive on sparse images.
            eff_radius = 1.0 * fwhm_pix
            area_per_source = np.pi * eff_radius**2
            n_cov = raw_detect_count if raw_detect_count > 0 else n_src
            coverage_est = min(1.0, (n_cov * area_per_source) / float(ny * nx))
        background_frac_est = max(0.0, 1.0 - coverage_est)
        max_background_frac = float(
            input_yaml["photometry"].get("crowded_max_background_fraction", 0.7)
        )

        # Detection-independent crowding evidence.  The coverage metric
        # above reads the raw detection count, but blending - the defining
        # feature of crowding - suppresses that count, so coverage alone
        # can never fire in the regime it exists for (measured: mean
        # separation 2.4 FWHM gave coverage 0.14 vs the 0.3 threshold).
        # The fraction of pixels above sky + N sigma in the unsmoothed
        # image does not depend on resolving individual sources: overlapping
        # wings lift it monotonically with density.  Validation on synthetic
        # fields: baseline ~0.002 (empty) / ~0.005 (sparse) at 3 sigma,
        # 0.12 at mean separation ~5 FWHM, >0.2 in genuinely crowded fields.
        pixfrac_hi = 0.0
        try:
            _cm_img = np.asarray(image, dtype=float)
            _cm_finite = _cm_img[np.isfinite(_cm_img)]
            if _cm_finite.size > 100:
                _cm_mean, _cm_med, _cm_std = sigma_clipped_stats(
                    _cm_finite, sigma=3.0
                )
                if np.isfinite(_cm_std) and _cm_std > 0:
                    # 5-sigma, not 3: validated on real ZTF frames.  At 3
                    # sigma the fraction is noise-tail sensitive and the
                    # synthetic-calibrated threshold false-fires on ordinary
                    # sparse fields; at 5 sigma Gaussian noise is negligible
                    # and the separation is clean (sparse real 0.028-0.046
                    # vs crowded synthetic 0.098-0.158).
                    pixfrac_hi = float(
                        np.mean(_cm_finite > _cm_med + 5.0 * _cm_std)
                    )
        except Exception as _e:
            logging.debug(
                "Background pixel-fraction estimate failed; using 0.0: %s", _e
            )
            pixfrac_hi = 0.0
        crowded_pixfrac_min = float(
            input_yaml["photometry"].get("crowded_pixfrac_min", 0.06)
        )
        pixfrac_crowded = pixfrac_hi >= crowded_pixfrac_min

        # Crowded mode is intended only for fields where the usable background
        # is heavily suppressed (image essentially filled with stars). Trigger
        # on either evidence channel: detection-count coverage (responsive in
        # moderate fields) or the blending-immune pixel fraction (the only
        # channel that can fire once blending suppresses detections).
        is_crowded = (background_frac_est <= max_background_frac) or pixfrac_crowded
        input_yaml["photometry"]["crowded_field"] = is_crowded
        if pixfrac_crowded and not (background_frac_est <= max_background_frac):
            logging.info(
                "Crowded trigger fired on pixel-fraction evidence "
                "(frac>3sigma=%.3f >= %.3f); detection-count coverage "
                "(%.2f) was blending-suppressed.",
                pixfrac_hi,
                crowded_pixfrac_min,
                coverage_est,
            )
        if is_crowded:
            # Use crowded options everywhere: WCS, background, limits, aperture, etc.
            input_yaml.setdefault("wcs", {})["profile"] = "crowded"
            density = n_src / area_sq_arcmin if area_sq_arcmin > 0 else 0.0
            logging.info(
                "Crowded field metrics: n_src=%d, density=%.2f per sq arcmin, "
                "coverage_est=%.2f, background_frac_est=%.2f",
                n_src,
                density,
                coverage_est,
                background_frac_est,
            )
            logging.info(
                "Crowded field detected (%d sources, %.2f per sq arcmin) -> using crowded options (WCS, aperture, limits, background).",
                n_src,
                density,
            )
            try:
                ImageFWHM, FWHMSources, scale = SExtractorWrapper(
                    config=input_yaml
                ).run(
                    fpath,
                    pixel_scale=pixel_scale,
                    masked_sources=variable_sources,
                    weight_path=weight_fpath,
                    use_FWHM=ImageFWHM,
                    crowded=True,
                )
                input_yaml["fwhm"] = ImageFWHM
                input_yaml["science_fwhm"] = (
                    float(ImageFWHM) if np.isfinite(ImageFWHM) else None
                )
                input_yaml["scale"] = scale
                phot_cfg = input_yaml.get("photometry", {}) or {}
                undersampled_thr = float(
                    phot_cfg.get("undersampled_fwhm_threshold", 2.5)
                )
                input_yaml["undersampled_mode"] = bool(
                    np.isfinite(ImageFWHM) and float(ImageFWHM) <= undersampled_thr
                )
                header["fwhm"] = ImageFWHM
                logging.info(
                    "Re-ran SExtractor with crowded-field parameters (5-sigma threshold, GLOBAL backphoto: purity over completeness)."
                )
            except Exception as e:
                log_exception(
                    e,
                    "SExtractor crowded-field re-run failed; continuing with existing catalog.",
                )

        # =============================================================================
        #  Exclude sources near cosmic rays (if any) and find well-isolated sources
        # =============================================================================
        # If we have no FWHM sources at all (e.g. SExtractor filtering removed
        # everything), skip cosmic-ray-based exclusion and isolation steps.
        if FWHMSources is None or len(FWHMSources) == 0:
            logging.warning(
                "No point sources available after SExtractor; skipping cosmic-ray "
                "exclusion and isolation."
            )
            excluded_sources = pd.DataFrame()
            IsolatedSources = pd.DataFrame(columns=["x_pix", "y_pix"])
        else:
            # Distance threshold for source exclusion near defects.
            # Default 2*FWHM: the dilated CR mask already covers ~2*FWHM around
            # each CR, and this threshold adds another 2*FWHM buffer so that
            # sources whose PSF stamps (extending to ~5*FWHM) are less likely
            # to overlap CR pixels.  Configurable via psf_defect_exclusion_fwhm.
            DISTANCE_THRESHOLD_FACTOR = float(
                input_yaml.get("photometry", {}).get("psf_defect_exclusion_fwhm", 2.0)
            )
            if (
                not np.isfinite(DISTANCE_THRESHOLD_FACTOR)
                or DISTANCE_THRESHOLD_FACTOR <= 0
            ):
                DISTANCE_THRESHOLD_FACTOR = 2.0
            distance_threshold = DISTANCE_THRESHOLD_FACTOR * ImageFWHM

            # Avoid building a huge list of masked-pixel coordinates (np.argwhere can
            # dominate memory/time on large masks). Use a distance transform instead.
            # Exclude sources near ALL detected defects, not just cosmic rays:
            #   cosmic_rays_mask      -- pixels flagged by RemoveCosmicRays
            #   hardware_defects_mask -- NaN, zeros, saturation, bleed streaks,
            #                           satellite trails (from BackgroundSubtractor)
            # Sources near hardware defects (bad columns, hot pixels, saturation
            # cores, streaks) would corrupt the PSF model if included in the
            # source pool.  The mask is used for pixel-level exclusion during
            # PSF fitting, but sources whose stamps overlap defects must be
            # removed from the candidate list entirely.
            _bad_pixel_mask = cosmic_rays_mask.copy()
            if (
                hardware_defects_mask is not None
                and np.ndim(hardware_defects_mask) == 2
            ):
                _bad_pixel_mask = _bad_pixel_mask | hardware_defects_mask
            if not np.any(_bad_pixel_mask):
                logging.debug("No defect pixels found. Skipping source exclusion.")
                excluded_sources = FWHMSources.iloc[
                    []
                ]  # Empty DataFrame with same columns
            else:
                from scipy.ndimage import distance_transform_edt

                # distance to nearest masked pixel for every pixel (float64, but avoids
                # allocating an (N_mask, 2) coordinate array which can be much larger).
                distmap = distance_transform_edt(~_bad_pixel_mask)
                xy = FWHMSources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                xi = np.clip(np.rint(xy[:, 0]).astype(int), 0, distmap.shape[1] - 1)
                yi = np.clip(np.rint(xy[:, 1]).astype(int), 0, distmap.shape[0] - 1)
                min_distances = distmap[yi, xi]
                del distmap

                excluded_sources = FWHMSources[min_distances <= distance_threshold]
                FWHMSources = FWHMSources[min_distances > distance_threshold]

                if not excluded_sources.empty:
                    n_cosmic = (
                        int(np.sum(cosmic_rays_mask)) if np.any(cosmic_rays_mask) else 0
                    )
                    n_hw = (
                        int(np.sum(hardware_defects_mask))
                        if (
                            hardware_defects_mask is not None
                            and np.ndim(hardware_defects_mask) == 2
                        )
                        else 0
                    )
                    logging.info(
                        "Excluded %d sources due to proximity to defects "
                        "(cosmic=%d px, hardware=%d px, threshold=%.2f px).",
                        len(excluded_sources),
                        n_cosmic,
                        n_hw,
                        distance_threshold,
                    )

            # Find well isolated sources (only reduce when necessary; keep more in crowded fields)
            crowded_field = input_yaml["photometry"].get("crowded_field", False)
            n_fwhm_sources = len(FWHMSources)
            if crowded_field:
                isolation_dist = scale * 0.5
            elif n_fwhm_sources <= 20:
                isolation_dist = scale * 0.5
                logging.info(
                    "Sparse field (%d sources): using relaxed isolation (min_distance=%.1f px) "
                    "to retain more sources.",
                    n_fwhm_sources,
                    isolation_dist,
                )
            else:
                isolation_dist = scale
            if crowded_field:
                logging.info(
                    "Crowded field: using relaxed isolation (min_distance=%.1f px) "
                    "to retain more sources.",
                    isolation_dist,
                )
            _raw_sex_cat = (input_yaml.get("photometry") or {}).get(
                "last_raw_sex_catalog"
            )
            IsolatedSources = Find_FWHM(input_yaml=input_yaml).filter_isolated_sources(
                FWHMSources, min_distance=isolation_dist, all_sources=_raw_sex_cat
            )

        IsolatedSources = Catalog(input_yaml=input_yaml).recenter(
            IsolatedSources, image, boxsize=scale, error=background_rms
        )

        # origin=0 for consistent 0-based indexing (matching numpy arrays)
        IsolatedSources["RA"], IsolatedSources["DEC"] = imageWCS.all_pix2world(
            IsolatedSources.x_pix.values,
            IsolatedSources.y_pix.values,
            0,
        )

        target_skycoord = SkyCoord(
            ra=target_coords.ra,
            dec=target_coords.dec,
            unit="deg",
            frame="icrs",
        )

        if len(IsolatedSources) > 0:
            source_coords = SkyCoord(
                ra=IsolatedSources["RA"] * u.degree,
                dec=IsolatedSources["DEC"] * u.degree,
                unit="deg",
                frame="icrs",
            )

            separations = source_coords.separation(target_skycoord)

            # Keep only sources within max_distance of the target.
            min_separation = input_yaml["catalog"].get("max_distance", 10) * u.arcmin
            initial_source_count = len(IsolatedSources)
            IsolatedSources = IsolatedSources[separations < min_separation]
            final_source_count = len(IsolatedSources)

            if initial_source_count != final_source_count:
                logging.info(
                    f"Using {final_source_count} sources within {min_separation.to(u.arcmin).value:.1f} arcmin of target"
                )

        imageWCS = get_wcs(header)

        # =============================================================================
        # PSF Model Building
        # =============================================================================
        begin_stage("Aperture, optimum radius, and PSF on sequence stars")

        if input_yaml["photometry"].get("do_AperturePhotometry", False):
            do_aperture_ONLY = True
        else:
            do_aperture_ONLY = False

        # =============================================================================
        # Aperture Photometry
        # =============================================================================
        log_status(border_msg("Aperture photometry", body="-"))

        #  Measure Aperture Photometry
        aperture_photometry = Aperture(
            input_yaml=input_yaml,
            image=image,
        )
        # measure() overwrites flux_AP (the SExtractor FLUX_AUTO) with an
        # e-/s rate through a 1.7xFWHM aperture; the catalog is measured at
        # the optimum radius, so the same star ends up at different
        # magnitudes per frame.  Preserve FLUX_AUTO under a separate name so
        # the FWHM-vs-InstMag diagnostic can put both on one scale.
        if "flux_AP" in IsolatedSources.columns:
            IsolatedSources["flux_SEx"] = IsolatedSources["flux_AP"]
        IsolatedSources = aperture_photometry.measure(
            sources=IsolatedSources,
            plot=False,
            ap_size=1.7 * ImageFWHM,
            background_rms=background_rms,
            n_jobs=ap_n_jobs,
            mask=hardware_defects_mask,
        )

        IsolatedSources, fit_params, saturation_range = Find_FWHM(
            input_yaml=input_yaml
        ).check_linearity(IsolatedSources)
        IsolatedSources = IsolatedSources.reset_index()

        boxsize = odd(min(int(np.ceil(ImageFWHM)) * 2, 5))
        # boxsize += boxsize % 2 == 0  # Makes odd if even

        width = image.shape[1]
        height = image.shape[0]
        mask_x = (IsolatedSources["x_pix"].values >= border) & (
            IsolatedSources["x_pix"].values < width - border
        )
        mask_y = (IsolatedSources["y_pix"].values >= border) & (
            IsolatedSources["y_pix"].values < height - border
        )
        mask = (
            (mask_x)
            & (mask_y)
            & (np.isfinite(IsolatedSources["x_pix"]))
            & (np.isfinite(IsolatedSources["y_pix"]))
        )
        IsolatedSources = IsolatedSources[mask]
        # STATUS-level so the section shows a result at normal verbosity.
        log_result(
            "[OK] %d isolated stars measured at radius %.1f px",
            len(IsolatedSources),
            1.7 * ImageFWHM,
        )
        # Keep a broader pre-optimum pool for PSF building. Optimum-radius
        # selection is tuned for aperture stability and can become too strict
        # for reliable ePSF construction in sparse/crowded epochs.
        psf_source_pool = IsolatedSources.copy()

        # Too few isolated stars: cannot build PSF or measure optimum radius; continue with aperture-only.
        min_sources_for_psf = 3
        crowded_field = input_yaml["photometry"].get("crowded_field", False)
        # Crowded fields: cap the aperture at ~1.5 FWHM to reduce blending.
        optimum_radius_crowded = input_yaml["photometry"].get(
            "crowded_optimum_radius_fwhm", 1.5
        )
        # Fixed-radius fallback in FWHM units: an explicit pixel radius
        # (photometry.aperture_radius) always wins, then the crowded-field
        # cap, then the user's FWHM multiplier (photometry.aperture_size).
        _explicit_ap_px = input_yaml["photometry"].get("aperture_radius", None)
        _ap_size_fwhm = float(input_yaml["photometry"].get("aperture_size", 1.7) or 1.7)

        if len(IsolatedSources) < min_sources_for_psf:
            logging.warning(
                "Too few isolated sources (%d) to build PSF or measure optimum radius; continuing with aperture-only photometry.",
                len(IsolatedSources),
            )
            do_aperture_ONLY = True
            optimum_radius = _fixed_radius_fwhm(
                ImageFWHM,
                _ap_size_fwhm,
                _explicit_ap_px,
                crowded_field,
                optimum_radius_crowded,
            )
        elif (
            input_yaml["photometry"].get("find_optimum_radius", True)
            and _explicit_ap_px is None
        ):
            try:
                # The optimum radius is a sigma-clipped median over the pool:
                # hundreds of extra stars add runtime, not information.  Keep
                # the highest-SNR stars per grid cell so the median still
                # samples the whole field (a flat top-SNR cut would bias it
                # toward the brightest region).
                _opt_pool = IsolatedSources
                _opt_max = int(
                    input_yaml["photometry"].get("optimum_radius_max_sources", 250)
                    or 250
                )
                if len(_opt_pool) > _opt_max:
                    _keep = np.arange(len(_opt_pool))
                    if "SNR" in _opt_pool.columns:
                        _ncell = max(2, int(np.ceil(np.sqrt(_opt_max / 4))))
                        _xb = pd.cut(_opt_pool["x_pix"], _ncell, labels=False)
                        _yb = pd.cut(_opt_pool["y_pix"], _ncell, labels=False)
                        _per_cell = max(1, int(np.ceil(_opt_max / (_ncell * _ncell))))
                        _keep = (
                            _opt_pool.assign(_c=_xb * _ncell + _yb)
                            .sort_values("SNR", ascending=False)
                            .groupby("_c", sort=False)
                            .head(_per_cell)
                            .index.values
                        )
                    else:
                        _keep = _keep[:_opt_max]
                    _opt_pool = _opt_pool.loc[_keep]
                    logging.info(
                        "Optimum-radius pool: %d -> %d sources (grid cap %d).",
                        len(IsolatedSources),
                        len(_opt_pool),
                        _opt_max,
                    )
                IsolatedSources, optimum_radius, scale = (
                    aperture_photometry.measure_optimum_radius(
                        sources=_opt_pool,
                        plot=True,
                        background_rms=background_rms,
                        n_jobs=input_yaml.get("n_jobs", 1),
                        crowded=crowded_field,
                        mask=hardware_defects_mask,
                    )
                )
                # optimum_radius is in FWHM units; <5 means a sane CoG optimum.
                if optimum_radius < 5:
                    input_yaml["scale"] = odd(scale)
                else:
                    optimum_radius = _fixed_radius_fwhm(
                        ImageFWHM,
                        _ap_size_fwhm,
                        _explicit_ap_px,
                        crowded_field,
                        optimum_radius_crowded,
                    )
                if crowded_field:
                    optimum_radius = min(optimum_radius, optimum_radius_crowded)
            except Exception as e:
                log_exception(
                    e, "measure_optimum_radius failed; using default aperture radius."
                )
                optimum_radius = _fixed_radius_fwhm(
                    ImageFWHM,
                    _ap_size_fwhm,
                    _explicit_ap_px,
                    crowded_field,
                    optimum_radius_crowded,
                )
        else:
            optimum_radius = _fixed_radius_fwhm(
                ImageFWHM,
                _ap_size_fwhm,
                _explicit_ap_px,
                crowded_field,
                optimum_radius_crowded,
            )

        # If optimum-radius filtering left a small set, keep using the
        # broader pre-optimum pool for PSF modelling while retaining the
        # filtered set for aperture-radius estimation/corrections.  The
        # pre-optimum pool is already vetted (isolation, aperture quality
        # cuts, linearity, borders) and PSF.build() applies its own
        # PSF-specific screening, so preferring it only requires that the
        # post-optimum subset be smaller than a comfortable ePSF star count.
        min_psf_pool = max(
            4, int(input_yaml["photometry"].get("psf_min_candidates", 8))
        )
        preferred_psf_pool = max(
            min_psf_pool,
            int(input_yaml["photometry"].get("psf_pool_preferred_min", 25)),
        )
        # On undersampled images the ePSF build is sampling-starved (each
        # star lands on ~1/osamp^2 of the grid), so star count is the
        # dominant stabiliser; the tail screen exists for CoG aperture
        # stability and costs the ePSF a third of its stars.  Prefer the
        # larger pre-optimum pool whenever it has more sources -- the
        # build's own vetting and per-pixel contamination masking still
        # apply.
        _undersampled = bool(input_yaml.get("undersampled_mode", False))
        _prefer_broader = len(IsolatedSources) < preferred_psf_pool or _undersampled
        if (
            _prefer_broader
            and len(psf_source_pool) > len(IsolatedSources)
            and len(psf_source_pool) >= min_psf_pool
        ):
            logging.info(
                "Optimum-radius selection returned %d sources%s; using broader "
                "pre-optimum pool (%d sources) for PSF building.",
                len(IsolatedSources),
                (
                    " (undersampled: star count drives ePSF stability)"
                    if _undersampled
                    else f" (< preferred {preferred_psf_pool})"
                ),
                len(psf_source_pool),
            )
        else:
            psf_source_pool = IsolatedSources.copy()

        if _explicit_ap_px is not None:
            # Keep the user's explicit pixel value; the FWHM-unit
            # optimum_radius above is only the equivalent for logging.
            input_yaml["photometry"]["aperture_radius"] = float(_explicit_ap_px)
        else:
            # Deliver the measured radius as a float: the previous
            # odd(int(ceil())) delivery systematically inflated the radius
            # by up to ~2 px (worst on undersampled frames, where each
            # extra pixel of sky and each neighbour pixel matters most).
            # Apertures are continuous; the odd-integer convention applies
            # to cutout half-sizes (scale), not radii.
            input_yaml["photometry"]["aperture_radius"] = float(
                optimum_radius * ImageFWHM
            )
        aperture_radius = float(input_yaml["photometry"]["aperture_radius"])
        log_result(
            "[OK] aperture radius %.2f px (%.2f FWHM%s)",
            aperture_radius,
            optimum_radius,
            ", crowded" if crowded_field else "",
        )

        # =============================================================================
        # Aperture correction (AP -> total flux)
        # =============================================================================
        log_status(border_msg("Aperture correction", body="-"))
        # Use isolated, well-behaved stars to measure the aperture correction from the
        # science aperture radius to effectively infinite radius via a curve of growth.
        # The correction is stored in input_yaml so zeropoint calibration can place
        # aperture-based zeropoints on the same total-flux scale as PSF photometry.
        input_yaml["aperture_correction"] = 0.0
        input_yaml["aperture_correction_err"] = 0.0
        # Radius the CoG correction was measured at.  The ZOGY/ForceConv=SCI
        # diff branches rescale photometry.aperture_radius afterwards, so the
        # calibration paths compare this against the delivered radius to
        # detect a science/diff aperture mismatch.
        input_yaml["aperture_correction_radius"] = np.nan
        try:
            if IsolatedSources is not None and len(IsolatedSources) >= 5:
                logging.info(
                    "Computing aperture correction using %d isolated sources "
                    "at radius %.2f px",
                    len(IsolatedSources),
                    aperture_radius,
                )
                ap_corr, ap_corr_err = Aperture(
                    input_yaml=input_yaml,
                    image=image,
                ).compute_aperture_correction(
                    image=image,
                    sources=IsolatedSources,
                    fwhm=ImageFWHM,
                    ap_size=aperture_radius,
                    background_rms=background_rms,
                    plot=bool(
                        (input_yaml.get("photometry") or {}).get(
                            "plot_aperture_correction", False
                        )
                    ),
                    mask=hardware_defects_mask,
                )
                if np.isfinite(ap_corr):
                    input_yaml["aperture_correction"] = float(ap_corr)
                    input_yaml["aperture_correction_err"] = (
                        float(ap_corr_err) if np.isfinite(ap_corr_err) else 0.0
                    )
                    input_yaml["aperture_correction_radius"] = float(aperture_radius)
                    log_result(
                        "[OK] AP-to-total correction %.3f +/- %.3f mag "
                        "at %.1f px (folded into ZP_AP for AP/PSF bridging)",
                        input_yaml["aperture_correction"],
                        input_yaml["aperture_correction_err"],
                        aperture_radius,
                    )
                else:
                    log_result("[SKIP] correction not reliable; left at 0.0 mag")
            else:
                log_result(
                    "[SKIP] too few isolated sources (%s); correction left at 0.0 mag",
                    "none" if IsolatedSources is None else len(IsolatedSources),
                )
        except Exception as e:
            log_exception(
                e,
                "Aperture correction computation failed; proceeding without correction.",
            )

        # =============================================================================
        # Catalog Sources
        # =============================================================================
        log_status(border_msg("Catalog sources", body="-"))
        #  Clean and Measure Catalog Sources
        border = 1 * scale
        width = image.shape[1]
        height = image.shape[0]
        if CatalogSources is not None and len(CatalogSources) > 0:
            n_catalog_total = len(CatalogSources)
            logging.info("Found %s sources in field", n_catalog_total)
            CatalogSources = Calibrate_Catalog.recenter(
                CatalogSources, image, boxsize=scale / 2
            )
            CatalogSources = Calibrate_Catalog.measure(
                selectedCatalog=CatalogSources,
                image=image,
            )
            mask_x = (CatalogSources["x_pix"].values >= border) & (
                CatalogSources["x_pix"].values < width - border
            )
            mask_y = (CatalogSources["y_pix"].values >= border) & (
                CatalogSources["y_pix"].values < height - border
            )
            mask_nans = (
                np.isnan(CatalogSources["x_pix"])
                | np.isnan(CatalogSources["y_pix"])
                | np.isnan(CatalogSources["flux_AP"])
            )
            mask = (mask_x) & (mask_y) & (~mask_nans)
            CatalogSources = CatalogSources[mask]
            CatalogSources = Calibrate_Catalog.downsample_sources_by_position(
                CatalogSources
            )
            log_result(
                "[OK] %d of %d kept after cleaning (%d removed)",
                len(CatalogSources),
                n_catalog_total,
                n_catalog_total - len(CatalogSources),
            )

            # Transfer per-source FWHM and peak_flux from SExtractor (FWHMSources) to catalog sources.
            # peak_flux (FLUX_MAX in ADU) is needed by zeropoint.clean() for saturation/non-linear rejection.
            # Also transfer SExtractor quality columns (flags, sharpness, elongation)
            # so that supplemented PSF candidates can be quality-cut during ePSF build.
            _sex_quality_cols = [
                "fwhm",
                "peak_flux",
                "flags",
                "sharpness",
                "roundness",
                "a",
                "b",
                "mu_max",
                "flux_radius",
            ]
            if (
                FWHMSources is not None
                and len(FWHMSources) > 0
                and "fwhm" in FWHMSources.columns
                and len(CatalogSources) > 0
                and {"x_pix", "y_pix"}.issubset(CatalogSources.columns)
            ):
                try:
                    from scipy.spatial import cKDTree

                    fwhm_coords = FWHMSources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    cat_coords = CatalogSources[["x_pix", "y_pix"]].to_numpy(
                        dtype=float
                    )
                    tree = cKDTree(fwhm_coords)
                    distances, idxs = tree.query(cat_coords, k=1)
                    # Only assign if match is within 3 px (generous for catalog vs detection mismatch)
                    match_ok = distances <= 3.0
                    for _sqc in _sex_quality_cols:
                        if _sqc in FWHMSources.columns:
                            CatalogSources[_sqc] = np.nan
                            CatalogSources.loc[match_ok, _sqc] = FWHMSources.iloc[
                                idxs[match_ok]
                            ][_sqc].values
                    # Carry the matched detection's FLUX_AUTO under a
                    # separate name: flux_AP is aperture-measured at a
                    # different radius per frame (optimum radius here, 1.7
                    # x FWHM on the PSF pool), which offsets the same star
                    # in the FWHM-vs-InstMag diagnostic.  flux_SEx gives
                    # both populations a common flux scale; flux_AP itself
                    # is untouched (the zeropoint fit needs it).
                    if "flux_AP" in FWHMSources.columns:
                        CatalogSources["flux_SEx"] = np.nan
                        CatalogSources.loc[match_ok, "flux_SEx"] = FWHMSources.iloc[
                            idxs[match_ok]
                        ]["flux_AP"].values
                    # Compute elongation from a/b if both available
                    if "a" in CatalogSources.columns and "b" in CatalogSources.columns:
                        _a = pd.to_numeric(CatalogSources["a"], errors="coerce")
                        _b = pd.to_numeric(CatalogSources["b"], errors="coerce")
                        with np.errstate(divide="ignore", invalid="ignore"):
                            _elong = np.where(
                                (_b > 0) & np.isfinite(_a) & np.isfinite(_b),
                                _a / _b,
                                np.nan,
                            )
                        CatalogSources["ELONGATION"] = _elong
                    n_matched = int(match_ok.sum())
                    if n_matched > 0:
                        logging.info(
                            f"Matched {n_matched}/{len(CatalogSources)} catalog sources to SExtractor FWHM"
                        )
                except Exception as e:
                    logging.warning(
                        "Could not match catalog sources to SExtractor FWHM: %s", e
                    )
                    for _sqc in _sex_quality_cols:
                        if _sqc not in CatalogSources.columns:
                            CatalogSources[_sqc] = np.nan
                    if "flux_SEx" not in CatalogSources.columns:
                        CatalogSources["flux_SEx"] = np.nan
            else:
                for _sqc in _sex_quality_cols:
                    if _sqc not in CatalogSources.columns:
                        CatalogSources[_sqc] = np.nan
                if "flux_SEx" not in CatalogSources.columns:
                    CatalogSources["flux_SEx"] = np.nan

        else:
            logging.warning(
                "No catalog sources available for photometric calibration; proceeding without catalog-based calibration."
            )

        # =============================================================================
        # PSF Photometry
        # =============================================================================
        # origin=0 for consistent 0-based indexing (matching numpy arrays)
        ra_IsolatedSources, dec_IsolatedSources = imageWCS.all_pix2world(
            IsolatedSources.x_pix.values,
            IsolatedSources.y_pix.values,
            0,
        )

        dist = pix_dist(
            IsolatedSources.x_pix.values,
            target_x_pix,
            IsolatedSources.y_pix.values,
            target_y_pix,
        )

        IsolatedSources["RA"] = ra_IsolatedSources
        IsolatedSources["DEC"] = dec_IsolatedSources
        IsolatedSources["dist"] = dist

        # =============================================================================
        # Build PSF Model
        # =============================================================================
        # Diagnostic plot: FWHM vs instrumental magnitude - the full
        # calibrator catalog in green with the PSF source pool overlaid, so
        # outliers in either population are visible against the same sigma
        # band (one merged figure; previously two separate files).

        try:
            _cat_xy = _fwhm_mag_xy(CatalogSources)
            _pool_xy = _fwhm_mag_xy(psf_source_pool)
            if _cat_xy is not None or _pool_xy is not None:
                import matplotlib

                matplotlib.use("Agg", force=True)
                import matplotlib.pyplot as plt
                from scipy.stats import median_abs_deviation

                from ..core.functions import set_size
                from ..core.plotting_utils import (
                    apply_autophot_mplstyle,
                    get_plot_color,
                    get_plot_ext,
                    safe_tight_layout,
                )

                apply_autophot_mplstyle()
                plt.ioff()
                _fig, _ax = plt.subplots(figsize=set_size(540, 1))

                # The sigma band is anchored on the catalog when available
                # (the larger, representative population), else the pool.
                # Small-N friendly: a median/MAD band is still informative
                # on a handful of sources, so the gate matches the
                # zeropoint clean() engage threshold.
                _zp_cfg = input_yaml.get("zeropoint", {}) or {}
                _fwhm_sigma = float(_zp_cfg.get("fwhm_reject_sigma", 3.0))
                _fwhm_min_n = int(_zp_cfg.get("fwhm_reject_min_sources", 4))
                _ref_fwhm = _cat_xy[1] if _cat_xy is not None else _pool_xy[1]
                _fwhm_med = float(np.nanmedian(_ref_fwhm))
                _fwhm_mad = np.nan
                _fwhm_lo = _fwhm_hi = np.nan
                if len(_ref_fwhm) >= _fwhm_min_n:
                    _fwhm_mad = (
                        float(median_abs_deviation(_ref_fwhm, nan_policy="omit"))
                        * 1.4826
                    )
                    if _fwhm_mad > 1e-6 and _fwhm_sigma > 0:
                        _fwhm_lo = _fwhm_med - _fwhm_sigma * _fwhm_mad
                        _fwhm_hi = _fwhm_med + _fwhm_sigma * _fwhm_mad

                if _cat_xy is not None:
                    _c_rej = (
                        (_cat_xy[1] < _fwhm_lo) | (_cat_xy[1] > _fwhm_hi)
                        if np.isfinite(_fwhm_lo)
                        else np.zeros(len(_cat_xy[1]), dtype=bool)
                    )
                    if (~_c_rej).sum() > 0:
                        _ax.scatter(
                            _cat_xy[0][~_c_rej],
                            _cat_xy[1][~_c_rej],
                            s=60,
                            alpha=0.9,
                            marker="s",
                            facecolors="white",
                            edgecolors=get_plot_color("fwhm_catalog"),
                            linewidths=0.8,
                            zorder=1,
                            label=f"Catalog [{int((~_c_rej).sum())}]",
                        )
                    if _c_rej.any():
                        _ax.scatter(
                            _cat_xy[0][_c_rej],
                            _cat_xy[1][_c_rej],
                            s=30,
                            alpha=0.8,
                            c=get_plot_color("fwhm_rejected"),
                            marker="x",
                            zorder=2,
                            label=f"Catalog FWHM rejected [{int(_c_rej.sum())}]",
                        )
                if _pool_xy is not None:
                    _p_rej = (
                        (_pool_xy[1] < _fwhm_lo) | (_pool_xy[1] > _fwhm_hi)
                        if np.isfinite(_fwhm_lo)
                        else np.zeros(len(_pool_xy[1]), dtype=bool)
                    )
                    if (~_p_rej).sum() > 0:
                        _ax.scatter(
                            _pool_xy[0][~_p_rej],
                            _pool_xy[1][~_p_rej],
                            s=45,
                            alpha=0.9,
                            edgecolors="k",
                            linewidths=0.3,
                            c=get_plot_color("fwhm_scatter"),
                            zorder=3,
                            label=f"PSF pool [{int((~_p_rej).sum())}]",
                        )
                    if _p_rej.any():
                        _ax.scatter(
                            _pool_xy[0][_p_rej],
                            _pool_xy[1][_p_rej],
                            s=60,
                            alpha=0.9,
                            c=get_plot_color("fwhm_rejected"),
                            marker="X",
                            zorder=4,
                            label=f"PSF pool FWHM outlier [{int(_p_rej.sum())}]",
                        )

                _ax.axhline(
                    _fwhm_med,
                    color=get_plot_color("fwhm_rejected"),
                    ls="--",
                    lw=1.0,
                    label=f"Median FWHM = {_fwhm_med:.2f} px",
                )
                if np.isfinite(_fwhm_mad) and _fwhm_mad > 1e-6:
                    _ax.axhspan(
                        _fwhm_med - _fwhm_mad,
                        _fwhm_med + _fwhm_mad,
                        color=get_plot_color("fwhm_scatter"),
                        alpha=0.15,
                        label=(
                            f"$\\pm1\\sigma$ band "
                            f"[{_fwhm_med - _fwhm_mad:.2f}, "
                            f"{_fwhm_med + _fwhm_mad:.2f}] px"
                        ),
                    )
                if np.isfinite(_fwhm_lo) and np.isfinite(_fwhm_hi):
                    _ax.axhline(
                        _fwhm_lo, color=get_plot_color("error_bar"), ls=":", lw=0.8
                    )
                    _ax.axhline(
                        _fwhm_hi,
                        color=get_plot_color("error_bar"),
                        ls=":",
                        lw=0.8,
                        label=f"$\\pm{_fwhm_sigma:.0f}\\sigma$ reject "
                        f"[{_fwhm_lo:.2f}, {_fwhm_hi:.2f}] px",
                    )

                _ax.set_xlabel(r"Instrumental magnitude $m_\mathrm{inst}$ [mag]")
                _ax.set_ylabel("FWHM [pixels]")
                _ax.invert_xaxis()
                _ax.legend(loc="best", frameon=False, fontsize=8)
                # Ensure y-axis spans at least 1 pixel and has >= 1px buffer
                # beyond the sigma-band boundary edges
                _ymin_auto, _ymax_auto = _ax.get_ylim()
                _ylo = _ymin_auto
                _yhi = _ymax_auto
                if np.isfinite(_fwhm_mad):
                    _ylo = min(_ylo, _fwhm_med - _fwhm_mad - 0.5)
                    _yhi = max(_yhi, _fwhm_med + _fwhm_mad + 0.5)
                if np.isfinite(_fwhm_lo):
                    _ylo = min(_ylo, _fwhm_lo - 1.0)
                if np.isfinite(_fwhm_hi):
                    _yhi = max(_yhi, _fwhm_hi + 1.0)
                if _yhi - _ylo < 1.0:
                    _ymid = (_yhi + _ylo) / 2.0
                    _ylo, _yhi = _ymid - 0.5, _ymid + 0.5
                _ax.set_ylim(_ylo, _yhi)
                safe_tight_layout(_fig)

                _plot_path = os.path.join(
                    os.path.dirname(fpath),
                    f"FWHM_vs_InstMag_{os.path.splitext(os.path.basename(fpath))[0]}{get_plot_ext(input_yaml)}",
                )
                _fig.savefig(
                    _plot_path,
                    dpi=150,
                    bbox_inches="tight",
                    facecolor=get_plot_color("figure_facecolor"),
                )
                plt.close(_fig)
                logging.info(
                    "Saved FWHM vs instrumental magnitude plot: %s",
                    os.path.basename(_plot_path),
                )
        except Exception as _e:
            logging.debug("FWHM vs inst_mag plot failed: %s", _e)
            if "_fig" in locals():
                plt.close(_fig)

        # =============================================================================
        # Supplement PSF pool from catalog AND detection-table sources
        # =============================================================================
        # In sparse fields or images with NaN borders, the SExtractor-detected PSF
        # pool may have too few valid sources (or all may fail with aperture_has_nan).
        # Two supplement frames are offered:
        #   - CatalogSources: photometric catalogue stars (already aperture-
        #     measured and border-filtered above)
        #   - FWHMSources: the cleaned SExtractor detection table, re-derived on
        #     the aligned image so it shares the build frame.  The catalogue only
        #     covers catalogued stars, so detected-but-uncatalogued sources across
        #     the image never reach the pool without this frame.  Detection
        #     enrichment is offered whenever a spatial grid is requested (per-cell
        #     density is what enables it) or the pool is below minimum.
        #
        # Quality filtering:
        #   - finite coords, positive flux, inside the image border
        #   - SNR >= psf_snr_min (default 10) to exclude low-S/N sources
        #   - Isolation check against ALL known sources (catalogue + detections
        #     + the raw detection table) to avoid blended cutouts corrupting the ePSF
        #   - Carry all useful columns (SNR, flux_AP, threshold, fwhm, flags,
        #     flux_radius, sharpness, elongation, peak_flux) so the PSF build
        #     can apply its full suite of quality cuts.
        _supp_frames = []
        if (
            CatalogSources is not None
            and len(CatalogSources) > 0
            and {"x_pix", "y_pix", "flux_AP"}.issubset(CatalogSources.columns)
        ):
            _supp_frames.append(("catalog", CatalogSources))
        _grid_requested = bool(input_yaml["photometry"].get("psf_spatial_grid", False))
        # Enrich whenever the pool is below the preferred star count, not
        # only at the hard minimum: downstream vetting (contamination,
        # off-centre, defect cuts) typically discards half the candidates,
        # so a pool just above min_psf_pool starves the ePSF build.
        _pool_starved = (
            psf_source_pool is not None and len(psf_source_pool) < preferred_psf_pool
        )
        if _grid_requested or _pool_starved:
            # The filtered detection table is re-derived on the aligned
            # image, and the raw detection table (stored on the config) is
            # the same frame; both reach detected-but-uncatalogued stars
            # the reference catalogue misses.  The raw table is widest:
            # its low-SNR/blended members are removed by the SNR and
            # isolation cuts below, and PSF.build() applies the rest.
            for _fname, _f in (
                ("detections", FWHMSources),
                (
                    "detections(raw)",
                    (input_yaml.get("photometry") or {}).get("last_raw_sex_catalog"),
                ),
            ):
                if (
                    _f is not None
                    and len(_f) > 0
                    and {"x_pix", "y_pix", "flux_AP"}.issubset(_f.columns)
                ):
                    _supp_frames.append((_fname, _f))

        if (
            psf_source_pool is not None
            and _supp_frames
            and (_pool_starved or _grid_requested)
        ):
            _psf_snr_min = float(phot_cfg.get("psf_snr_min", 10.0))
            _psf_iso_fwhm = float(phot_cfg.get("psf_isolation_radius_fwhm", 3.0))
            _hdr_fwhm = input_yaml.get("fwhm", 3.0)
            _iso_radius = _psf_iso_fwhm * float(_hdr_fwhm) if _hdr_fwhm > 0 else 15.0
            _supp_max_add = int(phot_cfg.get("psf_supplement_max_add", 800))

            # Neighbour tree over every known REAL source: catalogue +
            # detections + the unfiltered detection table, but only entries
            # with SNR >= psf_snr_min.  Sub-threshold detections are mostly
            # noise peaks; using them as neighbours would veto nearly every
            # candidate in a crowded field while adding no real protection
            # (their flux contribution is handled by per-cutout masking at
            # build time).  Positions are deduplicated at ~1 px so a source
            # present in several frames counts once.
            # Coalesce the S/N aliases consistently: "SNR" (AutoPhOT
            # aperture S/N) preferred, "snr" (SExtractor SNR_WIN) filling
            # gaps.  A first-match column pick can grab a NaN-heavy column
            # while a valid alias sits alongside.

            _nb_rows = []
            for _f in _supp_frames:
                _nb_rows.append(_f[1])
            _raw_cat = (input_yaml.get("photometry") or {}).get("last_raw_sex_catalog")
            if (
                _raw_cat is not None
                and len(_raw_cat) > 0
                and {"x_pix", "y_pix"}.issubset(_raw_cat.columns)
            ):
                _nb_rows.append(_raw_cat)
            _nb = pd.concat(
                [
                    f[["x_pix", "y_pix"]].assign(
                        _snr=(s if s is not None else pd.Series(np.nan, index=f.index))
                    )
                    for f, s in ((f, _coalesce_snr(f)) for f in _nb_rows)
                ],
                ignore_index=True,
            )
            _nb = _nb[np.isfinite(_nb["x_pix"]) & np.isfinite(_nb["y_pix"])]
            _nb_real = _nb[_nb["_snr"].isna() | (_nb["_snr"] >= _psf_snr_min)]
            _nb_xy = (
                _nb_real.assign(
                    _xr=_nb_real["x_pix"].round(), _yr=_nb_real["y_pix"].round()
                )
                .drop_duplicates(subset=["_xr", "_yr"])[["x_pix", "y_pix"]]
                .to_numpy(dtype=float)
            )
            from scipy.spatial import cKDTree

            _all_tree = cKDTree(_nb_xy) if len(_nb_xy) > 0 else None

            # Distance map to the nearest masked defect pixel.  The core
            # pool excludes sources within psf_defect_exclusion_fwhm x FWHM
            # of masked pixels (interpolated CRs, saturation, streaks, NaN);
            # supplement candidates get the same exclusion so a source
            # sitting on or beside a defect never reaches the pool via the
            # supplement path.
            _supp_def_dist = None
            _supp_def_r = (
                float(phot_cfg.get("psf_defect_exclusion_fwhm", 2.0)) * float(_hdr_fwhm)
                if np.isfinite(_hdr_fwhm) and _hdr_fwhm > 0
                else 0.0
            )
            if _supp_def_r > 0:
                _bad_px_s = np.zeros((height, width), dtype=bool)
                for _m in (cosmic_rays_mask, hardware_defects_mask):
                    if (
                        _m is not None
                        and np.ndim(_m) == 2
                        and np.shape(_m) == (height, width)
                    ):
                        _bad_px_s |= np.asarray(_m, dtype=bool)
                if np.any(_bad_px_s):
                    from scipy.ndimage import distance_transform_edt

                    _supp_def_dist = distance_transform_edt(~_bad_px_s)

            for _fname, _frame in _supp_frames:
                # Start with basic validity: finite coords, positive flux,
                # inside the image border (cutouts cannot extend past it).
                _cand = _frame[
                    np.isfinite(_frame["x_pix"])
                    & np.isfinite(_frame["y_pix"])
                    & np.isfinite(_frame["flux_AP"])
                    & (_frame["flux_AP"] > 0)
                    & (_frame["x_pix"] >= border)
                    & (_frame["x_pix"] < width - border)
                    & (_frame["y_pix"] >= border)
                    & (_frame["y_pix"] < height - border)
                ].copy()

                # SNR cut on the coalesced series: "SNR" (aperture S/N)
                # preferred, "snr" (SNR_WIN) filling gaps.
                _snr_ser = _coalesce_snr(_cand)
                if _snr_ser is not None:
                    _snr_ok = _snr_ser >= _psf_snr_min
                    _n_low_snr = int((~_snr_ok).sum())
                    if _n_low_snr > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d low-S/N sources (SNR < %.1f).",
                            _fname,
                            _n_low_snr,
                            _psf_snr_min,
                        )
                        _cand = _cand.loc[_snr_ok].copy()
                        _snr_ser = _snr_ser.loc[_cand.index]

                # Hard FWHM sanity gate on supplement candidates.  The
                # build's FWHM-consistency cut is keep-floor protected, so
                # in starved pools junk added here (hot pixels well below,
                # galaxies well above the image FWHM) survives it, drags the
                # pool-median FWHM off the true value, and fails the cutout
                # checks anyway.  Supplements are additions, so gate them
                # unconditionally; NaN fwhm stays (catalog frames lack the
                # column - those get cutout-level vetting in PSF.build()).
                _fwhm_col_s = next(
                    (c for c in ("fwhm", "FWHM") if c in _cand.columns), None
                )
                if _fwhm_col_s is not None and np.isfinite(_hdr_fwhm) and _hdr_fwhm > 0:
                    _fv_s = pd.to_numeric(_cand[_fwhm_col_s], errors="coerce")
                    _fv_lo = float(phot_cfg.get("psf_supplement_fwhm_min_frac", 0.5))
                    _fv_hi = float(phot_cfg.get("psf_supplement_fwhm_max_frac", 2.5))
                    _fwhm_ok = _fv_s.isna() | _fv_s.between(
                        _fv_lo * _hdr_fwhm,
                        _fv_hi * _hdr_fwhm,
                        inclusive="both",
                    )
                    _n_bad_fwhm = int((~_fwhm_ok).sum())
                    if _n_bad_fwhm > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d FWHM outliers "
                            "(outside [%.1f, %.1f] x image FWHM %.2f px).",
                            _fname,
                            _n_bad_fwhm,
                            _fv_lo,
                            _fv_hi,
                            float(_hdr_fwhm),
                        )
                        _cand = _cand.loc[_fwhm_ok].copy()
                        if _snr_ser is not None:
                            _snr_ser = _snr_ser.loc[_cand.index]

                # SExtractor-quality gates on supplement candidates.  The
                # raw-detection frame bypasses the filtering the detection
                # wrapper already applied, so its rejected sources (blends,
                # saturated, sharp spikes) would otherwise be re-admitted
                # unvetted.  Bounds mirror the relaxed detection-side cuts;
                # NaN values stay (catalog frames lack these columns and
                # get cutout-level vetting in PSF.build()).
                if "flags" in _cand.columns:
                    _fl_s = pd.to_numeric(_cand["flags"], errors="coerce")
                    _fl_ok = _fl_s.isna() | (_fl_s <= 2)
                    _n_flags = int((~_fl_ok).sum())
                    if _n_flags > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d flagged "
                            "sources (FLAGS > 2).",
                            _fname,
                            _n_flags,
                        )
                        _cand = _cand.loc[_fl_ok].copy()
                        if _snr_ser is not None:
                            _snr_ser = _snr_ser.loc[_cand.index]

                if "sharpness" in _cand.columns:
                    _sh_s = pd.to_numeric(_cand["sharpness"], errors="coerce")
                    _sh_ok = _sh_s.isna() | _sh_s.between(0.1, 1.2, inclusive="both")
                    _n_sharp = int((~_sh_ok).sum())
                    if _n_sharp > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d sources with "
                            "anomalous SHARPNESS (outside [0.1, 1.2]).",
                            _fname,
                            _n_sharp,
                        )
                        _cand = _cand.loc[_sh_ok].copy()
                        if _snr_ser is not None:
                            _snr_ser = _snr_ser.loc[_cand.index]

                # Peak-concentration gate: hot pixels and CR spikes put most
                # flux in 1-2 pixels (peak/flux_AP -> 1.0); real stars are
                # bounded by ~5x the Gaussian expectation for the image
                # FWHM.  Same adaptive cap as the build cut (incl. the 0.80
                # hard ceiling) but unconditional - these are additions.
                _pk_col_s = next(
                    (
                        c
                        for c in ("peak_flux", "FLUX_MAX", "peak")
                        if c in _cand.columns
                    ),
                    None,
                )
                if _pk_col_s is not None and np.isfinite(_hdr_fwhm) and _hdr_fwhm > 0:
                    _pk_exp_s = 1.0 / (2.0 * np.pi * (float(_hdr_fwhm) / 2.355) ** 2)
                    _pk_max_s = min(
                        0.80,
                        max(
                            float(phot_cfg.get("psf_peak_to_aperture_ratio_max", 0.0)),
                            min(0.5, 5.0 * _pk_exp_s),
                        ),
                    )
                    _pk_s = pd.to_numeric(_cand[_pk_col_s], errors="coerce")
                    # flux_AP is an e-/s rate on measured frames
                    # (catalog) but FLUX_AUTO in image units on
                    # detection tables, while peak_flux/FLUX_MAX is
                    # always image units.  maxPixel (peak e-/s) exists
                    # only on measured rows, so preferring it keeps the
                    # ratio unit-consistent per row.
                    if "maxPixel" in _cand.columns:
                        _mx_s = pd.to_numeric(_cand["maxPixel"], errors="coerce")
                        _pk_s = _mx_s.where(np.isfinite(_mx_s), _pk_s)
                    _ap_s = pd.to_numeric(_cand["flux_AP"], errors="coerce")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        _pk_ratio_s = np.where(
                            (_ap_s > 0) & np.isfinite(_pk_s) & np.isfinite(_ap_s),
                            _pk_s / _ap_s,
                            np.nan,
                        )
                    _pk_ok_s = pd.Series(_pk_ratio_s, index=_cand.index)
                    _pk_ok_s = _pk_ok_s.isna() | (_pk_ok_s <= _pk_max_s)
                    _n_peaky = int((~_pk_ok_s).sum())
                    if _n_peaky > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d peaky "
                            "non-stellar sources (peak/flux > %.3f; hot "
                            "pixels/CR spikes).",
                            _fname,
                            _n_peaky,
                            _pk_max_s,
                        )
                        _cand = _cand.loc[_pk_ok_s].copy()
                        if _snr_ser is not None:
                            _snr_ser = _snr_ser.loc[_cand.index]

                # Defect-proximity exclusion, same radius as the core pool:
                # a supplement source this close to a masked pixel has a
                # contaminated stamp that would only ever enter via the
                # build's keep-floor masking path.
                if _supp_def_dist is not None and len(_cand) > 0:
                    _cx_s = np.clip(np.rint(_cand["x_pix"]).astype(int), 0, width - 1)
                    _cy_s = np.clip(np.rint(_cand["y_pix"]).astype(int), 0, height - 1)
                    _def_ok = _supp_def_dist[_cy_s, _cx_s] > _supp_def_r
                    _n_def = int((~_def_ok).sum())
                    if _n_def > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d sources within "
                            "%.1f px of masked defect pixels.",
                            _fname,
                            _n_def,
                            _supp_def_r,
                        )
                        _cand = _cand.loc[_def_ok].copy()
                        if _snr_ser is not None:
                            _snr_ser = _snr_ser.loc[_cand.index]

                # Isolation: reject sources with a neighbour within iso_radius
                # in the densest available source list.  Sources closer than
                # ~2 px are the candidate's own entries (the same object can
                # appear in several frames at slightly different positions).
                if len(_cand) >= 2 and _all_tree is not None:
                    _valid_xy = _cand[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    _self_r = min(2.0, 0.5 * _iso_radius)
                    _n_iso = _all_tree.query_ball_point(
                        _valid_xy, r=_iso_radius, return_length=True
                    )
                    _n_self = _all_tree.query_ball_point(
                        _valid_xy, r=_self_r, return_length=True
                    )
                    _isolated = (np.asarray(_n_iso) - np.asarray(_n_self)) <= 0
                    _n_blended = int((~_isolated).sum())
                    if _n_blended > 0:
                        logging.info(
                            "PSF supplement (%s): excluding %d non-isolated sources "
                            "(neighbour within %.1f px = %.1f FWHM).",
                            _fname,
                            _n_blended,
                            _iso_radius,
                            _psf_iso_fwhm,
                        )
                        _cand = _cand.loc[_isolated].copy()

                if len(_cand) == 0:
                    continue
                logging.info(
                    "PSF pool: supplementing with %d quality-filtered %s sources "
                    "(SNR >= %.1f, isolated at %.1f FWHM).",
                    len(_cand),
                    _fname,
                    _psf_snr_min,
                    _psf_iso_fwhm,
                )
                # Carry the quality columns so PSF.build() can apply its cuts.
                _carry_cols = ["x_pix", "y_pix"]
                for _c in [
                    "flux_AP",
                    "flux_AP_err",
                    "SNR",
                    "snr",
                    "threshold",
                    "fwhm",
                    "peak_flux",
                    "maxPixel",
                    "flags",
                    "sharpness",
                    "roundness",
                    "ELONGATION",
                    "a",
                    "b",
                    "mu_max",
                    "flux_radius",
                    "RA",
                    "DEC",
                ]:
                    if _c in _cand.columns:
                        _carry_cols.append(_c)
                _supplement = _cand[_carry_cols].copy()

                # Fill missing sky coords from the aligned-image WCS.  The
                # matching stage refreshes x_pix/y_pix from RA/DEC via
                # all_world2pix; supplement rows without RA/DEC turn into
                # NaN there and are dropped wholesale, defeating the point
                # of supplementing (observed: 24/27 pool sources removed).
                if imageWCS is not None:
                    if "RA" not in _supplement.columns:
                        _supplement["RA"] = np.nan
                    if "DEC" not in _supplement.columns:
                        _supplement["DEC"] = np.nan
                    _ra_s = pd.to_numeric(_supplement["RA"], errors="coerce")
                    _dec_s = pd.to_numeric(_supplement["DEC"], errors="coerce")
                    _need_rd = ~np.isfinite(_ra_s) | ~np.isfinite(_dec_s)
                    if _need_rd.any():
                        try:
                            _rr_s, _dd_s = imageWCS.all_pix2world(
                                _supplement.loc[_need_rd, "x_pix"].to_numpy(
                                    dtype=float
                                ),
                                _supplement.loc[_need_rd, "y_pix"].to_numpy(
                                    dtype=float
                                ),
                                0,
                            )
                            _supplement.loc[_need_rd, "RA"] = np.asarray(
                                _rr_s, dtype=float
                            )
                            _supplement.loc[_need_rd, "DEC"] = np.asarray(
                                _dd_s, dtype=float
                            )
                        except Exception:
                            logging.debug(
                                "PSF supplement: could not derive RA/DEC "
                                "from pixel coords via image WCS.",
                                exc_info=True,
                            )

                # Avoid duplicates: skip supplements within 2 px of a pooled source.
                _existing_xy = (
                    psf_source_pool[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    if len(psf_source_pool) > 0
                    else np.empty((0, 2))
                )
                _supplement_xy = _supplement[["x_pix", "y_pix"]].to_numpy(dtype=float)
                _is_new = np.ones(len(_supplement), dtype=bool)
                if len(_existing_xy) > 0:
                    _tree = cKDTree(_existing_xy)
                    _dups, _ = _tree.query(_supplement_xy, k=1)
                    _is_new = _dups > 2.0
                _supp_snr = (
                    _snr_ser.loc[_supplement.index].to_numpy(dtype=float)
                    if _snr_ser is not None
                    else None
                )
                _supplement = _supplement.loc[_is_new].reset_index(drop=True)
                if _supp_snr is not None:
                    _supp_snr = _supp_snr[_is_new]

                # Bound pathological pools: keep the highest-SNR additions.
                if len(_supplement) > _supp_max_add and _supp_snr is not None:
                    _ord = np.argsort(_supp_snr)[::-1]
                    _supplement = _supplement.iloc[_ord[:_supp_max_add]]
                if len(_supplement) > 0:
                    psf_source_pool = pd.concat(
                        [psf_source_pool, _supplement], ignore_index=True
                    )
                    logging.info(
                        "PSF pool supplemented to %d sources.", len(psf_source_pool)
                    )
                    # A replenished pool may justify re-enabling PSF photometry.
                    if (
                        do_aperture_ONLY
                        and not input_yaml["photometry"].get(
                            "do_AperturePhotometry", False
                        )
                        and len(psf_source_pool) >= min_sources_for_psf
                    ):
                        do_aperture_ONLY = False
                        logging.info(
                            "PSF pool now has %d sources; re-enabling PSF photometry "
                            "(was in aperture-only mode due to insufficient SExtractor sources).",
                            len(psf_source_pool),
                        )

        # Sigma-clip the pool on FWHM once, post-supplement, so every
        # downstream consumer (ePSF build, SFFT matched-source list) sees
        # the same clean sample: extended galaxies and blends must not
        # anchor the PSF model or the kernel fit.  NaN/absent FWHM rows
        # are kept - they get cutout-level vetting in PSF.build().
        if (
            psf_source_pool is not None
            and len(psf_source_pool) >= 5
            and "fwhm" in psf_source_pool.columns
        ):
            try:
                from ..core.functions import fwhm_outlier_clip

                _pool_fwhm = pd.to_numeric(
                    psf_source_pool["fwhm"], errors="coerce"
                ).to_numpy(dtype=float)
                _fw_ok = np.isfinite(_pool_fwhm) & (_pool_fwhm > 0)
                if int(_fw_ok.sum()) >= 5:
                    _clip_sig = float(phot_cfg.get("psf_fwhm_clip_sigma", 2.5))
                    _rej, _pool_med, _ = fwhm_outlier_clip(_pool_fwhm, sigma=_clip_sig)
                    _n_rej = int(_rej.sum())
                    _min_keep = max(
                        3,
                        int(phot_cfg.get("psf_fwhm_clip_min_keep", 4)),
                    )
                    if _n_rej > 0:
                        if len(psf_source_pool) - _n_rej >= _min_keep:
                            psf_source_pool = psf_source_pool.iloc[
                                np.flatnonzero(~_rej)
                            ].reset_index(drop=True)
                            logging.info(
                                "PSF pool FWHM sigma-clip (%.1f sigma): "
                                "removed %d extended/CR-like outliers "
                                "(%d kept, median FWHM=%.2f px).",
                                _clip_sig,
                                _n_rej,
                                len(psf_source_pool),
                                _pool_med,
                            )
                        else:
                            logging.debug(
                                "Skipping PSF pool FWHM clip: would leave "
                                "%d sources (< %d).",
                                len(psf_source_pool) - _n_rej,
                                _min_keep,
                            )
            except Exception as _clip_err:
                logging.debug("PSF pool FWHM clip failed: %s", _clip_err)

        # The banner is printed after the supplement step so the gate sees
        # the post-supplement do_aperture_ONLY (a replenished pool may have
        # re-enabled PSF photometry).
        if not do_aperture_ONLY or prepare_template:
            log_status(border_msg("PSF model", body="-"))

        # By default, build the ePSF from the aligned image to ensure the PSF model
        # matches the data it will be applied to. This avoids PSF shape mismatches when
        # resampling changes pixel scale or introduces distortion.
        # To build from the original (pre-alignment) image instead (to avoid interpolation
        # artifacts in the PSF model itself), set psf_build_from_aligned=False.
        epsf_model = None
        # Provenance of the PSF model actually used: "epsf" or
        # "gridded-epsf-NxM" (empirical, from image sources; suffixed
        # "-understaffed" when the pool was below the normal floor),
        # "analytic-composite"/"analytic-moffat" (composite Moffat
        # fitted to the sparse pool) / "analytic-canonical" (no usable
        # fit; profile built from the image FWHM alone),
        # or "none" (aperture-only). Written to the Output CSV so model
        # provenance is never silent in the data products.
        psf_model_kind = "none"
        PSFSources = None
        build_from_aligned = bool(phot_cfg.get("psf_build_from_aligned", True))
        _user_forced_ap_only = bool(
            input_yaml["photometry"].get("do_AperturePhotometry", False)
        )
        # A pool below min_sources_for_psf cannot fill an oversampled ePSF
        # grid, but build() already degrades to a flagged 1x understaffed
        # model internally; psf_build_min_stars is the floor below which
        # even that attempt is skipped for the analytic fallback.
        psf_build_min_stars = max(1, int(phot_cfg.get("psf_build_min_stars", 2)))
        # The empirical ePSF is always attempted first, down to
        # psf_build_min_stars: the analytic model is the last-resort
        # deliverable for a failed build, not a substitute for small
        # pools.  psf_empirical_min_stars still applies INSIDE the build,
        # where it gates analytic delivery when the empirical attempt
        # fails on a thin pool (or demonstrably loses to it).
        psf_build_gate_stars = psf_build_min_stars
        if (
            not build_from_aligned
            and template_available
            and science_path_original != fpath
            and os.path.exists(science_path_original)
            and (not do_aperture_ONLY or prepare_template)
            and psf_source_pool is not None
            and len(psf_source_pool) >= psf_build_gate_stars
        ):
            try:
                image_orig, header_orig = get_image_and_header(science_path_original)
                result_orig = bg_remover.remove(
                    image_orig,
                    header=header_orig,
                    plot=False,
                    fwhm=ImageFWHM,
                    galaxies=variable_sources,
                    mask_simbad_galaxies=True,
                )
                # Same delivered-weight fold as the main pass: this RMS
                # feeds the ePSF error model on the original-resolution
                # grid, which is the delivered weight's native grid.
                _orig_rms = np.asarray(result_orig["background_rms"], dtype=np.float32)
                _folded = external_weight_to_rms(
                    input_yaml.get("science_extweight"),
                    _orig_rms,
                    header_orig,
                )
                if _folded is not None:
                    result_orig["background_rms"] = _folded
                # Map the PSF source pool from current image pixels -> sky -> original image pixels.
                # Do not mix IsolatedSources and psf_source_pool here because they can differ
                # in length after optimum-radius filtering.
                wcs_orig = get_wcs(header_orig)
                psf_sources_orig = psf_source_pool.copy()
                finite_xy = np.isfinite(
                    psf_sources_orig["x_pix"].to_numpy(dtype=float)
                ) & np.isfinite(psf_sources_orig["y_pix"].to_numpy(dtype=float))
                psf_sources_orig = psf_sources_orig.loc[finite_xy].copy()
                # Use origin=0 for consistent 0-based indexing (matching numpy arrays)
                ra_pool, dec_pool = imageWCS.all_pix2world(
                    psf_sources_orig["x_pix"].to_numpy(dtype=float),
                    psf_sources_orig["y_pix"].to_numpy(dtype=float),
                    0,
                )
                x_orig, y_orig = wcs_orig.all_world2pix(ra_pool, dec_pool, 0)
                psf_sources_orig["x_pix"] = x_orig
                psf_sources_orig["y_pix"] = y_orig
                h_orig, w_orig = image_orig.shape
                border_orig = int(np.ceil(scale)) if scale else 10
                in_bounds = (
                    (psf_sources_orig["x_pix"] >= border_orig)
                    & (psf_sources_orig["x_pix"] < w_orig - border_orig)
                    & (psf_sources_orig["y_pix"] >= border_orig)
                    & (psf_sources_orig["y_pix"] < h_orig - border_orig)
                )
                psf_sources_orig = psf_sources_orig.loc[
                    in_bounds
                    & np.isfinite(psf_sources_orig["x_pix"])
                    & np.isfinite(psf_sources_orig["y_pix"])
                ].reset_index(drop=True)
                if len(psf_sources_orig) == 0:
                    logging.warning(
                        "No linearity/optimum-checked sources fall on original image; skipping PSF build from original."
                    )
                else:
                    logging.info(
                        f"Building PSF from original image using {len(psf_sources_orig)} sources that passed linearity and optimum-aperture checks."
                    )
                    # A gridded ePSF's cell fiducials live in the detector
                    # frame of the image it was built on; building on the
                    # pre-alignment original while fitting on the aligned
                    # image would mis-map cells.  Force the single ePSF here.
                    _orig_yaml = dict(input_yaml)
                    _orig_phot = dict(input_yaml.get("photometry") or {})
                    if _orig_phot.get("psf_spatial_grid"):
                        _orig_phot["psf_spatial_grid"] = False
                        logging.info(
                            "psf_spatial_grid disabled for build-from-original: "
                            "grid fiducials would be in the wrong frame after "
                            "alignment. Building a single ePSF."
                        )
                    _orig_yaml["photometry"] = _orig_phot
                    _psf_builder = PSF(
                        image=image_orig,
                        input_yaml=_orig_yaml,
                    )
                    epsf_model, PSFSources = _psf_builder.build(
                        psfSources=psf_sources_orig,
                        mask=result_orig["hardware_defects_mask"],
                        spike_mask=result_orig.get("maximask_spike_mask"),
                        background_rms=result_orig["background_rms"],
                    )
                    # Release the original full-resolution image immediately after
                    # PSF build - it is no longer needed and can be ~64MB.
                    del image_orig, result_orig
                    if epsf_model is not None:
                        psf_model_kind = getattr(_psf_builder, "psf_model_kind", "epsf")
                        if getattr(_psf_builder, "psf_ensemble_understaffed", False):
                            psf_model_kind += "-understaffed"
                        if getattr(_psf_builder, "psf_grid_underresolved", False):
                            psf_model_kind += "-underresolved"
                        if do_aperture_ONLY and not _user_forced_ap_only:
                            do_aperture_ONLY = False
                            logging.info(
                                "Re-enabling PSF photometry: understaffed "
                                "ePSF built from %d pool stars "
                                "(low-confidence).",
                                len(psf_sources_orig),
                            )
                        logging.info(
                            "PSF built from original (pre-alignment) science image to avoid resampling degradation."
                        )
            except Exception as e:
                log_exception(
                    e,
                    "PSF build from original image failed; falling back to aligned image.",
                )
                epsf_model, PSFSources = None, None

        # Build the PSF from the current (possibly aligned) image when the
        # build-from-original path did not produce a model.  Sparse fields
        # reach this gate with do_aperture_ONLY still set (the early
        # <min_sources_for_psf branch) - the build attempt is still made
        # down to psf_build_gate_stars unless the user forced aperture-only.
        _n_pool = 0 if psf_source_pool is None else len(psf_source_pool)
        if (
            epsf_model is None
            and _n_pool < psf_build_gate_stars
            and not _user_forced_ap_only
            and bool(phot_cfg.get("psf_analytic_fallback", True))
        ):
            logging.info(
                "PSF pool has %d sources < build floor %d; no empirical "
                "ePSF attempt is possible -- the analytic "
                "composite-Moffat fit is the fallback.",
                _n_pool,
                psf_build_gate_stars,
            )
        if (
            (not do_aperture_ONLY or prepare_template or not _user_forced_ap_only)
            and epsf_model is None
            and psf_source_pool is not None
            and len(psf_source_pool) >= psf_build_gate_stars
        ):
            if build_from_aligned:
                logging.info(
                    "Building PSF from aligned image (psf_build_from_aligned=True)."
                )
            try:
                Calibrate_Catalog = Catalog(input_yaml=input_yaml)
                _psf_builder = PSF(
                    image=image,
                    input_yaml=input_yaml,
                )
                epsf_model, PSFSources = _psf_builder.build(
                    psfSources=psf_source_pool,
                    mask=hardware_defects_mask,
                    spike_mask=maximask_spike_mask,
                    background_rms=background_rms,
                )
                if epsf_model is not None:
                    psf_model_kind = getattr(_psf_builder, "psf_model_kind", "epsf")
                    if getattr(_psf_builder, "psf_ensemble_understaffed", False):
                        # Sub-threshold pools give a usable but
                        # low-confidence 1x model; mark the provenance so
                        # it is not read as a full ePSF downstream.
                        psf_model_kind += "-understaffed"
                    if getattr(_psf_builder, "psf_grid_underresolved", False):
                        # The kept rung sits below ~4 grid points per FWHM
                        # (photutils oversampling >= 4/FWHM guideline) -
                        # the model cannot resolve the core.
                        psf_model_kind += "-underresolved"
                    if do_aperture_ONLY and not _user_forced_ap_only:
                        # A sparse-field run reaches the build with
                        # aperture-only still set; a produced model is
                        # still worth fitting.
                        do_aperture_ONLY = False
                        logging.info(
                            "Re-enabling PSF photometry: understaffed ePSF "
                            "built from %d pool stars (low-confidence).",
                            len(psf_source_pool),
                        )
                if epsf_model is None:
                    logging.warning(
                        "PSF build returned no model (e.g. insufficient isolated stars); continuing with aperture-only."
                    )
                    do_aperture_ONLY = True
                    PSFSources = None
            except Exception as e:
                log_exception(
                    e,
                    "PSF build failed (e.g. lack of isolated stars); continuing with aperture-only photometry.",
                )
                epsf_model = None
                PSFSources = None
                do_aperture_ONLY = True

        # Sparse-field analytic fallback: when no empirical model exists
        # (pool below the build floor, or the build itself failed) fit a
        # composite Moffat to whatever pool cutouts remain.  On oversampled
        # data an analytic profile loses little to an ePSF, and a model of
        # any kind restores PSF-fit positions/fluxes plus the AP-vs-PSF
        # zeropoint cross-check.  psf_model_kind marks it analytic so the
        # products never read it as an empirical ePSF.
        if (
            epsf_model is None
            and not _user_forced_ap_only
            and bool(phot_cfg.get("psf_analytic_fallback", True))
        ):
            try:
                from ..photometry.psf import _analytic_psf_stamp

                _an_beta = max(1.1, float(phot_cfg.get("psf_init_moffat_beta", 4.765)))
                _an_fwhm = _analytic_fallback_fwhm(ImageFWHM)
                if _an_fwhm is None:
                    logging.warning(
                        "Analytic PSF fallback skipped: image FWHM is not "
                        "finite (%s); continuing aperture-only.",
                        ImageFWHM,
                    )
                else:
                    _an_fwhm = max(1.0, _an_fwhm)
                    try:
                        _an_gain = float(resolve_gain_e_per_adu(None, input_yaml))
                    except Exception as _e:
                        logging.debug(
                            "Could not resolve gain for analytic-PSF noise "
                            "model; assuming 1.0 e-/ADU: %s",
                            _e,
                        )
                        _an_gain = 1.0
                    if not np.isfinite(_an_gain) or _an_gain <= 0:
                        _an_gain = 1.0
                    _an_cutout = int(2 * np.ceil(6.0 * _an_fwhm) + 1)
                    _an_stars = _analytic_star_cutouts(
                        image,
                        psf_source_pool,
                        _an_cutout,
                        mask=hardware_defects_mask,
                    )
                    epsf_model, _ = _analytic_psf_stamp(
                        _an_fwhm,
                        1,
                        _an_cutout,
                        _an_beta,
                        stars=_an_stars if _an_stars else None,
                        phot_cfg=phot_cfg,
                        gain=_an_gain,
                    )
                    if epsf_model is not None and _an_stars:
                        # One or two stars cannot constrain the wing slope: the
                        # fit can land on the beta bound and return a model far
                        # off the measured image FWHM, which then biases the
                        # fitted fluxes.  The wide discard band is the right
                        # gate here - a sparse-field Moffat fit reads ~10-15%
                        # narrower than the empirical FWHM without being
                        # degenerate; outside it the canonical composite at
                        # the measured FWHM is the honest model.
                        from ..photometry.psf import measure_epsf_fwhm_native

                        _an_meas = measure_epsf_fwhm_native(
                            np.asarray(epsf_model.data, dtype=float), 1
                        )
                        _an_lo = (
                            float(phot_cfg.get("psf_epsf_fwhm_discard_min_frac", 0.6))
                            * _an_fwhm
                        )
                        _an_hi = (
                            float(phot_cfg.get("psf_epsf_fwhm_discard_max_frac", 2.0))
                            * _an_fwhm
                        )
                        if not (_an_lo <= _an_meas <= _an_hi):
                            logging.warning(
                                "Analytic PSF fit landed at FWHM=%.2f px "
                                "(image FWHM=%.2f px) on %d stars; using the "
                                "canonical composite at the measured FWHM.",
                                _an_meas,
                                _an_fwhm,
                                len(_an_stars),
                            )
                            epsf_model, _ = _analytic_psf_stamp(
                                _an_fwhm,
                                1,
                                _an_cutout,
                                _an_beta,
                                stars=None,
                                phot_cfg=phot_cfg,
                                ellipticity=getattr(
                                    epsf_model, "_autophot_ellipticity", None
                                ),
                                gain=_an_gain,
                            )
                    if epsf_model is not None:
                        _an_n = 0 if _an_stars is None else len(_an_stars)
                        psf_model_kind = getattr(
                            epsf_model, "_autophot_kind", "analytic-moffat"
                        )
                        PSFSources = None
                        do_aperture_ONLY = False
                        if getattr(epsf_model, "_autophot_fitted", False):
                            logging.warning(
                                "PSF model: analytic composite-Moffat fitted "
                                "on %d pool stars (FWHM=%.2f px); empirical "
                                "ePSF unavailable - PSF photometry is "
                                "low-confidence.",
                                len(
                                    getattr(
                                        epsf_model, "_autophot_star_fits", None
                                    )
                                    or []
                                ),
                                _an_fwhm,
                            )
                        else:
                            logging.warning(
                                "PSF model: canonical composite-Moffat at "
                                "the image FWHM=%.2f px (%d pool cutouts, "
                                "no usable fit); empirical ePSF unavailable "
                                "- PSF photometry is low-confidence.",
                                _an_fwhm,
                                _an_n,
                            )
                        # Composite-model diagnostic: per-star cutouts and
                        # residuals plus the component breakdown - the main
                        # visual check on what the analytic fit actually did.
                        try:
                            from ..core.plotting_utils import get_plot_ext
                            from ..photometry.psf import plot_analytic_psf

                            _an_png = os.path.join(
                                write_dir,
                                f"PSF_Analytic_{os.path.splitext(base_filename)[0]}"
                                f"{get_plot_ext(input_yaml)}",
                            )
                            plot_analytic_psf(
                                epsf_model,
                                stars=_an_stars,
                                fwhm_native=_an_fwhm,
                                snr_min=float(
                                    phot_cfg.get("psf_analytic_min_snr", 5.0)
                                ),
                                save_path=_an_png,
                            )
                        except Exception as _an_plot_err:
                            logging.warning(
                                "Analytic PSF diagnostic plot failed: %s",
                                _an_plot_err,
                            )
            except Exception as _an_err:
                epsf_model = None
                log_exception(
                    _an_err,
                    "Analytic PSF fallback failed; continuing aperture-only.",
                )

        # Every attempted build reports its own verdict (STATUS one-liner on
        # success, warning on failure); a build skipped because the pool is
        # below the minimum would otherwise leave the section empty.
        if (
            (not do_aperture_ONLY or prepare_template or not _user_forced_ap_only)
            and epsf_model is None
            and (psf_source_pool is None or len(psf_source_pool) < psf_build_gate_stars)
        ):
            log_result(
                "[SKIP] no PSF model (pool has %d sources; need >= %d for an "
                "empirical build%s)",
                0 if psf_source_pool is None else len(psf_source_pool),
                psf_build_gate_stars,
                "; analytic fallback unavailable"
                if not bool(phot_cfg.get("psf_analytic_fallback", True))
                else "",
            )

        # Log PSF roundness and run PSF fit on catalog when we have an ePSF (from original or current image).
        if not do_aperture_ONLY or prepare_template:
            log_status(border_msg("PSF photometry on catalog sources", body="-"))
            if PSFSources is not None and "roundness" in PSFSources.columns:
                roundness = PSFSources["roundness"]
                from astropy.stats import mad_std

                mean_roundness, median_roundness, std_roundness = sigma_clipped_stats(
                    roundness,
                    sigma=3.0,
                    cenfunc=np.nanmedian,
                    stdfunc=mad_std,
                )
                logging.info(
                    f"PSF sources roundness: {mean_roundness:.2f} +/- {std_roundness:.2f}"
                )
            if not epsf_model:
                log_result("[SKIP] no PSF model available")
                do_aperture_ONLY = True
                PSFSources = None
            else:
                if CatalogSources is None or len(CatalogSources) == 0:
                    logging.warning(
                        "Skipping PSF photometry on catalog sources: no catalog sources available."
                    )
                else:
                    CatalogSources = PSF(
                        image=image,
                        input_yaml=input_yaml,
                    ).fit(
                        epsf_model=epsf_model,
                        sources=CatalogSources,
                        plotTarget=False,
                        ignore_sources=variable_sources,
                        background_rms=background_rms,
                        iterative=False,
                        mask=hardware_defects_mask,
                    )
                    # Failed fits leave flux_PSF NaN; report the yield so the
                    # section always shows a result at normal verbosity.
                    if (
                        CatalogSources is not None
                        and "flux_PSF" in CatalogSources.columns
                    ):
                        _n_psf_fit = int(
                            np.isfinite(
                                pd.to_numeric(
                                    CatalogSources["flux_PSF"], errors="coerce"
                                )
                            ).sum()
                        )
                    else:
                        _n_psf_fit = 0
                    log_result(
                        "[OK] %d of %d catalog sources fitted",
                        _n_psf_fit,
                        0 if CatalogSources is None else len(CatalogSources),
                    )
                    # Diagnostic plot: WCS catalog position vs PSF fitted position
                    try:
                        makePlots = Plot(input_yaml=input_yaml)
                        makePlots.plot_wcs_vs_psf_offset(
                            CatalogSources, imageWCS=imageWCS
                        )
                    except Exception as exc:
                        logging.warning("WCS vs PSF offset plot failed: %s", exc)

        # =============================================================================
        # Zeropoint Calculation
        # =============================================================================
        begin_stage("Zeropoint and color terms")

        Calibrate_Catalog = Catalog(input_yaml=input_yaml)
        GetZeropoint = Zeropoint(input_yaml=input_yaml)

        # Flag calibrators whose photometric footprint overlaps masked
        # defects (trails, bad columns, saturated bleed, MaxiMask classes).
        # Zeropoint.clean() drops flagged rows for the fit; the flag is kept
        # on the full catalog written to the CALIB file for transparency.
        if (
            CatalogSources is not None
            and len(CatalogSources) > 0
            and {"x_pix", "y_pix"}.issubset(CatalogSources.columns)
            and hardware_defects_mask is not None
            and np.ndim(hardware_defects_mask) == 2
        ):
            try:
                _zp_cfg = input_yaml.get("zeropoint", {}) or {}
                _zp_def_fwhm = float(_zp_cfg.get("defect_exclusion_fwhm", 2.0))
                _zp_def_r = _zp_def_fwhm * float(ImageFWHM)
                if _zp_def_r > 0:
                    _xy = CatalogSources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    _def_dist = _psf_mask_distances(
                        np.asarray(image), hardware_defects_mask, _xy
                    )
                    CatalogSources = CatalogSources.copy()
                    CatalogSources["defect_flag"] = _def_dist <= _zp_def_r
                    _n_def = int(CatalogSources["defect_flag"].sum())
                    if _n_def:
                        logging.info(
                            "Flagged %d catalog sources within %.1f px (%.2f FWHM) "
                            "of masked pixels; they are excluded from the ZP fit "
                            "unless the sparse-pool floor applies.",
                            _n_def,
                            _zp_def_r,
                            _zp_def_fwhm,
                        )
            except Exception as e:
                logging.warning("Defect-overlap flagging failed: %s", e)

        # Preserve the full measured catalog for writing to the CALIB file.
        # GetZeropoint.clean() applies strict quality cuts that are appropriate
        # for ZP fitting but would silently drop many sources from the output.
        CatalogSources_for_calib = (
            CatalogSources.copy() if CatalogSources is not None else None
        )

        # Remove known variable sources from the calibration catalog before
        # fitting the zeropoint.  Variable stars (Cepheids, RR Lyr, CVs, etc.)
        # have brightness that changes with time, so their measured flux on
        # the science image will not match the reference catalog magnitude,
        # introducing scatter and bias into the ZP fit.
        if (
            CatalogSources is not None
            and len(CatalogSources) > 0
            and variable_sources is not None
            and len(variable_sources) > 0
            and {"x_pix", "y_pix"}.issubset(CatalogSources.columns)
            and {"x_pix", "y_pix"}.issubset(variable_sources.columns)
        ):
            zp_cfg = input_yaml.get("zeropoint", {}) or {}
            var_match_radius = float(
                zp_cfg.get("variable_source_match_radius_pix", 5.0)
            )
            n_before = len(CatalogSources)
            CatalogSources = cross_match_sources(
                CatalogSources, variable_sources, match_radius_pix=var_match_radius
            )
            n_removed = n_before - len(CatalogSources)
            if n_removed > 0:
                logging.info(
                    "Removed %d catalog sources matching known variable sources "
                    "(match radius=%.1f px); %d sources remain for ZP calibration.",
                    n_removed,
                    var_match_radius,
                    len(CatalogSources),
                )
            else:
                logging.debug(
                    "No catalog sources matched known variable sources (radius=%.1f px).",
                    var_match_radius,
                )

        CatalogSources = GetZeropoint.clean(sources=CatalogSources)

        # Drop non-linear/saturated catalog sources before the ZP fit.
        if CatalogSources is not None and len(CatalogSources) > 0:
            try:
                CatalogSources, linearity_params, saturation_range = (
                    Calibrate_Catalog.check_saturation_range(CatalogSources)
                )
                intercept = linearity_params.get("intercept", 0)
                intercept_err = linearity_params.get("intercept_error", 0)
                intercept_str = f"{intercept:.3f}" if np.isfinite(intercept) else "N/A"
                intercept_err_str = (
                    f"{intercept_err:.3f}" if np.isfinite(intercept_err) else "N/A"
                )
                logging.info(
                    f"Catalog linearity check: {linearity_params.get('n_inliers', 0)} linear sources, "
                    f"ZP={intercept_str} +/- {intercept_err_str}"
                )
            except Exception as linearity_exc:
                logging.warning(
                    "Catalog linearity check failed: %s, proceeding with all sources",
                    linearity_exc,
                )

        # When using a Gaia custom catalog built from user transmission curves
        # (catalog.transmission_curve_map / custom throughputs), the catalog photometric system
        # already incorporates the effective bandpasses. In that case, a
        # separate empirical color-term correction is usually unnecessary and
        # can even add extra noise when the color coverage is limited.
        use_custom_throughputs = False
        try:
            cat_cfg = input_yaml.get("catalog") or {}
            curve_map_cfg = cat_cfg.get("transmission_curve_map")
            resolved_use_catalog = (
                str(
                    Calibrate_Catalog._resolve_catalog_for_filter(
                        cat_cfg.get("use_catalog", None)
                    )
                    or ""
                )
                .strip()
                .lower()
            )
            use_custom_throughputs = (
                bool(curve_map_cfg) and resolved_use_catalog == "custom"
            )
        except Exception as _e:
            logging.debug(
                "Could not resolve transmission-curve config; disabling "
                "custom throughputs: %s",
                _e,
            )
            use_custom_throughputs = False

        photo_cfg = input_yaml.get("photometry", {})
        apply_colorterms = bool(photo_cfg.get("apply_colorterms", False))

        if use_custom_throughputs:
            logging.info(
                "Using Gaia custom catalog via catalog.transmission_curve_map (custom throughputs); "
                "disabling zeropoint color correction."
            )
            ImageColorTerm, ImageColorTermError = None, None
            color_coeffs, color_coeff_errors = None, None
            n_segments = 1
        elif not apply_colorterms:
            logging.info(
                "Color term correction disabled (photometry.apply_colorterms=False); "
                "the zeropoint is anchored to the field-star locus. For targets whose "
                "SED differs from that locus (e.g. hot/emission-line transients), "
                "magnitudes carry an unmodelled bandpass term C*(color_target - "
                "color_locus) that is time-variable as the target color evolves - "
                "use catalog.transmission_curve_map (Gaia XP through the measured "
                "bandpass) or an external S-correction for publication-critical "
                "absolute photometry."
            )
            ImageColorTerm, ImageColorTermError = None, None
            color_coeffs, color_coeff_errors = None, None
            n_segments = 1
        else:
            logging.info(
                "Color term correction requested (photometry.apply_colorterms=True); "
                "measuring the color term (applied only if well measured)."
            )
            phot_cfg = input_yaml.get("photometry", {}) or {}
            n_segments = int(phot_cfg.get("color_term_n_segments", 1))

            color_coeffs, color_coeff_errors = GetZeropoint.fit_color_term(
                catalog=CatalogSources
            )

            if has_non_finite(color_coeffs):
                color_coeffs, color_coeff_errors = None, None
                n_segments = 1  # Fallback to no color term
            else:
                # Extract slope for backwards compatibility with existing code
                if n_segments > 1:
                    _sl = (
                        color_coeffs[1]
                        if isinstance(color_coeffs, (tuple, list))
                        and len(color_coeffs) > 1
                        else None
                    )
                    if isinstance(_sl, (tuple, list, np.ndarray)) and len(_sl) > 0:
                        # Piecewise linear: (breakpoints, slopes, intercept).
                        ImageColorTerm = _sl[0]  # First slope
                        ImageColorTermError = (
                            color_coeff_errors[1][0]
                            if color_coeff_errors is not None
                            and len(color_coeff_errors) > 1
                            else None
                        )
                    else:
                        # fit_color_term re-routed to the polynomial path
                        # (flat (intercept, slope) pair, e.g. too few
                        # sources for a piecewise fit) - normalise
                        # n_segments to the format actually returned.
                        logging.info(
                            "Piecewise color-term fit fell back to linear; "
                            "using the polynomial-format coefficients."
                        )
                        n_segments = 1
                        ImageColorTerm = _sl
                        ImageColorTermError = (
                            color_coeff_errors[1]
                            if (
                                color_coeff_errors is not None
                                and len(color_coeff_errors) > 1
                            )
                            else None
                        )
                else:
                    # fit_color_term can return a scalar or wrong arity when very few stars remain.
                    if (
                        not isinstance(color_coeffs, (tuple, list))
                        or len(color_coeffs) < 2
                    ):
                        logging.warning(
                            "Color term fit returned unexpected coefficients %r; disabling color term.",
                            color_coeffs,
                        )
                        color_coeffs, color_coeff_errors = None, None
                        n_segments = 1
                        ImageColorTerm, ImageColorTermError = None, None
                    else:
                        ImageColorTerm = color_coeffs[1]
                        ImageColorTermError = (
                            color_coeff_errors[1]
                            if color_coeff_errors is not None
                            else None
                        )

            # A rejected fit returns zero coefficients; normalize to None so
            # downstream code and has_color_term metadata record "no
            # correction" rather than applying a zero slope.
            if color_coeffs is not None:
                if n_segments > 1:
                    _slopes = np.asarray(color_coeffs[1], dtype=float)
                    _zero_term = bool(np.all(np.abs(_slopes) < 1e-9))
                else:
                    _zero_term = abs(float(color_coeffs[1])) < 1e-9
                if _zero_term:
                    logging.info(
                        "Color term fit did not produce a usable correction; "
                        "using the uncorrected zeropoint fit."
                    )
                    color_coeffs, color_coeff_errors = None, None
                    n_segments = 1
                    ImageColorTerm, ImageColorTermError = None, None

        fit_mode = "piecewise" if n_segments > 1 else "polynomial"
        CatalogSources, image_zeropoint = GetZeropoint.fit_zeropoint(
            catalog=CatalogSources,
            fixed_color_coeffs=color_coeffs,
            fixed_color_coeff_errors=color_coeff_errors,
            fit_mode=fit_mode,
            n_segments=n_segments,
        )

        _zp_rows = []
        for _m in ("AP", "PSF"):
            _zpd = (
                image_zeropoint.get(_m) if isinstance(image_zeropoint, dict) else None
            )
            if not _zpd or "zeropoint" not in _zpd:
                continue
            _slope = _zpd.get("free_slope", np.nan)
            _zp_val = _fmt3(_zpd.get("zeropoint"))
            _zp_err = _fmt3(_zpd.get("zeropoint_error"))
            _zp_rows.append(
                [
                    _m,
                    _zp_val if _zp_err == "-" else f"{_zp_val} +/- {_zp_err}",
                    _fmt3(_zpd.get("zeropoint_scatter")),
                    str(int(_zpd.get("n_sources", 0) or 0)),
                    (
                        f"{float(_slope):.4f}"
                        if np.isfinite(_slope if _slope is not None else np.nan)
                        else "-"
                    ),
                ]
            )
        if _zp_rows:
            _zp_sys = locals().get("_ref_magsys", "")
            log_status(
                ascii_table(
                    f"Zeropoint ({_zp_sys})" if _zp_sys else "Zeropoint",
                    ["Method", "ZP +/- err", "Scatter", "N cal", "Slope"],
                    _zp_rows,
                    width=90,
                )
            )

        for m in image_zeropoint.keys():
            try:
                zp_val = image_zeropoint[m].get("zeropoint", np.nan)
                zp_err = image_zeropoint[m].get("zeropoint_error", np.nan)

                # FITS headers cannot store NaN reliably for scalar values.
                if np.isfinite(zp_val):
                    header[f"ZP_{m}"] = float(zp_val)
                else:
                    logging.warning(
                        "%s zeropoint is not finite; writing 'unknown' to header.",
                        m,
                    )
                    header[f"ZP_{m}"] = "unknown"

                if np.isfinite(zp_err):
                    header[f"ZP_{m}_e"] = float(zp_err)
                else:
                    header[f"ZP_{m}_e"] = "unknown"

                # Inlier scatter (sigma of catalog - instrumental deltas):
                # the dispersion the mean-error ZP_<m>_e is derived from.
                _zp_scat = image_zeropoint[m].get("zeropoint_scatter", np.nan)
                if np.isfinite(_zp_scat):
                    header[f"ZP_{m}_SCAT"] = float(_zp_scat)

                # Effective calibrator count after the spatial
                # block-bootstrap correction; absent when positions are
                # unavailable or the field is too small to partition.
                _zp_neff = image_zeropoint[m].get("n_eff", np.nan)
                if np.isfinite(_zp_neff):
                    header[f"ZP_{m}_NEFF"] = float(_zp_neff)

                # Shared-inlier AP-to-PSF scale bridge: flux_PSF is
                # normalised on the ePSF cutout while flux_AP stops at
                # the science aperture, so this measured offset (written
                # once per method) is the image-consistent way to
                # reconcile the two scales.
                _off = image_zeropoint[m].get("ap_psf_offset", np.nan)
                if np.isfinite(_off):
                    header["ZP_APSFOFF"] = float(_off)
                    _off_e = image_zeropoint[m].get("ap_psf_offset_err", np.nan)
                    if np.isfinite(_off_e):
                        header["ZP_APSFOFF_E"] = float(_off_e)
            except Exception as e:
                log_exception(e, f"Issue with {m} zeropoint")
                header[f"ZP_{m}"] = "unknown"
                header[f"ZP_{m}_e"] = "unknown"

        if len(variable_sources) > 0:
            try:
                # quiet=True returns NaN at non-converging SIP inverses
                # instead of raising NoConvergence.
                try:
                    xpix_variable_sources, ypix_variable_sources = (
                        imageWCS.all_world2pix(
                            variable_sources["RA"].values,
                            variable_sources["DEC"].values,
                            wcs_origin,
                            quiet=True,
                        )
                    )
                except TypeError:
                    xpix_variable_sources, ypix_variable_sources = (
                        imageWCS.all_world2pix(
                            variable_sources["RA"].values,
                            variable_sources["DEC"].values,
                            wcs_origin,
                        )
                    )
                variable_sources["x_pix"] = xpix_variable_sources
                variable_sources["y_pix"] = ypix_variable_sources
                _conv_ok = np.isfinite(xpix_variable_sources) & np.isfinite(
                    ypix_variable_sources
                )
                if not _conv_ok.all():
                    logging.info(
                        "Dropped %d/%d variable sources with non-convergent "
                        "WCS distortion inversion.",
                        int((~_conv_ok).sum()),
                        len(variable_sources),
                    )
                    variable_sources = variable_sources[_conv_ok]
            except Exception as e:
                logging.warning(
                    f"WCS coordinate conversion failed for variable sources: {e}. "
                    "Filtering out sources that failed conversion."
                )
                # Retry per source to identify which conversions fail.
                valid_indices = []
                xpix_list = []
                ypix_list = []
                for i, (ra, dec) in enumerate(
                    zip(variable_sources["RA"].values, variable_sources["DEC"].values)
                ):
                    try:
                        xpix, ypix = imageWCS.all_world2pix([ra], [dec], wcs_origin)
                        xpix_list.append(xpix[0])
                        ypix_list.append(ypix[0])
                        valid_indices.append(i)
                    except Exception as _e:
                        logging.debug(
                            "Variable-source WCS transform failed for source "
                            "%d; dropping it: %s",
                            i,
                            _e,
                        )
                        continue
                if len(valid_indices) > 0:
                    variable_sources = variable_sources.iloc[valid_indices].copy()
                    variable_sources["x_pix"] = xpix_list
                    variable_sources["y_pix"] = ypix_list
                    logging.info(
                        "Retained %s/%s variable sources after WCS conversion",
                        len(valid_indices),
                        len(variable_sources),
                    )
                else:
                    logging.warning(
                        "All variable sources failed WCS conversion, using empty list"
                    )
                    variable_sources = pd.DataFrame(columns=variable_sources.columns)
        # source_check intentionally has no mask parameter: show all sources.
        _psf_sources_for_plot = (
            None if str(psf_model_kind).lower().startswith("analytic") else PSFSources
        )
        Plot(input_yaml=input_yaml).source_check(
            image=image,
            psfSources=_psf_sources_for_plot,
            catalogSources=CatalogSources,
            FWHMSources=FWHMSources,
            variable_sources=variable_sources,
        )
        image_sources = None

        # Write the radius actually used (odd-ified at the aperture stage),
        # not the un-rounded optimum estimate - the two differ by 1 px
        # whenever ceil() lands on an even value.
        header["aper"] = int(aperture_radius)
        # RDNOISE was already written to the header earlier.

        safe_fits_write(fpath, image, header)

        # =============================================================================
        # Template Preparation
        # =============================================================================
        #  Prepare Template
        if prepare_template:
            # Template files use the SDSS-style name (gp, rp, ...), so append 'p' to ugriz.
            if imageFilter in ["u", "g", "r", "i", "z"]:
                imageFilter += "p"
            newBasename = imageFilter + "_template.fits"
            newWeightBasename = imageFilter + "_template.weight.fits"

            logging.info(
                f"Renaming template filename: {fpath} -> {os.path.join(cur_dir, newBasename)}"
            )

            # Keep the weight map paired with the renamed template file.
            if os.path.exists(weight_fpath):
                weight_image, weight_header = get_image_and_header(weight_fpath)
                safe_fits_write(
                    os.path.join(cur_dir, newWeightBasename),
                    weight_image,
                    weight_header,
                )
                logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                    "Weight map written: %s",
                    os.path.join(cur_dir, newWeightBasename),
                )

            # Use the FITS filename stem for consistent naming.
            # Both frames can be absent when the catalog query produced no
            # calibrators - skip the writes rather than abort the whole
            # template calibration.
            if CatalogSources is not None:
                CatalogSources.to_csv(
                    os.path.join(
                        cur_dir,
                        f"ImageCalib_Template_{input_yaml['base']}.csv",
                    ),
                    index=False,
                    float_format="%.6f",
                )
            if IsolatedSources is not None:
                IsolatedSources.to_csv(
                    os.path.join(
                        cur_dir,
                        f"PSFSources_Template_{input_yaml['base']}.csv",
                    ),
                    index=False,
                    float_format="%.6f",
                )

            safe_fits_write(os.path.join(cur_dir, newBasename), image, header)
            end_stage("%s template calibration complete", imageFilter)
            return 0

        # =============================================================================
        # Template Subtraction
        # =============================================================================

        input_yaml["target_x_pix"] = target_x_pix
        input_yaml["target_y_pix"] = target_y_pix

        MatchingSources = None
        PreformSubtraction = False
        ConsistentSources = None
        # Matched reference handed off by Templates.subtract() for the
        # matched-filter map's astrometric term (None on paths without a
        # subtraction, e.g. LUTRA).
        _matched_reference = None
        # Propagated V_D from the same handoff - the Scorr denominator,
        # used to weight the difference-image photometry error model.
        _diff_variance = None

        _sub_method = (
            str(input_yaml["template_subtraction"].get("method", "sfft") or "sfft")
            .strip()
            .lower()
        )
        if (
            input_yaml["template_subtraction"].get("do_subtraction", False)
            and template_available
            and not prepare_template
            and _sub_method == "lutra"
        ):
            # LUTRA consumes the <band>_template folder as a set of
            # undersampled reference frames on the science image's
            # original grid: none of the aligned-template machinery below
            # (staging, shape cropping, source matching, kernel priors)
            # applies, and cropping the science image would destroy the
            # grid the reference frames are anchored to.  templateFpath
            # only names a member of the set for logging; subtract()
            # rediscovers the full set via get_template_set().
            begin_stage("Difference image (template subtraction)")
            try:
                fpath, subtraction_mask, masked_centers, kernel_half_width = (
                    Templates(input_yaml=input_yaml).subtract(
                        scienceFpath=fpath,
                        templateFpath=templateFpath,
                        method="lutra",
                    )
                )
            except Exception as e:
                log_exception(e)
                fpath = science_path_original
                PreformSubtraction = False
            else:
                if fpath is None:
                    logging.warning(
                        "LUTRA subtraction produced no usable difference image; "
                        "continuing with the original science image."
                    )
                    fpath = science_path_original
                    PreformSubtraction = False
                else:
                    PreformSubtraction = True
            # Same null-difference sanity check as the aligned backends.
            image = get_image(fpath)
            if not np.any(image) or not np.any(np.isfinite(image)):
                logging.info(
                    "TEMPLATE SUBTRACTION RETURNED ZERO IMAGE - Attempting on original image"
                )
                fpath = science_path_original
                PreformSubtraction = False
                image = get_image(fpath)
            elif PreformSubtraction:
                try:
                    _dmed = float(np.nanmedian(image))
                    _dstd = float(np.nanstd(image))
                    _dnan = float(np.mean(~np.isfinite(image))) * 100.0
                    end_stage(
                        "LUTRA subtraction; diff med %.2f, std %.2f ADU; %.1f%% masked",
                        _dmed,
                        _dstd,
                        _dnan,
                    )
                except Exception as _se:
                    logging.debug("Subtraction summary failed: %s", _se)
        elif (
            input_yaml["template_subtraction"].get("do_subtraction", False)
            and template_available
            and not prepare_template
        ):
            begin_stage("Difference image (template subtraction)")
            science_image = get_image(fpath)
            template_image = get_image(templateFpath)
            if science_image.shape != template_image.shape:
                logging.log(
                    STATUS,
                    log_step(
                        f"Crop: {os.path.basename(fpath)} vs {os.path.basename(templateFpath)}"
                    ),
                )
                if 0:
                    # TODO: This can mess up with the WCS alignment.
                    fpath, templateFpath = Templates(input_yaml=input_yaml).crop(
                        scienceFpath=fpath,
                        templateFpath=templateFpath,
                    )

                else:
                    science_image, science_header = get_image_and_header(fpath)
                    science_wcs = get_wcs(science_header)
                    ny, nx = science_image.shape
                    # Use the science image pixel center as the cutout center.
                    # SWarp is configured with CENTER = science pixel center and
                    # IMAGE_SIZE = science shape, so both resampled images are already
                    # registered to this grid and the pixel center is the natural anchor.
                    # Correct numpy 0-based center is (nx-1)/2, (ny-1)/2.
                    science_center_pix = ((nx - 1) / 2.0, (ny - 1) / 2.0)
                    science_center_world = science_wcs.all_pix2world(
                        science_center_pix[0], science_center_pix[1], 0
                    )
                    # Validate WCS transformation result
                    if not (
                        np.isfinite(science_center_world[0])
                        and np.isfinite(science_center_world[1])
                    ):
                        logger.error(
                            f"WCS transformation returned invalid\n"
                            f"    coordinates at pixel center\n"
                            f"    {science_center_pix}. RA=\n"
                            f"    {science_center_world[0]}, Dec=\n"
                            f"    {science_center_world[1]}. This indicates\n"
                            f"    an invalid WCS header. Check SCAMP\n"
                            f"    alignment results."
                        )
                        raise ValueError(
                            f"Invalid WCS transformation: pixel center {science_center_pix} maps to "
                            f"RA={science_center_world[0]}, Dec={science_center_world[1]}"
                        )

                    # Additional validation: test round-trip conversion
                    try:
                        test_px, test_py = science_wcs.all_world2pix(
                            science_center_world[0], science_center_world[1], 0
                        )
                        if not (np.isfinite(test_px) and np.isfinite(test_py)):
                            logger.error(
                                f"WCS round-trip failed: world2pix returned\n"
                                f"    invalid pixel coordinates. Input RA/Dec=\n"
                                f"    {science_center_world}, output px,py=\n"
                                f"    {test_px},{test_py}. This indicates a\n"
                                f"    corrupted WCS header from SWarp."
                            )
                            raise ValueError(
                                f"Invalid WCS round-trip: world2pix returned NaN/Inf for valid sky coordinates"
                            )
                    except Exception as e:
                        logger.error(
                            f"WCS round-trip validation failed: {e}. "
                            f"This indicates a corrupted WCS header from SWarp alignment."
                        )
                        raise ValueError(
                            f"WCS validation failed: cannot perform round-trip coordinate conversion. "
                            f"The WCS header from SWarp alignment is likely corrupted."
                        )
                    center_coord = SkyCoord(
                        ra=science_center_world[0],
                        dec=science_center_world[1],
                        unit="deg",
                        frame="icrs",
                    )
                    target_x_pix, target_y_pix = update_target_pixel_coords(
                        input_yaml, science_wcs, wcs_origin
                    )
                    # nan_crop avoids a WCS round-trip that can drop
                    # CD matrix / SIP distortion keywords.
                    from ..core.functions import nan_crop

                    science_image, science_header = nan_crop(
                        science_image,
                        science_header,
                        science_center_pix[0],
                        science_center_pix[1],
                        ny,
                        nx,
                    )
                    template_image, template_header = get_image_and_header(
                        templateFpath
                    )
                    template_wcs = get_wcs(template_header)

                    # Validate template WCS before attempting crop.
                    try:
                        test_tx, test_ty = template_wcs.all_world2pix(
                            science_center_world[0], science_center_world[1], 0
                        )
                        if not (np.isfinite(test_tx) and np.isfinite(test_ty)):
                            logger.error(
                                f"Template WCS cannot convert center\n"
                                f"    coordinate to valid pixel coordinates.\n"
                                f"    Input RA/Dec={science_center_world},\n"
                                f"    output px,py={test_tx},{test_ty}.\n"
                                f"    Template WCS is likely corrupted from\n"
                                f"    SWarp alignment."
                            )
                            raise ValueError(
                                f"Invalid template WCS: world2pix returned NaN/Inf for valid sky coordinates. "
                                f"SWarp alignment likely produced a corrupted WCS header."
                            )
                    except Exception as e:
                        logger.error(
                            f"Template WCS validation failed: {e}.\n"
                            f"    The template WCS from SWarp alignment is\n"
                            f"    likely corrupted."
                        )
                        raise ValueError(
                            f"Template WCS validation failed: cannot convert sky coordinates to pixels. "
                            f"SWarp alignment likely produced a corrupted WCS header."
                        )

                    # nan_crop preserves WCS distortion keywords.
                    # Centre on the SAME sky position as the science cutout
                    # (projected through the template WCS), not the template's
                    # geometric centre (tnx/2).  After SWarp both images share
                    # the same WCS, so this gives identical pixel coordinates.
                    # Using tnx/2 instead of (tnx-1)/2 introduces a 0.5px
                    # differential offset for even-sized images.
                    tny, tnx = template_image.shape
                    template_center_pix = template_wcs.all_world2pix(
                        science_center_world[0], science_center_world[1], 0
                    )
                    template_image, template_header = nan_crop(
                        template_image,
                        template_header,
                        float(template_center_pix[0]),
                        float(template_center_pix[1]),
                        ny,
                        nx,
                    )
                    safe_fits_write(fpath, science_image, science_header)
                    safe_fits_write(templateFpath, template_image, template_header)
                    logging.info(
                        f"Cutout aligned using sky center: RA={center_coord.ra.deg:.3f}, Dec={center_coord.dec.deg:.3f}"
                    )
                    logging.info("Science cutout shape: %s", science_image.shape)
                    logging.info("Template cutout shape: %s", template_image.shape)
                    logging.info(
                        f"Target pixel coordinates (science): x={target_x_pix:.2f} px, y={target_y_pix:.2f} px"
                    )

            image, header = get_image_and_header(fpath)
            imageWCS = get_wcs(header)
            height, width = image.shape

            target_x, target_y = imageWCS.all_world2pix(
                input_yaml["target_ra"],
                input_yaml["target_dec"],
                wcs_origin,
            )
            input_yaml["target_x_pix"] = target_x
            input_yaml["target_y_pix"] = target_y

            # Use high-quality isolated sources from psf_source_pool for matching.
            # These sources were detected on the original image before resampling degradation,
            # then recentered and validated for PSF building. Using them avoids detecting
            # sources on the degraded resampled image (important for undersampled data like ZTF).
            logging.log(
                STATUS,
                log_step(
                    f"Match sources: {os.path.basename(fpath)} vs {os.path.basename(templateFpath)}"
                ),
            )

            # Prefer psf_source_pool (high-quality isolated sources).
            if psf_source_pool is not None and len(psf_source_pool) > 0:
                detected_sources = psf_source_pool.copy()
                logging.info(
                    f"Using {len(detected_sources)} high-quality isolated sources from PSF pool for subtraction matching "
                    f"(avoiding detection on resampled image for better PSF quality)"
                )
                # Supplement with fresh detections when the pool is too small
                # for reliable matching.  The centroid alignment and
                # masked-region proximity filters downstream can remove 50-70%
                # of sources, so a pool of 8 can easily collapse to 2.
                if len(detected_sources) < 15:
                    logging.info(
                        f"PSF pool has only {len(detected_sources)} sources; "
                        f"supplementing with SExtractor detections on aligned image."
                    )
                    try:
                        _, extra_sources, _ = SExtractorWrapper(config=input_yaml).run(
                            fpath,
                            pixel_scale=pixel_scale,
                            masked_sources=variable_sources,
                            weight_path=weight_fpath,
                            use_FWHM=ImageFWHM,
                            crowded=input_yaml.get("photometry", {}).get(
                                "crowded_field", False
                            ),
                            use_for_matching=True,
                        )
                        if extra_sources is not None and len(extra_sources) > 0:
                            import pandas as _pd

                            detected_sources = _pd.concat(
                                [detected_sources, extra_sources],
                                ignore_index=True,
                            )
                            logging.info(
                                f"Supplemented PSF pool with {len(extra_sources)} "
                                f"SExtractor detections -> {len(detected_sources)} total sources."
                            )
                    except Exception as _e:
                        logging.warning(
                            f"SExtractor supplement failed (non-fatal): {_e}"
                        )
            else:
                # Detect sources on the resampled image when no pool exists.
                _, detected_sources, _ = SExtractorWrapper(config=input_yaml).run(
                    fpath,
                    pixel_scale=pixel_scale,
                    masked_sources=variable_sources,
                    weight_path=weight_fpath,
                    use_FWHM=ImageFWHM,
                    crowded=input_yaml.get("photometry", {}).get(
                        "crowded_field", False
                    ),
                    use_for_matching=True,
                )
                logging.info(
                    f"Detected {len(detected_sources)} sources on resampled image for subtraction matching "
                    f"(PSF source pool not available)"
                )

            use_catalog = input_yaml.get("template_subtraction", {}).get(
                "use_catalog_for_matching", True
            )
            has_catalog = (
                CatalogSources is not None
                and len(CatalogSources) > 0
                and "x_pix" in CatalogSources.columns
                and "y_pix" in CatalogSources.columns
            )
            has_detected = detected_sources is not None and len(detected_sources) > 0

            if has_detected:
                MatchingSources = detected_sources.copy()
                if use_catalog and has_catalog:
                    logging.info(
                        f"Matching: {len(MatchingSources)} sources (catalog available but not concatenated to avoid duplication)"
                    )
                else:
                    logging.info("Matching: %s sources", len(MatchingSources))
            elif use_catalog and has_catalog:
                # Detection failed or returned no sources; use catalog only.
                MatchingSources = CatalogSources[["x_pix", "y_pix"]].copy()
                logging.info(
                    f"Matching: 0 detected; using {len(MatchingSources)} catalog sources"
                )
            else:
                MatchingSources = pd.DataFrame(columns=["x_pix", "y_pix"])
                logging.warning(
                    "Matching: no detected sources and no catalog; matching list is empty"
                )

            MatchingSources["prior_origin"] = (
                "detected" if has_detected else ("catalog" if has_catalog else "none")
            )
            MatchingSources["prior_flux_vetted"] = False
            MatchingSources["prior_stamp_vetted"] = False

            # Prefer PSF-fitted positions (x_fit) over detection positions (x_pix).
            if "x_fit" in MatchingSources.columns:
                MatchingSources["x_coord"] = MatchingSources["x_fit"].fillna(
                    MatchingSources["x_pix"]
                )
            else:
                MatchingSources["x_coord"] = MatchingSources["x_pix"]
            if "y_fit" in MatchingSources.columns:
                MatchingSources["y_coord"] = MatchingSources["y_fit"].fillna(
                    MatchingSources["y_pix"]
                )
            else:
                MatchingSources["y_coord"] = MatchingSources["y_pix"]

            # Drop rows with non-finite coords before clustering: NaN
            # distances make the fclusterdata dendrogram undefined, and
            # the entries would survive as NaN medians in merged_sources.
            _finite_coords = np.isfinite(
                pd.to_numeric(MatchingSources["x_coord"], errors="coerce")
            ) & np.isfinite(pd.to_numeric(MatchingSources["y_coord"], errors="coerce"))
            if not _finite_coords.all():
                logging.info(
                    "Matching: dropping %d source(s) with non-finite "
                    "coordinates before clustering.",
                    int((~_finite_coords).sum()),
                )
                MatchingSources = MatchingSources[_finite_coords].reset_index(drop=True)

            # Rank and cap matching priors BEFORE fclusterdata below: its
            # condensed distance matrix is O(N^2) in the source count, and
            # every surviving row pays per-source aperture photometry and
            # centroiding on both images.  use_for_matching detections have
            # no NMAX cap, so a deep/crowded field can hand the pipeline
            # tens of thousands of candidates where a few hundred bright,
            # isolated, spread-out sources suffice for the kernel fit.
            try:
                _match_max = int(
                    (input_yaml.get("template_subtraction", {}) or {}).get(
                        "match_max_sources", 2000
                    )
                    or 0
                )
            except (TypeError, ValueError):
                _match_max = 2000
            if _match_max > 0 and len(MatchingSources) > _match_max:
                _fwhm_safe = float(ImageFWHM) if np.isfinite(ImageFWHM) else 5.0
                _n_pool = len(MatchingSources)
                MatchingSources = _select_matching_priors(
                    MatchingSources,
                    _match_max,
                    min_sep_px=max(2.0 * _fwhm_safe, 5.0),
                )
                logging.info(
                    "Matching: prioritised %d bright/isolated sources "
                    "from %d candidates for the subtraction fit.",
                    len(MatchingSources),
                    _n_pool,
                )

            coords = MatchingSources[["x_coord", "y_coord"]].values

            if len(coords) < 2:
                logging.info(
                    "Only %d source(s) for template matching; skipping clustering.",
                    len(coords),
                )
                cluster_labels = np.ones(len(coords), dtype=int)
            else:
                cluster_labels = fclusterdata(coords, t=ImageFWHM, criterion="distance")

            # Detections clustered at the same position are the same source;
            # keep one row each (median for numerics, first otherwise).
            numeric_cols = MatchingSources.select_dtypes(include=np.number).columns
            agg_funcs = {
                col: "median" if col in numeric_cols else "first"
                for col in MatchingSources.columns
            }
            labels_series = pd.Series(cluster_labels, index=MatchingSources.index)
            merged_sources = MatchingSources.groupby(labels_series).agg(agg_funcs)
            if len(merged_sources) < len(MatchingSources):
                logging.info(
                    f"Collapsed {len(MatchingSources)} -> {len(merged_sources)} median sources"
                )

            cluster_counts = labels_series.value_counts().to_dict()

            # image is None when detection was skipped; use header dimensions.
            _height, _width = image.shape if image is not None else (height, width)
            centroid_adjusted = 0
            centroid_func = (
                centroid_2dg
                if bool(input_yaml.get("undersampled_mode", False))
                else centroid_com
            )
            # Explicitly masking non-finite pixels keeps centroid_sources
            # from warning on every call that it auto-masked them.
            _nonfinite_mask = ~np.isfinite(image) if image is not None else None
            # The median of a multi-member cluster can sit off-peak between
            # blended detections; re-centroid on the image.
            for label in merged_sources.index:
                if cluster_counts.get(label, 1) <= 1:
                    continue
                members = MatchingSources[labels_series == label]
                try:
                    center_x = float(
                        members["x_coord"].median()
                        if "x_coord" in members.columns
                        else members["x_pix"].median()
                    )
                    center_y = float(
                        members["y_coord"].median()
                        if "y_coord" in members.columns
                        else members["y_pix"].median()
                    )
                except Exception as _e:
                    logging.debug(
                        "Could not compute group centre for merged-source "
                        "members; skipping group: %s",
                        _e,
                    )
                    continue
                # Odd box from FWHM; minimum 7 to have enough pixels for a fit.
                box = max(int(np.ceil(ImageFWHM)) * 2 + 1, 7)
                half = box // 2
                if (
                    (center_x - half < 0)
                    or (center_x + half >= _width)
                    or (center_y - half < 0)
                    or (center_y + half >= _height)
                ):
                    # Crop the box to the available area; centroid_sources still handles small boxes.
                    box = min(
                        box,
                        2
                        * int(
                            min(
                                center_x,
                                _width - center_x - 1,
                                center_y,
                                _height - center_y - 1,
                            )
                        )
                        + 1,
                    )
                    if box < 3:
                        continue
                # First pass uses centroid_func (2dg undersampled, com
                # otherwise); the retry below falls back to centroid_com.
                try:
                    x_c, y_c = centroid_sources(
                        image,
                        [center_x],
                        [center_y],
                        box_size=box,
                        centroid_func=centroid_func,
                        mask=_nonfinite_mask,
                    )
                    if np.isfinite(x_c[0]) and np.isfinite(y_c[0]):
                        merged_sources.at[label, "x_pix"] = float(x_c[0])
                        merged_sources.at[label, "y_pix"] = float(y_c[0])
                        centroid_adjusted += 1
                        continue
                except Exception as _e:
                    logging.debug(
                        "Primary centroid pass failed for cluster %s; "
                        "retrying with centroid_com: %s",
                        label,
                        _e,
                    )
                try:
                    x_c, y_c = centroid_sources(
                        image,
                        [center_x],
                        [center_y],
                        box_size=box,
                        centroid_func=centroid_com,
                        mask=_nonfinite_mask,
                    )
                    if np.isfinite(x_c[0]) and np.isfinite(y_c[0]):
                        merged_sources.at[label, "x_pix"] = float(x_c[0])
                        merged_sources.at[label, "y_pix"] = float(y_c[0])
                        centroid_adjusted += 1
                        continue
                except Exception as _e:
                    # Centroiding failed: keep the aggregated coordinates.
                    logging.debug(
                        "Centroiding failed for cluster %s; keeping "
                        "aggregated coordinates: %s",
                        label,
                        _e,
                    )
                    continue

            if centroid_adjusted:
                logging.info(
                    f"Centroid-refined positions for {centroid_adjusted} clusters (multi-member)"
                )

            # Only refresh pixel coords from the aggregated RA/DEC when
            # centroiding did NOT update positions - otherwise the
            # WCS round-trip overwrites the centroid-refined x_pix/y_pix with a
            # cruder WCS-based estimate and can introduce NaN/Inf for edge sources.
            ra_vals = merged_sources.get("RA")
            dec_vals = merged_sources.get("DEC")
            if (
                centroid_adjusted == 0
                and (ra_vals is not None)
                and (dec_vals is not None)
            ):
                # Refresh only rows with finite RA/DEC.  Pool-supplement
                # rows can carry valid x_pix/y_pix with missing sky coords;
                # all_world2pix(NaN) returns NaN and the finite filter below
                # would discard them wholesale.
                _ra_num = pd.to_numeric(ra_vals, errors="coerce")
                _dec_num = pd.to_numeric(dec_vals, errors="coerce")
                _rd_ok = np.isfinite(_ra_num.to_numpy(dtype=float)) & np.isfinite(
                    _dec_num.to_numpy(dtype=float)
                )
                if {"x_pix", "y_pix"}.issubset(merged_sources.columns):
                    _x_src, _y_src = "x_pix", "y_pix"
                else:
                    _x_src, _y_src = "x_coord", "y_coord"
                _x_new = pd.to_numeric(
                    merged_sources[_x_src], errors="coerce"
                ).to_numpy(dtype=float, copy=True)
                _y_new = pd.to_numeric(
                    merged_sources[_y_src], errors="coerce"
                ).to_numpy(dtype=float, copy=True)
                if _rd_ok.any():
                    _wx, _wy = imageWCS.all_world2pix(
                        _ra_num.to_numpy(dtype=float)[_rd_ok],
                        _dec_num.to_numpy(dtype=float)[_rd_ok],
                        wcs_origin,
                    )
                    _x_new[_rd_ok] = np.asarray(_wx, dtype=float)
                    _y_new[_rd_ok] = np.asarray(_wy, dtype=float)
                merged_sources["x_pix"] = _x_new
                merged_sources["y_pix"] = _y_new
            else:
                merged_sources["x_pix"] = merged_sources.get(
                    "x_pix", merged_sources.get("x_coord")
                )
                merged_sources["y_pix"] = merged_sources.get(
                    "y_pix", merged_sources.get("y_coord")
                )

            # Filter out sources with NaN/Inf coordinates - these can arise from
            # WCS round-trip failures (edge sources) or centroiding failures.
            _finite_mask = np.isfinite(merged_sources["x_pix"]) & np.isfinite(
                merged_sources["y_pix"]
            )
            if not _finite_mask.all():
                _n_bad = int((~_finite_mask).sum())
                logging.warning(
                    f"Removing {_n_bad} source(s) with non-finite coordinates "
                    f"(NaN/Inf in x_pix/y_pix)."
                )
                merged_sources = merged_sources[_finite_mask].reset_index(drop=True)

            matched_df = merged_sources.copy()
            ConsistentSources = None
            stamp_loc = None

            template_image, template_header = get_image_and_header(templateFpath)

            # Convert SWarp-padded zeros to NaN.
            # SWarp pads uncovered regions with 0.0 even when FILL_VALUE=NAN is
            # configured (some builds). The aligned template is a sky-background
            # image (values ~100+ ADU), so exact zeros are always SWarp padding,
            # never legitimate data. Converting them to NaN makes all downstream
            # NaN checks, proximity filters, and aperture photometry work correctly
            # without needing special zero-filtering.
            _n_template_zeros = int(np.count_nonzero(template_image == 0))
            if _n_template_zeros > 0:
                template_image = template_image.astype(np.float32, copy=True)
                template_image[template_image == 0] = np.nan
                logging.info(
                    f"Converted {_n_template_zeros} zero-padded pixels in aligned "
                    f"template to NaN ({_n_template_zeros / template_image.size * 100:.1f}%)"
                )
                safe_fits_write(templateFpath, template_image, template_header)

            # EDT over the bad-pixel mask gives each source's distance to the
            # nearest masked pixel in O(N) once; the threshold-relaxation loop
            # below then only re-thresholds the same distances.  argwhere +
            # cKDTree would allocate an (N_mask, 2) coordinate array and pay
            # an O(N log N) build plus per-iteration queries instead.
            masked_image = _sfft_match_bad_mask(
                image,
                template_image,
                hardware_defects_mask=hardware_defects_mask,
            )

            if not np.any(masked_image):
                logging.info("Image contains no nan regions ")
                excluded_sources = FWHMSources.iloc[[]]  # Empty DataFrame
            else:
                from scipy.ndimage import distance_transform_edt

                distmap = distance_transform_edt(~masked_image)
                source_coords = matched_df[["x_pix", "y_pix"]].to_numpy(dtype=float)
                _src_xi = np.clip(
                    np.rint(source_coords[:, 0]).astype(int),
                    0,
                    image.shape[1] - 1,
                )
                _src_yi = np.clip(
                    np.rint(source_coords[:, 1]).astype(int),
                    0,
                    image.shape[0] - 1,
                )
                min_distances = distmap[_src_yi, _src_xi]
                del distmap, masked_image
                # Configurable proximity threshold for masked regions (default: FWHM * 1.5 instead of 3.0)
                # Can be configured via photometry.masked_region_proximity_fwhm_mult in input_yaml
                proximity_fwhm_mult = float(
                    (input_yaml.get("photometry", {}) or {}).get(
                        "masked_region_proximity_fwhm_mult", 1.5
                    )
                )
                proximity_threshold = ImageFWHM * proximity_fwhm_mult
                # The proximity threshold should at least cover the aperture
                # radius - sources whose aperture overlaps NaN will fail with
                # aperture_has_nan.  The annulus can tolerate partial NaN
                # coverage (aperture.py checks for >= 50% valid annulus pixels),
                # so we don't need to exclude based on the full annulus outer
                # radius.  This is especially important when the template has
                # large NaN regions (e.g. 60% coverage from SWarp padding):
                # using the annulus outer radius would exclude all sources.
                _ap_r = float(aperture_radius)
                _proximity_floor = _ap_r
                if _ap_r > proximity_threshold:
                    logging.info(
                        f"Adjusting proximity threshold from FWHM*{proximity_fwhm_mult:.1f}="
                        f"{proximity_threshold:.1f}px to aperture radius={_ap_r:.1f}px"
                    )
                    proximity_threshold = _ap_r

                # Adaptive exclusion: if excluding sources near masked regions leaves
                # too few sources, progressively relax the threshold.
                # Use a fixed minimum of 5 (not sfft_min_prior_sources) because:
                # (1) the NaN exclusion is about photometric reliability, not kernel fitting;
                # (2) sfft_min_prior_sources may be set high (e.g. 10) to let SFFT do its
                # own matching, but we still want to exclude sources with corrupted photometry.
                # Allow relaxation down to the aperture radius floor.
                # Sources within the aperture radius of NaN will fail aperture
                # photometry (aperture_has_nan), but sources between aperture
                # radius and annulus outer radius may still have valid photometry
                # (annulus tolerates partial NaN).  The aperture photometry code
                # is the final arbiter - it will reject sources that actually
                # have NaN in their aperture.
                min_sources_needed = 5
                while True:
                    n_kept = int((min_distances > proximity_threshold).sum())
                    if (
                        n_kept >= min_sources_needed
                        or proximity_threshold <= _proximity_floor
                    ):
                        break
                    proximity_fwhm_mult /= 2.0
                    proximity_threshold = max(
                        ImageFWHM * proximity_fwhm_mult, _proximity_floor
                    )
                    logging.info(
                        f"Relaxing masked-region proximity threshold to FWHM x {proximity_fwhm_mult:.2f} "
                        f"({proximity_threshold:.1f} px) - only {n_kept} sources survived at previous threshold."
                    )

                _excl_mask = min_distances <= proximity_threshold
                excluded_sources = matched_df[_excl_mask]
                _excl_dist = min_distances[_excl_mask]
                matched_df = matched_df[~_excl_mask]

                if not excluded_sources.empty:
                    logging.info(
                        f"Excluded {len(excluded_sources)} sources due to proximity to a nan/masked region "
                        f"(threshold: {proximity_threshold:.2f} pixels = FWHM x {proximity_fwhm_mult:.1f})."
                    )

                # If the proximity filter excluded ALL sources (common with very
                # high NaN coverage, e.g. 60% from SWarp padding), relax rather
                # than bypass entirely.  Sources whose template pixel is NaN
                # must still be excluded - SFFT cannot use a source that has no
                # valid pixels in one of the images.  But sources that are near
                # (but not in) NaN regions may still have usable photometry, so
                # we relax the distance threshold down to just the aperture
                # radius floor.
                if len(matched_df) == 0 and len(excluded_sources) > 0:
                    # Final safety: exclude sources whose center pixel is NaN
                    # in either image.  These are truly unusable for SFFT.
                    _sci_finite = np.isfinite(
                        image[
                            excluded_sources["y_pix"]
                            .astype(int)
                            .clip(0, image.shape[0] - 1)
                            .values,
                            excluded_sources["x_pix"]
                            .astype(int)
                            .clip(0, image.shape[1] - 1)
                            .values,
                        ]
                    )
                    _tpl_finite = np.isfinite(
                        template_image[
                            excluded_sources["y_pix"]
                            .astype(int)
                            .clip(0, template_image.shape[0] - 1)
                            .values,
                            excluded_sources["x_pix"]
                            .astype(int)
                            .clip(0, template_image.shape[1] - 1)
                            .values,
                        ]
                    )
                    # Prefer sources whose whole aperture is clear of masked
                    # pixels (distance-to-mask > aperture radius); sources
                    # kept on a finite center alone are already known to have
                    # NaN inside the aperture and will fail with
                    # aperture_has_nan.  Only fall back to them when the
                    # clean-aperture tier leaves too few sources.
                    _aperture_clean = _excl_dist > _ap_r
                    _usable = _sci_finite & _tpl_finite & _aperture_clean
                    if int(_usable.sum()) < min_sources_needed:
                        _usable = _sci_finite & _tpl_finite
                    _n_nan_center = int((~_usable).sum())
                    matched_df = excluded_sources[_usable].copy()
                    excluded_sources = excluded_sources[~_usable]
                    if _n_nan_center > 0:
                        logging.warning(
                            f"Proximity filter excluded all\n"
                            f"    {len(excluded_sources) + _n_nan_center} sources.\n"
                            f"    Relaxed filter: removed {_n_nan_center}\n"
                            f"    sources with NaN in aperture/center in\n"
                            f"    science/template, kept {len(matched_df)}\n"
                            f"    with usable pixels."
                        )
                    else:
                        logging.warning(
                            f"Proximity filter excluded all sources but all have "
                            f"valid center pixels. Keeping {len(matched_df)} sources."
                        )
                    if len(matched_df) == 0:
                        logging.warning(
                            "All sources fall in NaN regions of the template - "
                            "no usable sources for subtraction."
                        )

            df_zogy_science = None
            df_zogy_template = None
            if len(matched_df) >= 3:
                logging.info("Sufficient sources for processing: %s", len(matched_df))
                matched_df = matched_df.copy()
                matched_df["match_id"] = np.arange(len(matched_df), dtype=int)
                image_sources = matched_df.copy()
                template_sources = matched_df.copy()

                # Use standard aperture radius instead of large doubled aperture
                # Large apertures cause aperture_sum_invalid in highly masked images
                science_aperture = aperture_radius
                logging.debug(
                    f"Using aperture for science image: {science_aperture:.1f} pixels"
                )

                aperture_photometry = Aperture(
                    input_yaml=input_yaml,
                    image=image,
                )
                image_sources = aperture_photometry.measure(
                    sources=image_sources,
                    exposure_time=exposure_time,
                    ap_size=science_aperture,
                    background_rms=background_rms,
                    n_jobs=ap_n_jobs,
                    mask=hardware_defects_mask,
                )
                template_fwhm = template_header.get("FWHM", 3)

                template_aperture_size = aperture_radius
                logging.debug(
                    f"Using aperture for reference image: {template_aperture_size:.1f} pixels"
                )

                # Template photometry must use the template's own exposure time.
                try:
                    template_exposure, tpl_exp_key = exposure_seconds_from_header(
                        template_header, None
                    )
                except ValueError:
                    template_exposure = float(
                        input_yaml.get("exposure_time", 30.0) or 30.0
                    )
                    tpl_exp_key = "default_input.exposure_time (template)"
                    logging.warning(
                        "Template header lacks EXPTIME; using %.3g s for aperture photometry.",
                        float(template_exposure),
                    )
                try:
                    template_gain, tpl_gain_key = gain_e_per_adu_from_header(
                        template_header, None
                    )
                except ValueError:
                    template_gain = 1.0
                    tpl_gain_key = "fallback (header lacks usable gain)"
                    logging.warning(
                        "Template header lacks a usable gain; using gain=1.0 e-/ADU "
                        "for aperture photometry."
                    )
                logging.info(
                    "Template: exptime=%.5g s, gain=%.5g e-/ADU, aperture=%.1f px",
                    float(template_exposure),
                    float(template_gain),
                    template_aperture_size,
                )
                template_aperture = Aperture(
                    input_yaml=input_yaml, image=template_image
                )
                template_sources = template_aperture.measure(
                    sources=template_sources,
                    exposure_time=float(template_exposure),
                    ap_size=template_aperture_size,
                    gain=float(template_gain),
                    n_jobs=ap_n_jobs,
                )

                #  NEW: Centroid Check for Each Source
                # 5 px default absorbs small WCS residuals in sparse fields;
                # configured via photometry.centroid_tolerance.
                POSITION_TOLERANCE = float(
                    (input_yaml.get("photometry", {}) or {}).get(
                        "centroid_tolerance", 5.0
                    )
                )

                # A centroid that lands far from its seed is a centroiding
                # failure (the fit latched onto a neighbour, a mask edge, or
                # noise), not a real position.  Unbounded, a garbage-but-finite
                # centroid both moves x_pix/y_pix off the source and produces a
                # spurious science-vs-template offset that rejects a usable
                # prior.  Bound the accepted drift to ~half a FWHM so a
                # wandering centroid is treated like a failed fit (NaN): the
                # source is kept at its seed position instead of rejected.
                _wander_max = max(
                    2.5,
                    float(
                        (input_yaml.get("photometry", {}) or {}).get(
                            "centroid_max_wander_fwhm", 0.5
                        )
                    )
                    * float(ImageFWHM),
                )

                # Centroid each source in both science and template images.
                # Measuring centroid-to-centroid offsets removes SExtractor
                # windowed-centroid noise from the alignment measurement.
                template_sources["x_centroid"] = np.nan
                template_sources["y_centroid"] = np.nan
                image_sources["x_centroid"] = np.nan
                image_sources["y_centroid"] = np.nan
                # One full-image isfinite scan per image; _bounded_centroid
                # would otherwise recompute it for every source attempt.
                _t_nanmask = ~np.isfinite(template_image)
                _s_nanmask = ~np.isfinite(image)
                for idx, row in image_sources.iterrows():
                    center_x, center_y = row["x_pix"], row["y_pix"]
                    box = max(
                        int(np.ceil(ImageFWHM)) * 2 + 1, 7
                    )  # Ensure box size is odd and large enough
                    x_t, y_t = _bounded_centroid(
                        template_image,
                        center_x,
                        center_y,
                        box,
                        _wander_max,
                        nonfinite_mask=_t_nanmask,
                    )
                    template_sources.at[idx, "x_centroid"] = x_t
                    template_sources.at[idx, "y_centroid"] = y_t
                    x_s, y_s = _bounded_centroid(
                        image,
                        center_x,
                        center_y,
                        box,
                        _wander_max,
                        nonfinite_mask=_s_nanmask,
                    )
                    image_sources.at[idx, "x_centroid"] = x_s
                    image_sources.at[idx, "y_centroid"] = y_s

                dx = image_sources["x_centroid"] - template_sources["x_centroid"]
                dy = image_sources["y_centroid"] - template_sources["y_centroid"]
                distance = np.sqrt(dx**2 + dy**2)

                # A systematic alignment offset (e.g. 3px uniform shift from WCS
                # residual) affects ALL sources equally.  Filtering on absolute
                # distance would remove every source even though they are valid -
                # just uniformly shifted.  Instead, measure the median systematic
                # offset and filter only on residual deviations from it.
                if np.any(np.isfinite(distance)) and len(distance) >= 5:
                    med_dx = float(np.nanmedian(dx))
                    med_dy = float(np.nanmedian(dy))
                    systematic_offset = np.sqrt(med_dx**2 + med_dy**2)
                    residual_dx = dx - med_dx
                    residual_dy = dy - med_dy
                    residual_distance = np.sqrt(residual_dx**2 + residual_dy**2)
                else:
                    med_dx = 0.0
                    med_dy = 0.0
                    systematic_offset = 0.0
                    residual_distance = distance.copy()

                # Filter sources where the residual deviation is within tolerance.
                # This preserves sources that share a common systematic offset while
                # removing sources with truly bad centroids (blends, cosmic rays, etc.)
                # Sources with NaN centroids (centroiding failed on one or both
                # images) are KEPT - we can't verify their alignment but their
                # SExtractor positions are typically good to ~1px, which is
                # sufficient for SFFT priors.
                well_aligned_mask = (
                    residual_distance < POSITION_TOLERANCE
                ) | ~np.isfinite(residual_distance)

                if np.any(np.isfinite(distance)):
                    mean_offset = float(np.nanmean(distance))
                    median_offset = float(np.nanmedian(distance))
                    std_offset = float(np.nanstd(distance))
                    logging.info(
                        stat_block(
                            "Centroid alignment:",
                            f"mean={mean_offset:.3f}, median={median_offset:.3f}, "
                            f"std={std_offset:.3f} px",
                            f"systematic offset=({med_dx:.3f}, {med_dy:.3f}) px "
                            f"({systematic_offset:.3f} total)",
                            f"residual mean={float(np.nanmean(residual_distance)):.3f} "
                            f"px (tolerance={POSITION_TOLERANCE:.1f} px)",
                        )
                    )

                # If alignment is poor and we reject everything, adaptively relax
                # the tolerance to keep enough sources for flux-consistent matching.
                # This prevents template subtraction from cascading into failures
                # when the WCS/distortion model is slightly mismatched.
                if well_aligned_mask.sum() < 5 and np.any(np.isfinite(distance)):
                    relaxed = float(max(POSITION_TOLERANCE, 0.75 * float(ImageFWHM)))
                    well_aligned_mask = residual_distance < relaxed
                    logging.info(
                        "Centroid alignment yielded <5 sources; relaxing centroid tolerance to %.2f px",
                        relaxed,
                    )

                # Exclude sources whose photometric footprint overlaps masked
                # regions (hardware defects).  A distance transform catches
                # wing contamination a centre-pixel test misses: a trail
                # passing through the aperture corrupts the matched fluxes
                # even when the centre pixel is clean.
                if hardware_defects_mask_cached is not None:
                    _fm_fwhm = float(
                        (input_yaml.get("photometry") or {}).get(
                            "psf_defect_exclusion_fwhm", 2.0
                        )
                    )
                    _fm_r = _fm_fwhm * float(ImageFWHM)
                    _xy = template_sources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    _def_dist = _psf_mask_distances(
                        np.asarray(image), hardware_defects_mask_cached, _xy
                    )
                    near_defect = _def_dist <= _fm_r
                    well_aligned_mask = well_aligned_mask & ~near_defect
                    n_masked = int(near_defect.sum())
                    if n_masked > 0:
                        logging.info(
                            "Excluded %d sources within %.1f px (%.2f FWHM) of "
                            "masked regions from flux matching",
                            n_masked,
                            _fm_r,
                            _fm_fwhm,
                        )

                image_sources = image_sources[well_aligned_mask].copy()
                template_sources = template_sources[well_aligned_mask].copy()
                # Use centroid positions where available, fall back to original
                # SExtractor positions where centroiding failed (NaN centroid).
                # This preserves sources with valid positions even when centroiding
                # failed on one or both images.
                image_sources.loc[:, "x_pix"] = (
                    image_sources["x_centroid"]
                    .fillna(image_sources["x_pix"])
                    .to_numpy()
                )
                image_sources.loc[:, "y_pix"] = (
                    image_sources["y_centroid"]
                    .fillna(image_sources["y_pix"])
                    .to_numpy()
                )
                template_sources.loc[:, "x_pix"] = (
                    template_sources["x_centroid"]
                    .fillna(template_sources["x_pix"])
                    .to_numpy()
                )
                template_sources.loc[:, "y_pix"] = (
                    template_sources["y_centroid"]
                    .fillna(template_sources["y_pix"])
                    .to_numpy()
                )

                # Measure morphology and peak signal independently in each
                # image.  The catalogs start as copies of one detection table;
                # without these per-side stamp measurements the cross-image
                # FWHM and saturation checks would compare science metadata
                # to itself.
                _template_saturate = _safe_header_saturate(template_header)
                try:
                    _sci_xy = image_sources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    _tpl_xy = template_sources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    image_sources["peak_flux"] = [
                        _stamp_peak_value(image, _x, _y, ImageFWHM)
                        for _x, _y in _sci_xy
                    ]
                    template_sources["peak_flux"] = [
                        _stamp_peak_value(template_image, _x, _y, template_fwhm)
                        for _x, _y in _tpl_xy
                    ]
                    image_sources["fwhm_stamp"] = [
                        _stamp_radial_fwhm(image, _x, _y, ImageFWHM)
                        for _x, _y in _sci_xy
                    ]
                    template_sources["fwhm_stamp"] = [
                        _stamp_radial_fwhm(
                            template_image, _x, _y, template_fwhm
                        )
                        for _x, _y in _tpl_xy
                    ]
                except Exception:
                    logging.debug(
                        "Per-image stamp morphology measurement failed; "
                        "falling back to catalog metadata.",
                        exc_info=True,
                    )

                n_removed = len(well_aligned_mask) - sum(well_aligned_mask)
                if n_removed > 0:
                    logging.info(
                        f"Removed {n_removed} sources due to centroid misalignment "
                        f"(residual tolerance: {POSITION_TOLERANCE} pixels, "
                        f"systematic offset: {systematic_offset:.3f} px)"
                    )
                else:
                    mean_offset = (
                        np.nanmean(residual_distance[well_aligned_mask])
                        if np.any(well_aligned_mask)
                        else 0.0
                    )
                    logging.debug(
                        f"Selected matching sources have mean centroid offset of {mean_offset:.3f} pixels"
                    )

                logging.info(
                    f"Well-detected sources in both images: {len(image_sources)}"
                )

                # ------------------------------------------------------------------
                # Cross-image consistency checks: ensure sources are well-behaved
                # in BOTH science and reference images before passing to SFFT.
                # A source can pass centroid alignment but still be unsuitable:
                #   - Blended in one image (different FWHM)
                #   - Variable or mismatched (extreme flux ratio)
                #   - Non-PSF-like in one image (different morphology)
                # These checks use the matched (index-aligned) catalogs from
                # aperture photometry on both images.
                # ------------------------------------------------------------------
                _ts_cfg = input_yaml.get("template_subtraction", {}) or {}
                _n_before_ximg = len(image_sources)
                _ximg_mask = np.ones(len(image_sources), dtype=bool)

                # --- Cross-image FWHM consistency ---
                # A source with very different FWHM in sci vs ref is likely
                # blended in one image or a galaxy.  Reject FWHM ratio outliers.
                _fwhm_sci_col = None
                for _c in ("fwhm_stamp", "fwhm", "FWHM_IMAGE", "fwhm_image", "FWHM"):
                    if _c in image_sources.columns:
                        _fwhm_sci_col = _c
                        break
                _fwhm_tpl_col = None
                for _c in ("fwhm_stamp", "fwhm", "FWHM_IMAGE", "fwhm_image", "FWHM"):
                    if _c in template_sources.columns:
                        _fwhm_tpl_col = _c
                        break
                if _fwhm_sci_col and _fwhm_tpl_col:
                    _fwhm_s = pd.to_numeric(
                        image_sources[_fwhm_sci_col], errors="coerce"
                    ).values
                    _fwhm_t = pd.to_numeric(
                        template_sources[_fwhm_tpl_col], errors="coerce"
                    ).values
                    _fwhm_finite = (
                        np.isfinite(_fwhm_s)
                        & np.isfinite(_fwhm_t)
                        & (_fwhm_s > 0)
                        & (_fwhm_t > 0)
                    )
                    if _fwhm_finite.sum() >= 5:
                        _ratio = np.ones(len(image_sources), dtype=float)
                        _ratio[_fwhm_finite] = (
                            _fwhm_s[_fwhm_finite] / _fwhm_t[_fwhm_finite]
                        )
                        # MAD-based outlier detection on the log-ratio (symmetric
                        # in sci/ref so the cut is invariant to image order).
                        _log_ratio = np.log(_ratio[_fwhm_finite])
                        _med_lr = float(np.nanmedian(_log_ratio))
                        _mad_lr = 1.4826 * float(
                            np.nanmedian(np.abs(_log_ratio - _med_lr))
                        )
                        if not np.isfinite(_mad_lr) or _mad_lr <= 0:
                            _mad_lr = 0.3  # fallback ~30% scatter
                        _fwhm_sigma = float(_ts_cfg.get("sfft_fwhm_ratio_nsigma", 0.0))
                        # Hard physical limit: a source whose measured
                        # width differs by more than a factor of ~2
                        # between frames is extended or blended in one
                        # of them -- always rejected regardless of the
                        # ensemble distribution.  The MAD clip (relative
                        # outliers) stays behind the nsigma config flag.
                        _fwhm_hard_lo = float(_ts_cfg.get("sfft_fwhm_ratio_min", 0.5))
                        _fwhm_hard_hi = float(_ts_cfg.get("sfft_fwhm_ratio_max", 2.0))
                        _fwhm_bad = _fwhm_finite & (
                            (_ratio < _fwhm_hard_lo) | (_ratio > _fwhm_hard_hi)
                        )
                        if _fwhm_sigma > 0:
                            _fwhm_max_log = _fwhm_sigma * _mad_lr
                            _fwhm_bad = _fwhm_bad | (
                                _fwhm_finite
                                & (np.abs(np.log(_ratio) - _med_lr) > _fwhm_max_log)
                            )
                        _n_fwhm_bad = int(_fwhm_bad.sum())
                        if _n_fwhm_bad > 0 and (_fwhm_finite & ~_fwhm_bad).sum() >= 5:
                            _ximg_mask &= ~_fwhm_bad
                            logging.info(
                                f"Cross-image FWHM consistency: removed {_n_fwhm_bad} sources "
                                f"(FWHM ratio outside [{_fwhm_hard_lo}, {_fwhm_hard_hi}]"
                                + (
                                    f" or > {_fwhm_sigma}sigma outliers"
                                    if _fwhm_sigma > 0
                                    else ""
                                )
                                + ")"
                            )
                        elif _n_fwhm_bad > 0:
                            logging.info(
                                f"Cross-image FWHM consistency: would remove {_n_fwhm_bad} sources "
                                f"but too few would remain; keeping all."
                            )

                # --- Cross-image flux-ratio sanity check ---
                # Reject sources with extreme flux ratios that are physically
                # unreasonable for non-variable stars.  This catches:
                #   - Mismatched sources (wrong cross-match)
                #   - Variables/transients in the field
                #   - Sources where aperture photometry is contaminated in one image
                if (
                    "flux_AP" in image_sources.columns
                    and "flux_AP" in template_sources.columns
                ):
                    _flux_s = pd.to_numeric(
                        image_sources["flux_AP"], errors="coerce"
                    ).values
                    _flux_t = pd.to_numeric(
                        template_sources["flux_AP"], errors="coerce"
                    ).values
                    _flux_finite = (
                        np.isfinite(_flux_s)
                        & np.isfinite(_flux_t)
                        & (_flux_s > 0)
                        & (_flux_t > 0)
                    )
                    if _flux_finite.sum() >= 5:
                        _flux_ratio = np.ones(len(image_sources), dtype=float)
                        _flux_ratio[_flux_finite] = (
                            _flux_s[_flux_finite] / _flux_t[_flux_finite]
                        )
                        _med_fr = float(np.nanmedian(_flux_ratio[_flux_finite]))
                        if np.isfinite(_med_fr) and _med_fr > 0:
                            # Reject ratios that deviate from the median by more
                            # than a configurable factor (default 5x).  This is
                            # intentionally permissive -- the RANSAC fit in
                            # find_flux_consistent_sources does the fine filtering.
                            # Default 5.0 (permissive): a source whose sci/tpl
                            # flux ratio deviates by more than 5x from the field
                            # median is almost certainly an artifact, variable, or
                            # mismatched detection.  A default of 0.0 silently
                            # disabled the guard entirely.
                            _flux_max_dev = float(
                                _ts_cfg.get("sfft_flux_ratio_max_deviation", 5.0)
                            )
                            if _flux_max_dev > 0:
                                _flux_bad = _flux_finite & (
                                    (_flux_ratio > _med_fr * _flux_max_dev)
                                    | (_flux_ratio < _med_fr / _flux_max_dev)
                                )
                            else:
                                _flux_bad = np.zeros(len(image_sources), dtype=bool)
                            _n_flux_bad = int(_flux_bad.sum())
                            if (
                                _n_flux_bad > 0
                                and (_flux_finite & ~_flux_bad).sum() >= 5
                            ):
                                _ximg_mask &= ~_flux_bad
                                logging.info(
                                    f"Cross-image flux-ratio sanity: removed {_n_flux_bad} sources "
                                    f"(ratio deviates > {_flux_max_dev}x from median {_med_fr:.3f})"
                                )
                            elif _n_flux_bad > 0:
                                logging.info(
                                    f"Cross-image flux-ratio sanity: would remove {_n_flux_bad} sources "
                                    f"but too few would remain; keeping all."
                                )

                # --- Target ban ---
                # A matched pair at the configured target position is
                # transient-plus-host flux.  Whichever path later admits
                # it - flux-consistency inliers, the SNR fallback, the
                # NaN-flux add-back, the sparse passthrough, or the ZOGY
                # LSQ stamp list built from image_sources - it biases
                # the kernel fit and the flux scale, so the pair is
                # dropped from BOTH catalogs here.  No keep-floor: a bad
                # prior is worse than a missing one.  The sparse-prior
                # supplement and the SFFT XY_PriorBan list ban the same
                # position independently downstream.
                try:
                    _ban_tx = float(input_yaml.get("target_x_pix"))
                    _ban_ty = float(input_yaml.get("target_y_pix"))
                except (TypeError, ValueError):
                    _ban_tx = _ban_ty = np.nan
                if (
                    np.isfinite(_ban_tx)
                    and np.isfinite(_ban_ty)
                    and float(_ts_cfg.get("sfft_target_exclusion_fwhm", 2.0)) > 0
                ):
                    _ban_fwhm = float(_ts_cfg.get("sfft_target_exclusion_fwhm", 2.0))
                    try:
                        _ban_ft = float(template_fwhm)
                    except (TypeError, ValueError):
                        _ban_ft = np.nan
                    if not np.isfinite(_ban_ft) or _ban_ft <= 0:
                        _ban_ft = float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0
                    _ban_r = max(
                        3.0,
                        _ban_fwhm
                        * max(
                            float(ImageFWHM) if np.isfinite(ImageFWHM) else 3.0,
                            _ban_ft,
                        ),
                    )
                    _ban_keep = _sources_far_from_positions(
                        image_sources[["x_pix", "y_pix"]].to_numpy(dtype=float),
                        [[_ban_tx, _ban_ty]],
                        _ban_r,
                    )
                    _n_ban = int((~_ban_keep).sum())
                    if _n_ban:
                        _ximg_mask &= _ban_keep
                        logging.info(
                            "Target ban: removed %d matched source(s) "
                            "within %.1f px of the target (%.2f, %.2f) "
                            "from the subtraction prior pool - the "
                            "transient must not seed the kernel fit "
                            "or flux scale.",
                            _n_ban,
                            _ban_r,
                            _ban_tx,
                            _ban_ty,
                        )

                if _ximg_mask.sum() < _n_before_ximg:
                    image_sources = image_sources[_ximg_mask].copy()
                    template_sources = template_sources[_ximg_mask].copy()
                    logging.info(
                        f"Cross-image consistency: {_n_before_ximg} -> {len(image_sources)} sources "
                        f"({_n_before_ximg - len(image_sources)} removed)"
                    )

                # Cross-match science and template sources for subtraction
                if len(image_sources) > 5:
                    template_obj = Templates(input_yaml=input_yaml)
                    logging.debug(
                        "Flux-consistent matching: input %s sources", len(image_sources)
                    )

                    # PSF-fit-quality veto: only sources well fitted by the
                    # PSF model in BOTH images are kept (blends, extended
                    # sources and artifacts corrupt the SFFT kernel priors).
                    # Science uses the built ePSF when available (analytic
                    # Moffat otherwise); no template ePSF exists at this
                    # stage, so an analytic model at the template FWHM is used.
                    # An analytic model cannot capture real PSF structure, so
                    # its mismatch floor must be larger: with the empirical
                    # 5% floor, bright stars - the best kernel anchors - get
                    # vetoed on the analytic side for model error alone.
                    _psf_vetting = None
                    if bool(_ts_cfg.get("sfft_psf_vetting", True)):
                        try:
                            _psf_sci = epsf_model
                            if _psf_sci is None:
                                _psf_sci = _analytic_psf_for_injection(ImageFWHM)
                            _psf_tpl = _analytic_psf_for_injection(template_fwhm)
                            _floor_ana = float(
                                _ts_cfg.get("sfft_psf_model_floor_frac_analytic", 0.15)
                            )
                            if _psf_sci is not None and _psf_tpl is not None:
                                _psf_vetting = {
                                    "image_sci": image,
                                    "image_tpl": template_image,
                                    "psf_sci": _psf_sci,
                                    "psf_tpl": _psf_tpl,
                                    "fwhm_sci": ImageFWHM,
                                    "fwhm_tpl": template_fwhm,
                                    "gain_sci": gain,
                                    "gain_tpl": float(template_gain),
                                    "mask_sci": hardware_defects_mask,
                                    "mask_tpl": ~np.isfinite(template_image),
                                    "model_floor_frac_tpl": _floor_ana,
                                }
                                if epsf_model is None:
                                    _psf_vetting["model_floor_frac_sci"] = _floor_ana
                        except Exception:
                            logging.debug(
                                "PSF-fit-quality vetting setup failed; "
                                "proceeding without it.",
                                exc_info=True,
                            )

                    MatchingSources, _ = template_obj.find_flux_consistent_sources(
                        image_sources,
                        template_sources,
                        psf_vetting=_psf_vetting,
                        saturate_limits=(saturate, _template_saturate),
                    )
                    if not MatchingSources.empty:
                        MatchingSources["prior_origin"] = "flux_consistent"
                        MatchingSources["prior_flux_vetted"] = True
                        MatchingSources["prior_stamp_vetted"] = False
                    logging.info(
                        "Flux-consistent matching: output %s sources",
                        len(MatchingSources),
                    )
                    _n_flux_consistent = len(MatchingSources)
                    # Fallback: if flux consistency removed too many sources,
                    # use the best-ranked well-aligned sources instead of ALL
                    # sources.  Using all sources (including non-linear/
                    # variable ones) can bias the SFFT kernel.  Instead, rank
                    # by SNR/threshold and keep the top sources -- these are
                    # more likely to be clean, non-variable stars.
                    if len(MatchingSources) < 5 and len(image_sources) >= 5:
                        _fallback_sources = image_sources.copy()
                        # Rank by SNR or threshold (higher = better)
                        _rank_col = None
                        for _rc in ("SNR", "snr", "threshold", "flux_AP"):
                            if _rc in _fallback_sources.columns:
                                _rank_col = _rc
                                break
                        if _rank_col is not None:
                            _fallback_sources = _fallback_sources.sort_values(
                                _rank_col, ascending=False
                            )
                        _max_fallback = int(
                            _ts_cfg.get("sfft_flux_fallback_max_sources", 30)
                        )
                        MatchingSources = _fallback_sources.head(_max_fallback).copy()
                        MatchingSources["prior_origin"] = "flux_fallback"
                        MatchingSources["prior_flux_vetted"] = False
                        MatchingSources["prior_stamp_vetted"] = False
                        logging.warning(
                            f"Flux consistency returned only\n"
                            f"    {_n_flux_consistent} sources (from\n"
                            f"    {len(image_sources)} input). Using top\n"
                            f"    {len(MatchingSources)} well-aligned sources\n"
                            f"    by {_rank_col or 'index order'} as fallback\n"
                            f"    (capped at {_max_fallback}). SFFT will vet\n"
                            f"    sources independently."
                        )
                    # Add back sources with NaN flux (failed aperture photometry).
                    # SFFT only needs (x,y) positions as priors - it does its own
                    # PSF fitting and photometric ratio estimation.  Sources with
                    # valid positions but NaN flux (aperture hit a NaN pixel,
                    # SWarp padding, edge effects) are usable as SFFT priors,
                    # BUT only if the source center pixel is valid in both
                    # images.  Sources whose template center is NaN are in a
                    # NaN region and cannot be used by SFFT.
                    #
                    # IMPORTANT: NaN-flux sources bypass the flux consistency
                    # check.  Only add them if we already have enough
                    # flux-consistent sources (>= 10) so the SFFT kernel fit
                    # is dominated by vetted sources, not unvetted position-only
                    # priors.  If we have very few flux-consistent sources,
                    # adding unvetted ones could bias the kernel.
                    #
                    # Sparse-field rescue tier: below the gate the pool is
                    # exactly the regime these adds exist for, so they are
                    # still allowed - but capped at the vetted count (never
                    # outnumber consistent priors) and the downstream
                    # refinement gauntlet (stamp morphology, contamination,
                    # PSF quality, FFT) vets every added position anyway.
                    _min_consistent_for_nan_add = int(
                        _ts_cfg.get("sfft_min_consistent_for_nan_add", 10)
                    )
                    _nan_rescue_min = int(
                        _ts_cfg.get("sfft_nan_rescue_min_consistent", 3)
                    )
                    _n_consistent_now = len(MatchingSources)
                    _can_add_nan_flux = _n_consistent_now >= _min_consistent_for_nan_add
                    _nan_rescue = (
                        not _can_add_nan_flux and _n_consistent_now >= _nan_rescue_min
                    )
                    _nan_add_cap = None if _can_add_nan_flux else _n_consistent_now
                    if (
                        not _can_add_nan_flux
                        and not _nan_rescue
                        and "flux_AP" in image_sources.columns
                    ):
                        _n_nan = int(
                            (
                                ~np.isfinite(image_sources["flux_AP"].values)
                                | ~np.isfinite(template_sources["flux_AP"].values)
                            ).sum()
                        )
                        if _n_nan > 0:
                            logging.info(
                                f"Skipping NaN-flux source addition: only "
                                f"{_n_consistent_now} flux-consistent sources "
                                f"(need >= {_min_consistent_for_nan_add}, or "
                                f">= {_nan_rescue_min} for the capped rescue "
                                f"tier). {_n_nan} NaN-flux sources would "
                                f"bypass consistency check."
                            )
                    if (
                        "flux_AP" in image_sources.columns
                        and not MatchingSources.empty
                        and (_can_add_nan_flux or _nan_rescue)
                    ):
                        _nan_flux_mask = ~np.isfinite(
                            image_sources["flux_AP"].values
                        ) | ~np.isfinite(template_sources["flux_AP"].values)
                        if _nan_flux_mask.any():
                            _nan_flux_sources = image_sources[_nan_flux_mask]
                            # Filter: only keep sources with valid center pixels
                            # in both science and template images.
                            _xs = (
                                _nan_flux_sources["x_pix"]
                                .astype(int)
                                .clip(0, image.shape[1] - 1)
                                .values
                            )
                            _ys = (
                                _nan_flux_sources["y_pix"]
                                .astype(int)
                                .clip(0, image.shape[0] - 1)
                                .values
                            )
                            _sci_ok = np.isfinite(image[_ys, _xs])
                            _tpl_ok = np.isfinite(template_image[_ys, _xs])
                            _center_valid = _sci_ok & _tpl_ok
                            _n_center_nan = int((~_center_valid).sum())
                            _nan_flux_sources = _nan_flux_sources[_center_valid]
                            # Deduplicate by position, not DataFrame index:
                            # index identity is not preserved across the
                            # matching fallbacks above, so an index match
                            # could belong to a different source.
                            _new_sources = _nan_flux_sources
                            if (
                                not _new_sources.empty
                                and not MatchingSources.empty
                                and {"x_pix", "y_pix"} <= set(MatchingSources.columns)
                            ):
                                try:
                                    _ex_xy = MatchingSources[
                                        ["x_pix", "y_pix"]
                                    ].to_numpy(dtype=float)
                                    _nw_xy = _new_sources[["x_pix", "y_pix"]].to_numpy(
                                        dtype=float
                                    )
                                    _finite_new = np.isfinite(_nw_xy).all(axis=1)
                                    _keep_mask = _finite_new.copy()
                                    if _finite_new.any() and np.isfinite(_ex_xy).all():
                                        _dedup_dist, _ = cKDTree(_ex_xy).query(
                                            _nw_xy[_finite_new], k=1
                                        )
                                        _keep_mask[_finite_new] = _dedup_dist > 1.0
                                    _new_sources = _new_sources[_keep_mask]
                                except Exception as _e:
                                    logging.debug(
                                        "NaN-flux source dedup failed; "
                                        "keeping unfiltered source set: %s",
                                        _e,
                                    )
                                    _new_sources = _nan_flux_sources
                            if _n_center_nan > 0:
                                logging.info(
                                    f"Excluded {_n_center_nan} NaN-flux sources with "
                                    f"NaN center pixel in science/template."
                                )
                            _new_sources = _new_sources.copy()
                            _new_sources["prior_origin"] = "nan_flux_position"
                            _new_sources["prior_flux_vetted"] = False
                            _new_sources["prior_stamp_vetted"] = False
                            if (
                                _nan_add_cap is not None
                                and len(_new_sources) > _nan_add_cap
                            ):
                                _new_sources = _new_sources.head(_nan_add_cap)
                            if not _new_sources.empty:
                                MatchingSources = pd.concat(
                                    [MatchingSources, _new_sources],
                                    ignore_index=True,
                                )
                                logging.info(
                                    f"Added {len(_new_sources)} position-only sources "
                                    f"(NaN flux from aperture failure) for SFFT priors. "
                                    f"Total: {len(MatchingSources)} sources."
                                    + (
                                        " (sparse-field rescue tier: capped at "
                                        "vetted count)"
                                        if _nan_rescue
                                        else ""
                                    )
                                )
                else:
                    MatchingSources = image_sources

                if not MatchingSources.empty:
                    # Use origin=0 for consistent 0-based indexing (matching numpy arrays)
                    ra_vals, dec_vals = imageWCS.all_pix2world(
                        MatchingSources["x_pix"].values,
                        MatchingSources["y_pix"].values,
                        0,
                    )
                    MatchingSources["RA"] = ra_vals
                    MatchingSources["DEC"] = dec_vals
                    MatchingSources = PSF(
                        image=image,
                        input_yaml=input_yaml,
                    ).fit(
                        epsf_model=epsf_model,
                        sources=MatchingSources,
                        background_rms=background_rms,
                        mask=hardware_defects_mask,
                    )

                    # ------------------------------------------------------------------
                    # Refine SFFT / HOTPANTS priors: keep only isolated, PSF-like stars
                    # (remove extended objects / galaxies via profile concentration,
                    # ellipticity, size outliers, and reject crowded stars with
                    # close neighbours in either image).
                    # ------------------------------------------------------------------
                    ms = MatchingSources.copy()
                    n_before_refine = len(ms)

                    # --- Defect-mask proximity check ---
                    # Exclude sources whose centroids fall on or near
                    # masked-defect pixels.  Uses the unified
                    # hardware_defects_mask (NaN, saturation, streaks, trails,
                    # defect columns, cosmic rays, and MaxiMask classes when
                    # enabled) so a source sitting on any defect cannot
                    # corrupt the SFFT kernel fit.  Also unions non-finite
                    # pixels via _psf_mask_distances.
                    if (
                        hardware_defects_mask is not None
                        and np.any(hardware_defects_mask)
                        and "x_pix" in ms.columns
                        and "y_pix" in ms.columns
                    ):
                        _cr_fwhm_factor = float(
                            input_yaml.get("template_subtraction", {}).get(
                                "sfft_cr_exclusion_fwhm", 1.0
                            )
                        )
                        _cr_thresh = max(1.0, _cr_fwhm_factor * float(ImageFWHM))
                        try:
                            _cr_min_dist = _psf_mask_distances(
                                np.asarray(image),
                                hardware_defects_mask,
                                ms[["x_pix", "y_pix"]].to_numpy(dtype=float),
                            )
                            _cr_ok = _cr_min_dist > _cr_thresh
                            _n_cr_rejected = int((~_cr_ok).sum())
                            if _n_cr_rejected > 0 and _cr_ok.sum() >= 3:
                                ms = ms[_cr_ok]
                                logging.info(
                                    "SFFT source refinement: excluded %d sources "
                                    "within %.1f px of masked-defect pixels (%d remain).",
                                    _n_cr_rejected,
                                    _cr_thresh,
                                    len(ms),
                                )
                            elif _n_cr_rejected > 0:
                                logging.info(
                                    "SFFT source refinement: would exclude %d defect-adjacent "
                                    "sources but only %d would remain (< 3); keeping all.",
                                    _n_cr_rejected,
                                    int(_cr_ok.sum()),
                                )
                        except Exception as _cr_err:
                            logging.debug("Defect proximity check failed: %s", _cr_err)

                    # --- Template-side defect proximity check ---
                    # Mirror of the science-side cut above: a prior source
                    # whose centroid sits on template bad pixels has an
                    # unconstrained reference stamp for the kernel fit.
                    # Template bad pixels = non-finite coverage plus
                    # zero/non-finite weight-map pixels (SWarp no-data and
                    # reduction masks).  Template is on the science pixel
                    # grid (flux matching uses the same coordinates for
                    # both), so the same x_pix/y_pix apply.
                    if (
                        "template_image" in dir()
                        and template_image is not None
                        and "x_pix" in ms.columns
                        and "y_pix" in ms.columns
                    ):
                        try:
                            _tpl_bad = ~np.isfinite(template_image)
                            if template_weight_path is not None and os.path.isfile(
                                template_weight_path
                            ):
                                _tpl_wt = get_image(template_weight_path)
                                if np.shape(_tpl_wt) == template_image.shape:
                                    _tpl_bad |= ~np.isfinite(_tpl_wt) | (_tpl_wt <= 0)
                            if np.any(_tpl_bad):
                                _tpl_thresh = max(
                                    1.0,
                                    float(
                                        (
                                            input_yaml.get("template_subtraction", {})
                                            or {}
                                        ).get("sfft_cr_exclusion_fwhm", 1.0)
                                    )
                                    * float(ImageFWHM),
                                )
                                _tpl_min_dist = _psf_mask_distances(
                                    np.asarray(template_image),
                                    _tpl_bad,
                                    ms[["x_pix", "y_pix"]].to_numpy(dtype=float),
                                )
                                _tpl_ok = _tpl_min_dist > _tpl_thresh
                                _n_tpl_rejected = int((~_tpl_ok).sum())
                                if _n_tpl_rejected > 0 and _tpl_ok.sum() >= 3:
                                    ms = ms[_tpl_ok]
                                    logging.info(
                                        "SFFT source refinement: excluded %d "
                                        "sources within %.1f px of template "
                                        "bad pixels (%d remain).",
                                        _n_tpl_rejected,
                                        _tpl_thresh,
                                        len(ms),
                                    )
                                elif _n_tpl_rejected > 0:
                                    logging.info(
                                        "SFFT source refinement: would exclude "
                                        "%d template-defect-adjacent sources "
                                        "but only %d would remain (< 3); "
                                        "keeping all.",
                                        _n_tpl_rejected,
                                        int(_tpl_ok.sum()),
                                    )
                        except Exception as _tpl_err:
                            logging.debug(
                                "Template defect proximity check failed: %s",
                                _tpl_err,
                            )

                    _has_flux_radius = "flux_radius" in ms.columns
                    _has_roundness = "roundness" in ms.columns
                    _has_fwhm = any(
                        c in ms.columns for c in ("fwhm", "fwhm_psf", "fwhm_model")
                    )
                    _has_elong = any(
                        c in ms.columns for c in ("ELONGATION", "elongation", "a", "b")
                    )
                    logging.debug(
                        f"Source refinement input: {n_before_refine} sources, "
                        f"columns present: flux_radius={_has_flux_radius}, "
                        f"roundness={_has_roundness}, fwhm={_has_fwhm}, "
                        f"elongation={_has_elong}"
                    )
                    try:
                        # --- HARD elongation filter (ranked rescue floor) ---
                        # Elongated sources (A/B > threshold) are unsuitable
                        # for SFFT kernel fitting: they are either blended,
                        # extended, or stretched by astrometric distortion.
                        # The cut is normally absolute - using an elongated
                        # source is worse than having fewer.  However, when
                        # applying it would starve the kernel fit entirely
                        # (< sfft_elongation_rescue_min sources left), the
                        # roundest candidates are kept instead: an
                        # under-constrained kernel fails outright, while a
                        # mildly elongated source may still be usable.
                        _ts_cfg_hard = input_yaml.get("template_subtraction", {}) or {}
                        _hard_max_elong = float(
                            _ts_cfg_hard.get("sfft_hard_max_elongation", 1.5)
                        )
                        _elong_rescue_min = int(
                            _ts_cfg_hard.get(
                                "sfft_elongation_rescue_min",
                                _ts_cfg_hard.get("sfft_min_prior_sources", 3),
                            )
                        )
                        if _hard_max_elong > 1.0:
                            _elong_col = None
                            for _ec in ("ELONGATION", "elongation"):
                                if _ec in ms.columns:
                                    _elong_col = _ec
                                    break
                            _elong_series = None
                            _elong_valid = None
                            if _elong_col is not None:
                                _elong_series = pd.to_numeric(
                                    ms[_elong_col], errors="coerce"
                                )
                                _elong_valid = _elong_series.notna()
                            elif "a" in ms.columns and "b" in ms.columns:
                                _a_vals = pd.to_numeric(ms["a"], errors="coerce")
                                _b_vals = pd.to_numeric(ms["b"], errors="coerce")
                                _ab_valid = (
                                    _a_vals.notna() & _b_vals.notna() & (_b_vals > 0)
                                )
                                if _ab_valid.any():
                                    _elong_series = _a_vals / _b_vals
                                    _elong_series = _elong_series.where(_ab_valid)
                                    _elong_valid = _ab_valid
                            if _elong_series is not None and _elong_valid.any():
                                _elong_bad = _elong_valid & (
                                    _elong_series > _hard_max_elong
                                )
                                _n_elong_bad = int(_elong_bad.sum())
                                if _n_elong_bad > 0:
                                    _n_remain = int((~_elong_bad).sum())
                                    if _n_remain >= _elong_rescue_min:
                                        logging.info(
                                            f"HARD elongation filter: removed {_n_elong_bad} "
                                            f"elongated sources (ELONGATION > {_hard_max_elong}). "
                                            f"{_n_remain} sources remain."
                                        )
                                        ms = ms[~_elong_bad]
                                    else:
                                        # Ranked rescue: keep the roundest
                                        # finite candidates so the kernel fit
                                        # still has sfft_elongation_rescue_min
                                        # sources to work with.
                                        _keep_n = min(
                                            _elong_rescue_min,
                                            int(_elong_valid.sum()),
                                        )
                                        _keep = _ranked_keep_mask(
                                            ms,
                                            _elong_series,
                                            _elong_valid,
                                            _keep_n,
                                            keep_largest=False,
                                        )
                                        logging.info(
                                            f"HARD elongation filter relaxed:\n"
                                            f"    removing {_n_elong_bad} elongated\n"
                                            f"    sources would leave {_n_remain}\n"
                                            f"    (< {_elong_rescue_min}). Keeping\n"
                                            f"    the {_keep_n} roundest\n"
                                            f"    candidates; {int(_keep.sum())}\n"
                                            f"    sources remain."
                                        )
                                        ms = ms[_keep]

                        # --- Point-source selection via profile concentration ---
                        # Stellar profiles have a half-light radius ~0.5-0.7x
                        # their FWHM; galaxies and extended defects are
                        # systematically larger.  Extended sources have
                        # different PSF profiles in the science and reference
                        # images, making them non-linear and biasing the SFFT
                        # kernel solution.  (This replaces the removed
                        # SExtractor CLASS_STAR gate, which is uncalibrated on
                        # some cameras.)
                        _prof_fr_col = next(
                            (
                                c
                                for c in ("flux_radius", "FLUX_RADIUS", "r50")
                                if c in ms.columns
                            ),
                            None,
                        )
                        _prof_fw_col = next(
                            (
                                c
                                for c in ("fwhm", "fwhm_psf", "fwhm_model")
                                if c in ms.columns
                            ),
                            None,
                        )
                        if _prof_fr_col is not None and _prof_fw_col is not None:
                            _prof_fr = pd.to_numeric(ms[_prof_fr_col], errors="coerce")
                            _prof_fw = pd.to_numeric(ms[_prof_fw_col], errors="coerce")
                            _prof_ratio = _prof_fr / _prof_fw.where(_prof_fw > 0)
                            prof_finite = _prof_ratio.notna()
                            if prof_finite.any():
                                n_prof = int(prof_finite.sum())
                                prof_max = float(
                                    input_yaml["template_subtraction"].get(
                                        "sfft_max_flux_radius_frac", 0.9
                                    )
                                )
                                if prof_max > 0:
                                    prof_pass = _prof_ratio <= prof_max
                                    n_prof_rejected = int(
                                        (prof_finite & ~prof_pass).sum()
                                    )
                                    n_prof_kept = int((prof_finite & prof_pass).sum())
                                    _prof_rescue_min = int(
                                        input_yaml["template_subtraction"].get(
                                            "sfft_profile_rescue_min", 10
                                        )
                                    )
                                    # If the cut would remove all or nearly
                                    # all sources, the flux_radius column is
                                    # likely uncalibrated for this field -
                                    # skip it entirely.
                                    if n_prof_kept < 5 and n_prof_rejected > 0:
                                        logging.info(
                                            "Profile filter skipped: only "
                                            "%d sources would survive\n"
                                            "    (need >= 5 for reliable "
                                            "kernel); keeping all %d",
                                            n_prof_kept,
                                            n_prof,
                                        )
                                    elif (
                                        n_prof_rejected > 0
                                        and n_prof_kept < _prof_rescue_min
                                    ):
                                        # Ranked rescue: the hard threshold
                                        # would starve the kernel fit; keep
                                        # the most concentrated candidates.
                                        _keep_n = min(_prof_rescue_min, n_prof)
                                        _keep = _ranked_keep_mask(
                                            ms,
                                            _prof_ratio,
                                            prof_finite,
                                            _keep_n,
                                            keep_largest=False,
                                        )
                                        logging.info(
                                            "Profile filter relaxed: "
                                            "threshold %.2f\n"
                                            "    would keep only %d/%d "
                                            "sources (< %d needed)\n"
                                            "    keeping the %d most "
                                            "concentrated; %d remain",
                                            prof_max,
                                            n_prof_kept,
                                            n_prof,
                                            _prof_rescue_min,
                                            _keep_n,
                                            int(_keep.sum()),
                                        )
                                        ms = ms[_keep]
                                    elif n_prof_rejected > 0:
                                        logging.info(
                                            "Profile filter: removed %d "
                                            "extended sources\n"
                                            "    FLUX_RADIUS/FWHM > %.2f, "
                                            "%d/%d kept",
                                            n_prof_rejected,
                                            prof_max,
                                            n_prof_kept,
                                            n_prof,
                                        )
                                        ms = ms[prof_pass | ~prof_finite]
                                else:
                                    logging.info(
                                        "Profile filter disabled "
                                        "(sfft_max_flux_radius_frac=0). "
                                        f"Keeping all {len(ms)} sources."
                                    )

                        # --- Ellipticity filter (backup for point-source selection) ---
                        # DISABLED by default (sfft_max_ellipticity=0.5, permissive).
                        # SFFT does its own source vetting; this filter is only
                        # a coarse pre-filter for obviously elongated objects.
                        # Set sfft_max_ellipticity < 0.5 in YAML for stricter filtering.
                        if "roundness" in ms.columns:
                            ell = pd.to_numeric(ms["roundness"], errors="coerce")
                            ell_finite = ell.notna()
                            if ell_finite.any():
                                ell_max = float(
                                    input_yaml["template_subtraction"].get(
                                        "sfft_max_ellipticity", 0.5
                                    )
                                )
                                if ell_max >= 1.0:
                                    # Fully disabled
                                    pass
                                else:
                                    ell_pass = ell <= ell_max
                                    n_ell_rejected = int((ell_finite & ~ell_pass).sum())
                                    n_ell_kept = int((ell_finite & ell_pass).sum())
                                    # Safety: skip if it would leave < 5 sources
                                    if n_ell_kept < 5 and n_ell_rejected > 0:
                                        logging.info(
                                            f"Ellipticity filter skipped: only {n_ell_kept} sources "
                                            f"would survive (need >= 5 for reliable kernel). "
                                            f"Keeping all {len(ms)} sources."
                                        )
                                    elif n_ell_rejected > 0:
                                        logging.info(
                                            f"Ellipticity filter: removed {n_ell_rejected} elongated sources "
                                            f"(ellipticity > {ell_max})"
                                        )
                                        ms = ms[ell_pass | ~ell_finite]

                        # --- FLUX_RADIUS cut (cosmic ray rejection) ---
                        # Cosmic rays have very small FLUX_RADIUS (half-light
                        # radius < 1 px) regardless of image FWHM.  This cut
                        # removes CR-like sources before they can bias the FWHM
                        # MAD statistics in the size outlier rejection below.
                        if "flux_radius" in ms.columns and len(ms) > 0:
                            _fr_sfft = pd.to_numeric(ms["flux_radius"], errors="coerce")
                            _fr_finite = _fr_sfft.notna() & (_fr_sfft > 0)
                            if _fr_finite.any() and _fr_finite.sum() >= 5:
                                _fr_med_sfft = float(np.nanmedian(_fr_sfft[_fr_finite]))
                                _fr_min_sfft = max(0.5, 0.3 * _fr_med_sfft)
                                _fr_bad_sfft = _fr_finite & (_fr_sfft < _fr_min_sfft)
                                _n_fr_sfft = int(_fr_bad_sfft.sum())
                                if _n_fr_sfft > 0 and (~_fr_bad_sfft).sum() >= 3:
                                    ms = ms[~_fr_bad_sfft]
                                    logging.info(
                                        f"SFFT FLUX_RADIUS cut: removed {_n_fr_sfft} "
                                        f"CR-like sources (FLUX_RADIUS < {_fr_min_sfft:.2f} px, "
                                        f"median={_fr_med_sfft:.2f}). {len(ms)} remain."
                                    )

                        # Size-based outlier rejection (MAD sigma-clipping on FWHM)
                        size_col = None
                        for c in ("fwhm", "fwhm_psf", "fwhm_model"):
                            if c in ms.columns:
                                size_col = c
                                break
                        if size_col is not None:
                            size = np.asarray(ms[size_col], dtype=float)
                            finite = np.isfinite(size) & (size > 0)
                            if finite.any():
                                med = np.nanmedian(size[finite])
                                mad = 1.4826 * np.nanmedian(np.abs(size[finite] - med))
                                if not np.isfinite(mad) or mad == 0:
                                    mad = med * 0.1 if med > 0 else 1.0
                                n_sigma = 3.0
                                good_size = finite & (
                                    np.abs(size - med) <= n_sigma * mad
                                )
                                # Absolute FWHM check: reject sources with FWHM
                                # significantly larger than the image PSF FWHM.
                                # Point sources should have FWHM ~ ImageFWHM.
                                # Extended sources have FWHM >> ImageFWHM.
                                _max_fwhm_ratio = float(
                                    input_yaml.get("template_subtraction", {}).get(
                                        "sfft_max_fwhm_ratio", 2.0
                                    )
                                )
                                _img_fwhm = float(
                                    input_yaml.get("science_fwhm", ImageFWHM)
                                )
                                if _max_fwhm_ratio > 1.0 and _img_fwhm > 0:
                                    _max_fwhm_abs = _max_fwhm_ratio * _img_fwhm
                                    _too_big = finite & (size > _max_fwhm_abs)
                                    good_size &= ~_too_big
                                n_size_rejected = len(ms) - good_size.sum()
                                # With small samples, MAD is unstable and can
                                # reject the majority of sources (e.g. 6/9).
                                # Skip rejection if it would leave < 5 sources.
                                if n_size_rejected > 0 and good_size.sum() >= 5:
                                    logging.info(
                                        f"Size-based rejection: removed {n_size_rejected} sources "
                                        f"(FWHM sigma-clipping n_sigma={n_sigma}"
                                        f"+ absolute max={_max_fwhm_ratio:.1f}*FWHM_img={_img_fwhm:.1f}px)"
                                    )
                                    ms = ms[good_size]
                                elif n_size_rejected > 0:
                                    logging.info(
                                        f"Size-based rejection skipped: would remove {n_size_rejected} "
                                        f"sources leaving only {good_size.sum()} (< 5). "
                                        f"Keeping all {len(ms)} sources."
                                    )

                        # --- Kernel-stamp isolation rejection ---
                        # SFFT fits the convolution kernel on stamps of size
                        # (2*kernel_half_width+1) around each matching source.
                        # If a neighbouring source (even one not in the matching
                        # list) falls within this stamp, its flux contaminates the
                        # kernel fit, causing dipole residuals and flux scaling
                        # discrepancies.
                        #
                        # The isolation radius must be >= kernel_half_width to
                        # ensure no contaminating flux enters the stamp.  We use
                        # the physics-based quadrature formula (same as subtract())
                        # to compute the expected kernel_half_width, then check
                        # isolation against ALL detected sources (not just other
                        # matching sources) in the science image.
                        if len(ms) > 3 and {"x_pix", "y_pix"}.issubset(ms.columns):
                            from scipy.spatial import cKDTree

                            ms_xy = np.vstack(
                                [ms["x_pix"].values, ms["y_pix"].values]
                            ).T

                            # Compute expected SFFT kernel half-width using the
                            # same physics-based formula as subtract().
                            _fwhm_sci_k = float(
                                input_yaml.get("science_fwhm", ImageFWHM)
                            )
                            _fwhm_tpl_k = float(
                                template_header.get("FWHM", _fwhm_sci_k)
                            )
                            _fwhm_broad_k = max(_fwhm_sci_k, _fwhm_tpl_k)
                            _fwhm_narrow_k = min(_fwhm_sci_k, _fwhm_tpl_k)
                            if _fwhm_broad_k > _fwhm_narrow_k and _fwhm_broad_k > 0:
                                _fwhm_conv_k = np.sqrt(
                                    max(_fwhm_broad_k**2 - _fwhm_narrow_k**2, 0.0)
                                )
                            else:
                                _fwhm_conv_k = _fwhm_broad_k
                            _ts_cfg_k = input_yaml.get("template_subtraction", {}) or {}
                            # Use the SAME config key as run_sfft.py
                            # (kernel_hw_fwhm_multiplier, NOT kernel_hw_multiplier
                            # which doesn't exist in the config and always falls
                            # back to 2.0).  This ensures the isolation radius
                            # matches the actual SFFT kernel half-width.
                            _hw_mult = float(
                                _ts_cfg_k.get("kernel_hw_fwhm_multiplier", 2.5) or 2.5
                            )
                            if not np.isfinite(_hw_mult) or _hw_mult <= 0:
                                _hw_mult = 2.5
                            _hw_mult = max(1.0, min(_hw_mult, 5.0))

                            # Compute the expected SFFT kernel half-width using
                            # the SAME formula as run_sfft.py auto-sizing:
                            #   hw_broad = ceil(mult * FWHM_broad)   -- primary
                            #   hw_conv  = ceil(3 * FWHM_conv / 2.355) -- secondary
                            #   kernel_hw = max(hw_broad, hw_conv)
                            # This is the SFFT/ip_diffim convention: the kernel must
                            # contain the BROADER PSF.  Previously this used
                            # FWHM_conv as the primary term (templates.py
                            # formula), which gave a smaller isolation radius
                            # than the actual SFFT kernel, allowing contaminating
                            # neighbours to pass the isolation check.
                            _hw_broad_sfft = int(np.ceil(_hw_mult * _fwhm_broad_k))
                            _hw_conv_sfft = int(np.ceil(3.0 * _fwhm_conv_k / 2.355))

                            # Match the floor multiplier used in subtract()
                            # (2.0 for dense, 1.75 for moderate, 1.5 for sparse).
                            _n_for_floor = len(ms)
                            if _n_for_floor < 15:
                                _hw_floor_mult = 1.5
                            elif _n_for_floor < 30:
                                _hw_floor_mult = 1.75
                            else:
                                _hw_floor_mult = 2.0
                            _ker_hw_floor = int(np.ceil(_hw_floor_mult * _fwhm_broad_k))
                            # Source-count cap (matches subtract() logic)
                            _max_hw_pixels = 100 * max(_n_for_floor, 5)
                            _max_hw_sources = int((np.sqrt(_max_hw_pixels) - 1) / 2)
                            _hw_floor_capped = min(_ker_hw_floor, _max_hw_sources)

                            # Use the max of run_sfft.py's formula and the
                            # templates.py floor, so the isolation radius is
                            # always >= the actual SFFT kernel half-width.
                            _ker_hw = max(
                                _hw_broad_sfft, _hw_conv_sfft, _hw_floor_capped
                            )
                            _ker_hw = max(
                                int(
                                    _ts_cfg_k.get(
                                        "sfft_kernel_hw_min",
                                        _ts_cfg_k.get("kernel_hw_min", 3),
                                    )
                                ),
                                min(
                                    int(
                                        _ts_cfg_k.get(
                                            "sfft_kernel_hw_max",
                                            _ts_cfg_k.get("kernel_hw_max", 50),
                                        )
                                    ),
                                    _ker_hw,
                                ),
                            )

                            # Isolation radius = kernel stamp half-width.
                            # This ensures no neighbour flux enters the SFFT
                            # stamp.  Add a small margin (0.5 * FWHM_broad) to
                            # account for the PSF wings of the neighbour.
                            _isolation_r = _ker_hw + 0.5 * _fwhm_broad_k

                            # Build a tree of ALL detected sources in the science
                            # image (not just matching sources).  This catches
                            # neighbours that were filtered out of the matching
                            # list but still contaminate the stamp.
                            _all_xy = None
                            if (
                                detected_sources is not None
                                and len(detected_sources) > 0
                            ):
                                _all_xy = np.vstack(
                                    [
                                        detected_sources["x_pix"].values,
                                        detected_sources["y_pix"].values,
                                    ]
                                ).T
                            # Also include the matching sources themselves
                            _all_tree_xy = ms_xy
                            if _all_xy is not None:
                                _all_tree_xy = np.vstack([_all_tree_xy, _all_xy])
                            _all_tree = cKDTree(_all_tree_xy)

                            # -1 because each source counts itself.
                            counts = np.array(
                                [
                                    len(nb) - 1
                                    for nb in _all_tree.query_ball_point(
                                        ms_xy, _isolation_r
                                    )
                                ]
                            )
                            # Adaptive: allow up to 2 neighbours for sparse fields
                            # (< 10 sources), 1 for moderate fields.
                            max_nei = 2 if len(ms) < 10 else 1
                            isolated = counts <= max_nei
                            n_crowd_rejected = len(ms) - isolated.sum()
                            # Skip if it would leave < 5 sources
                            if n_crowd_rejected > 0 and isolated.sum() >= 5:
                                logging.info(
                                    f"Kernel-stamp isolation: removed\n"
                                    f"    {n_crowd_rejected} sources\n"
                                    f"    (isolation_radius={_isolation_r:.1f}px =\n"
                                    f"    ker_hw={_ker_hw} + 0.5*FWHM_broad=\n"
                                    f"    {0.5 * _fwhm_broad_k:.1f}, max_nei={max_nei},\n"
                                    f"    checked against {len(_all_tree_xy)} sources)"
                                )
                                ms = ms[isolated]
                            elif n_crowd_rejected > 0:
                                logging.info(
                                    f"Kernel-stamp isolation skipped: would remove {n_crowd_rejected} "
                                    f"sources leaving only {isolated.sum()} (< 5). "
                                    f"Keeping all {len(ms)} sources."
                                )

                        # Define _ts_cfg_refine here so it is available for the
                        # stamp contamination check, PSF quality cuts, and FFT
                        # rejection below.  Previously this was only defined at
                        # line ~6062 (inside the PSF quality cuts section),
                        # causing a NameError in the stamp contamination check
                        # that silently discarded ALL refinement work.
                        _ts_cfg_refine = (
                            input_yaml.get("template_subtraction", {}) or {}
                        )

                        # --- Pixel-level stamp contamination check ---
                        # Even if no catalogued source is nearby, a bright
                        # uncatalogued source (e.g., a galaxy, a source below
                        # the detection threshold, or a source missed by
                        # SExtractor) can contaminate the kernel stamp.  Check
                        # both science and template images for secondary flux
                        # peaks within the kernel stamp.
                        if (
                            len(ms) > 3
                            and {"x_pix", "y_pix"}.issubset(ms.columns)
                            and "image" in dir()
                            and "template_image" in dir()
                        ):
                            _stamp_r = _ker_hw  # reuse kernel half-width from above
                            _stamp_contam_sigma = float(
                                _ts_cfg_refine.get("sfft_stamp_contam_sigma", 5.0)
                            )
                            _stamp_contam_frac = float(
                                _ts_cfg_refine.get("sfft_stamp_contam_frac", 0.3)
                            )
                            _contam_mask = np.ones(len(ms), dtype=bool)
                            _n_contam = 0
                            # Pre-allocate coordinate grids for the standard stamp size
                            # (2*_stamp_r+1) to avoid per-source np.mgrid allocation
                            _stamp_size = 2 * _stamp_r + 1
                            _yy_grid, _xx_grid = np.mgrid[0:_stamp_size, 0:_stamp_size]
                            _xs_arr = ms["x_pix"].values
                            _ys_arr = ms["y_pix"].values
                            for _i in range(len(ms)):
                                _sx, _sy = _xs_arr[_i], _ys_arr[_i]
                                _xi, _yi = int(_sx), int(_sy)
                                for _img, _label in [
                                    (image, "science"),
                                    (template_image, "template"),
                                ]:
                                    _x0 = max(0, _xi - _stamp_r)
                                    _x1 = min(_img.shape[1], _xi + _stamp_r + 1)
                                    _y0 = max(0, _yi - _stamp_r)
                                    _y1 = min(_img.shape[0], _yi + _stamp_r + 1)
                                    _stamp = _img[_y0:_y1, _x0:_x1]
                                    _finite = np.isfinite(_stamp)
                                    if _finite.sum() < 10:
                                        continue
                                    # Central source flux (median of central 3x3)
                                    _cx = _xi - _x0
                                    _cy = _yi - _y0
                                    _c_lo_x = max(0, _cx - 1)
                                    _c_hi_x = min(_stamp.shape[1], _cx + 2)
                                    _c_lo_y = max(0, _cy - 1)
                                    _c_hi_y = min(_stamp.shape[0], _cy + 2)
                                    _central_flux = np.nanmedian(
                                        _stamp[_c_lo_y:_c_hi_y, _c_lo_x:_c_hi_x]
                                    )
                                    if (
                                        not np.isfinite(_central_flux)
                                        or _central_flux <= 0
                                    ):
                                        continue
                                    # Mask out central source region (within 1*FWHM)
                                    # Reuse pre-allocated grids; slice to actual stamp size
                                    # and offset by the per-source center
                                    _sh = _stamp.shape
                                    _dist2 = (
                                        _xx_grid[: _sh[0], : _sh[1]] - _cx
                                    ) ** 2 + (_yy_grid[: _sh[0], : _sh[1]] - _cy) ** 2
                                    _central_mask = _dist2 <= (_fwhm_broad_k**2)
                                    _outer = _finite & ~_central_mask
                                    if _outer.sum() < 10:
                                        continue
                                    # Check for secondary peak in the outer region
                                    _outer_vals = _stamp[_outer]
                                    _bg_med = np.nanmedian(_outer_vals)
                                    _bg_std = 1.4826 * np.nanmedian(
                                        np.abs(_outer_vals - _bg_med)
                                    )
                                    if not np.isfinite(_bg_std) or _bg_std <= 0:
                                        _bg_std = np.nanstd(_outer_vals) or 1.0
                                    _peak_val = np.nanmax(_stamp[_outer])
                                    # Secondary peak if: peak > bg + N*sigma AND
                                    # peak > fraction * central flux
                                    if (
                                        _peak_val
                                        > _bg_med + _stamp_contam_sigma * _bg_std
                                        and _peak_val
                                        > _stamp_contam_frac * _central_flux
                                    ):
                                        _contam_mask[_i] = False
                                        _n_contam += 1
                                        break  # no need to check other image
                            if _n_contam > 0 and _contam_mask.sum() >= 5:
                                logging.info(
                                    f"Stamp contamination check: removed {_n_contam} sources "
                                    f"(secondary peak > {_stamp_contam_sigma}sigma and "
                                    f">{_stamp_contam_frac * 100:.0f}% of central flux within "
                                    f"{_stamp_r}px stamp)"
                                )
                                ms = ms[_contam_mask]
                            elif _n_contam > 0:
                                logging.info(
                                    f"Stamp contamination check skipped: would remove "
                                    f"{_n_contam} sources leaving only "
                                    f"{_contam_mask.sum()} (< 5). Keeping all."
                                )

                        # --- PSF fit quality cuts ---
                        # The PSF fit (run above on the science image) produces
                        # cfit, qfit, reduced_chi2, and flags for each source.
                        # These directly measure whether the source is PSF-like:
                        #   - cfit: concentration fit (high = extended/blended)
                        #   - qfit: goodness-of-fit (high = bad fit)
                        #   - reduced_chi2: high = poor model fit
                        #   - flags: non-zero = fit problem
                        # Sources with bad PSF fits will bias the SFFT kernel
                        # because SFFT assumes all prior sources are point-like.
                        # (_ts_cfg_refine is already defined above, before the
                        # stamp contamination check.)
                        _psf_quality_mask = np.ones(len(ms), dtype=bool)
                        # Keep-floor shared by all four cuts.  Each cut used to
                        # check "enough left" against the un-cut count, so cuts
                        # could combine to strip far below the floor (e.g. qfit
                        # and chi2 each removing 3 from 8 -> 2).  The floor now
                        # applies to the accumulated mask and cuts degrade
                        # gracefully: once the floor is hit, only the
                        # worst-ranked flags are removed.
                        _psq_min_keep = max(
                            1,
                            int(_ts_cfg_refine.get("sfft_psf_quality_min_keep", 5)),
                        )

                        # cfit cut (concentration/shape)
                        # cfit measures how well the source profile matches the
                        # PSF model.  High cfit = extended or blended.  Default
                        # 5.0 rejects obviously extended sources while keeping
                        # marginally-fit stars.
                        if "cfit" in ms.columns:
                            _cfit = pd.to_numeric(ms["cfit"], errors="coerce").values
                            _cfit_max = float(_ts_cfg_refine.get("sfft_max_cfit", 5.0))
                            if _cfit_max > 0:
                                _psf_quality_mask = _psf_quality_cut(
                                    _psf_quality_mask,
                                    _psq_min_keep,
                                    np.isfinite(_cfit) & (_cfit > _cfit_max),
                                    _cfit,
                                    f"cfit (>{_cfit_max})",
                                )

                        # qfit cut (goodness-of-fit)
                        # qfit is the ratio of residual RMS to source flux.
                        # High qfit = poor PSF model fit = extended or blended.
                        # Default 1.0 rejects sources where residuals are as
                        # large as the source itself.
                        if "qfit" in ms.columns:
                            _qfit = pd.to_numeric(ms["qfit"], errors="coerce").values
                            _qfit_max = float(_ts_cfg_refine.get("sfft_max_qfit", 1.0))
                            if _qfit_max > 0:
                                _psf_quality_mask = _psf_quality_cut(
                                    _psf_quality_mask,
                                    _psq_min_keep,
                                    np.isfinite(_qfit) & (_qfit > _qfit_max),
                                    _qfit,
                                    f"qfit (>{_qfit_max})",
                                )

                        # reduced chi-squared cut
                        if "reduced_chi2" in ms.columns:
                            _chi2 = pd.to_numeric(
                                ms["reduced_chi2"], errors="coerce"
                            ).values
                            _chi2_max = float(
                                _ts_cfg_refine.get("sfft_max_reduced_chi2", 10.0)
                            )
                            if _chi2_max > 0:
                                _psf_quality_mask = _psf_quality_cut(
                                    _psf_quality_mask,
                                    _psq_min_keep,
                                    np.isfinite(_chi2) & (_chi2 > _chi2_max),
                                    _chi2,
                                    f"chi2 (>{_chi2_max})",
                                )

                        # PSF fit flags cut
                        if "flags" in ms.columns:
                            _flags = (
                                pd.to_numeric(ms["flags"], errors="coerce")
                                .fillna(0)
                                .astype(int)
                                .values
                            )
                            _flags_max = int(
                                _ts_cfg_refine.get("sfft_max_psf_flags", -1)
                            )
                            if _flags_max >= 0:
                                _psf_quality_mask = _psf_quality_cut(
                                    _psf_quality_mask,
                                    _psq_min_keep,
                                    _flags > _flags_max,
                                    _flags,
                                    f"flags (>{_flags_max})",
                                )

                        if _psf_quality_mask.sum() < len(ms):
                            ms = ms[_psf_quality_mask]

                        # --- Direct stamp-morphology check (both images) ---
                        # The catalog morphology cuts above are
                        # science-side only and silently no-op when the
                        # columns are absent; a source can also be
                        # stellar in science yet extended in the
                        # template -- flux-consistency matching never
                        # rejects galaxies because their aperture flux
                        # is stable between epochs.  Measure each
                        # prior's own radial-profile FWHM on a
                        # peak-recentred stamp in BOTH images and
                        # reject sources wider than
                        # sfft_stamp_fwhm_max_ratio x the frame PSF in
                        # either one.  A profile that never falls to
                        # half-max inside the window counts as
                        # extended; unmeasurable stamps (edge, masked)
                        # are kept but rank worst for the floor.
                        try:
                            _morph_max_r = float(
                                _ts_cfg_refine.get("sfft_stamp_fwhm_max_ratio", 1.6)
                            )
                        except (TypeError, ValueError):
                            _morph_max_r = 1.6
                        _morph_imgs = []
                        _fw_s_m = 0.0
                        if "image" in dir() and image is not None:
                            try:
                                _fw_s_m = float(ImageFWHM)
                            except (TypeError, ValueError):
                                _fw_s_m = 0.0
                            if np.isfinite(_fw_s_m) and _fw_s_m > 0:
                                _morph_imgs.append((image, _fw_s_m))
                        if "template_image" in dir() and template_image is not None:
                            try:
                                _fw_t_m = (
                                    float(template_fwhm)
                                    if "template_fwhm" in dir()
                                    else 0.0
                                )
                            except (TypeError, ValueError):
                                _fw_t_m = 0.0
                            if not np.isfinite(_fw_t_m) or _fw_t_m <= 0:
                                _fw_t_m = _fw_s_m
                            if _fw_t_m > 0:
                                _morph_imgs.append((template_image, _fw_t_m))
                        if (
                            _morph_max_r > 1.0
                            and _morph_imgs
                            and len(ms) > 0
                            and {"x_pix", "y_pix"}.issubset(ms.columns)
                        ):
                            try:
                                _morph_ratio = np.full(len(ms), np.nan)
                                _xs_m = np.asarray(ms["x_pix"].values, dtype=float)
                                _ys_m = np.asarray(ms["y_pix"].values, dtype=float)
                                for _mi in range(len(ms)):
                                    _worst_m = 0.0
                                    _any_m = False
                                    for _mim, _mfw in _morph_imgs:
                                        _mf = _stamp_radial_fwhm(
                                            _mim,
                                            _xs_m[_mi],
                                            _ys_m[_mi],
                                            _mfw,
                                        )
                                        if np.isfinite(_mf):
                                            _any_m = True
                                            _worst_m = max(_worst_m, _mf / _mfw)
                                    if _any_m:
                                        _morph_ratio[_mi] = _worst_m
                                _morph_bad = np.isfinite(_morph_ratio) & (
                                    _morph_ratio > _morph_max_r
                                )
                                (
                                    _morph_keep,
                                    _n_morph_rm,
                                    _n_morph_flag,
                                ) = _keep_floor_cut(
                                    np.ones(len(ms), dtype=bool),
                                    _morph_bad,
                                    _morph_ratio,
                                    _psq_min_keep,
                                )
                                if _n_morph_rm > 0:
                                    logging.info(
                                        f"Stamp morphology check: removed "
                                        f"{_n_morph_rm} of {_n_morph_flag} "
                                        f"extended priors (stamp FWHM > "
                                        f"{_morph_max_r:.2f}x the frame PSF "
                                        f"in science or template; "
                                        f"min_keep={_psq_min_keep})."
                                    )
                                    ms = ms[_morph_keep]
                                elif _n_morph_flag > 0:
                                    logging.info(
                                        f"Stamp morphology check: "
                                        f"{_n_morph_flag} extended priors "
                                        f"flagged but pool is at "
                                        f"min_keep={_psq_min_keep}; "
                                        f"keeping all."
                                    )
                            except Exception as _morph_err:
                                logging.debug(
                                    f"Stamp morphology check failed "
                                    f"(non-fatal): {_morph_err}"
                                )

                        # --- FFT power-spectrum outlier rejection ---
                        # Same technique used by the PSF build (psf.py
                        # detect_fft_outliers): extract a cutout around each
                        # source in BOTH the science and template images,
                        # compute 2D FFT power spectra, and reject sources
                        # whose power spectrum deviates significantly from the
                        # median in EITHER image.
                        #
                        # Checking both images is critical: a source could be
                        # point-like in the science image but extended/blended
                        # in the template (e.g., a galaxy that's sharper in
                        # the science due to better seeing, or a neighbour that
                        # only appears in one image).  The SFFT kernel fit
                        # convolves one image to match the other, so both must
                        # have clean point sources.
                        #
                        # This catches:
                        #   - Extended sources (different spatial frequency content)
                        #   - Blended sources (double-peaked power spectrum)
                        #   - Diffraction-spike-contaminated sources (high-freq power)
                        #   - Sources with invisible neighbours (asymmetric spectrum)
                        #   - Sources that are point-like in one image but not the other
                        _fft_cfg_sfft = _ts_cfg_refine
                        _do_fft_sfft = _fft_cfg_sfft.get("sfft_fft_rejection", True)
                        _fft_n_sigma = float(_fft_cfg_sfft.get("sfft_fft_n_sigma", 4.0))
                        _fft_min_keep = max(
                            3, int(_fft_cfg_sfft.get("sfft_min_prior_sources", 3))
                        )
                        # Collect available images: always check science, and
                        # also template if available.
                        _fft_images = {}
                        if "image" in dir() and image is not None:
                            _fft_images["science"] = np.asarray(image, dtype=float)
                        if "template_image" in dir() and template_image is not None:
                            _fft_images["template"] = np.asarray(
                                template_image, dtype=float
                            )

                        if (
                            _do_fft_sfft
                            and len(ms) >= 4
                            and {"x_pix", "y_pix"}.issubset(ms.columns)
                            and len(_fft_images) >= 1
                        ):
                            try:
                                _fft_cutout_r = int(
                                    max(
                                        (
                                            _ker_hw
                                            if "_ker_hw" in dir() and _ker_hw
                                            else 0
                                        ),
                                        int(2 * ImageFWHM),
                                    )
                                )

                                _fft_cutouts_by_img = {}  # {img_label: [cutout or None per source]}
                                _fft_valid_by_img = {}  # {img_label: [bool per source]}
                                for _img_label, _img_arr in _fft_images.items():
                                    _cuts = []
                                    _vals = []
                                    for _sx, _sy in zip(
                                        ms["x_pix"].values, ms["y_pix"].values
                                    ):
                                        _v, _c = _extract_fft_cutout(
                                            _img_arr, _sx, _sy, _fft_cutout_r
                                        )
                                        _cuts.append(_c)
                                        _vals.append(_v)
                                    _fft_cutouts_by_img[_img_label] = _cuts
                                    _fft_valid_by_img[_img_label] = _vals

                                _fft_metrics_by_img = {}
                                _fft_valid_idxs_by_img = {}
                                for _img_label in _fft_images:
                                    _m, _vi = _compute_fft_metrics(
                                        _fft_cutouts_by_img[_img_label]
                                    )
                                    _fft_metrics_by_img[_img_label] = _m
                                    _fft_valid_idxs_by_img[_img_label] = _vi

                                # A source is valid only if it has a valid cutout
                                # in ALL available images.
                                _all_valid = np.ones(len(ms), dtype=bool)
                                for _img_label in _fft_images:
                                    for _i, _v in enumerate(
                                        _fft_valid_by_img[_img_label]
                                    ):
                                        if not _v:
                                            _all_valid[_i] = False

                                # Compute combined FFT deviation: take the MAX
                                # deviation across images (worst case).  A source
                                # is rejected if it's an outlier in EITHER image.
                                _combined_metrics = np.full(len(ms), np.nan)
                                _vi_offset = {lbl: 0 for lbl in _fft_images}
                                for _i in range(len(ms)):
                                    if not _all_valid[_i]:
                                        continue
                                    _max_dev = 0.0
                                    for _img_label in _fft_images:
                                        _vi = _fft_valid_idxs_by_img[_img_label]
                                        if _i in _vi:
                                            _idx = _vi.index(_i)
                                            _m = _fft_metrics_by_img[_img_label]
                                            if _m is not None and _idx < len(_m):
                                                _dev = _m[_idx]
                                                if np.isfinite(_dev):
                                                    _max_dev = max(_max_dev, _dev)
                                    _combined_metrics[_i] = _max_dev

                                # Two-tier rejection: severe outliers
                                # (>= 1.5x sigma) are genuine defects and are
                                # removed unconditionally; marginal outliers
                                # (sigma..1.5x) and unverifiable sources
                                # (invalid cutout) are removed only while the
                                # keep-floor permits, worst-ranked first.  A
                                # sparse field used to lose its last usable
                                # priors to borderline FFT flags because the
                                # strict threshold applied whenever >=3 rows
                                # survived.
                                _relaxed = _fft_n_sigma * 1.5
                                _fft_dev = np.where(
                                    np.isfinite(_combined_metrics),
                                    _combined_metrics,
                                    -np.inf,
                                )
                                _fft_severe = _all_valid & (_fft_dev >= _relaxed)
                                _fft_soft = (~_all_valid) | (
                                    _all_valid
                                    & (_fft_dev >= _fft_n_sigma)
                                    & ~_fft_severe
                                )
                                # Unverifiable rows rank worst for partial removal.
                                _fft_rank = np.where(~_all_valid, np.inf, _fft_dev)
                                _fft_floor = max(_fft_min_keep, _psq_min_keep)
                                _fft_keep, _n_soft_removed, _n_soft_flagged = (
                                    _keep_floor_cut(
                                        ~_fft_severe,
                                        _fft_soft,
                                        _fft_rank,
                                        _fft_floor,
                                    )
                                )
                                _n_severe = int(_fft_severe.sum())

                                _n_fft_rej = int((~_fft_keep).sum())
                                _n_fft_keep = int(_fft_keep.sum())
                                _img_labels_str = "+".join(_fft_images.keys())

                                if _n_fft_rej > 0:
                                    for _i in range(len(ms)):
                                        if _fft_keep[_i]:
                                            continue
                                        _sx = ms["x_pix"].values[_i]
                                        _sy = ms["y_pix"].values[_i]
                                        _reasons = []
                                        for _img_label in _fft_images:
                                            if not _fft_valid_by_img[_img_label][_i]:
                                                _reasons.append(
                                                    f"{_img_label}:invalid cutout"
                                                )
                                            else:
                                                _vi = _fft_valid_idxs_by_img[_img_label]
                                                if _i in _vi:
                                                    _idx = _vi.index(_i)
                                                    _m = _fft_metrics_by_img[_img_label]
                                                    if _m is not None and _idx < len(
                                                        _m
                                                    ):
                                                        _reasons.append(
                                                            f"{_img_label}:dev={_m[_idx]:.1f}"
                                                        )
                                        logging.debug(
                                            "SFFT FFT rejected source (%.1f, %.1f): %s",
                                            _sx,
                                            _sy,
                                            ", ".join(_reasons),
                                        )

                                if _n_fft_rej > 0:
                                    logging.info(
                                        f"SFFT FFT rejection: removed\n"
                                        f"    {_n_fft_rej} sources "
                                        f"({_n_severe} severe >= "
                                        f"{_relaxed:.1f} sigma, "
                                        f"{_n_soft_removed} of "
                                        f"{_n_soft_flagged} marginal/invalid "
                                        f"above {_fft_n_sigma} sigma; "
                                        f"min_keep={_fft_floor}, "
                                        f"cutout_r={_fft_cutout_r} px, "
                                        f"images={_img_labels_str}, kept=\n"
                                        f"    {_n_fft_keep}/{len(ms)})."
                                    )
                                    ms = ms[_fft_keep]
                                elif _n_severe > 0 or _n_soft_flagged > 0:
                                    logging.info(
                                        f"SFFT FFT rejection skipped: floor "
                                        f"{_fft_floor} reached; keeping all "
                                        f"{len(ms)} sources."
                                    )
                                elif len(ms) >= 4:
                                    _n_valid = int(_all_valid.sum())
                                    if _n_valid < 4:
                                        logging.info(
                                            "SFFT FFT rejection skipped: only %d "
                                            "valid cutouts in %s (need >= 4).",
                                            _n_valid,
                                            _img_labels_str,
                                        )
                            except Exception as _fft_err:
                                logging.debug(
                                    "SFFT FFT rejection failed (non-fatal): %s",
                                    _fft_err,
                                )

                        n_after_refine = len(ms)
                        if n_after_refine < n_before_refine:
                            logging.info(
                                f"Source refinement: {n_before_refine} -> {n_after_refine} sources "
                                f"({n_before_refine - n_after_refine} removed)"
                            )
                        if n_after_refine < 5:
                            logging.warning(
                                f"Only {n_after_refine} vetted point-source\n"
                                f"    priors remain after refinement (was\n"
                                f"    {n_before_refine}). SFFT kernel fit may\n"
                                f"    be under-constrained; consider providing\n"
                                f"    more sources or relaxing quality cuts if\n"
                                f"    kernel residuals are poor."
                            )

                        MatchingSources = ms
                        MatchingSources["prior_stamp_vetted"] = True
                    except Exception as e:
                        if MatchingSources is not None and not MatchingSources.empty:
                            MatchingSources["prior_stamp_vetted"] = False
                        logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
                            "Refining matching sources for SFFT/HOTPANTS\n"
                            "    failed (non-fatal): %s.\n"
                            "    Unrefined sources (%d) will be passed to\n"
                            "    SFFT -- kernel quality may be degraded.",
                            e,
                            len(MatchingSources) if MatchingSources is not None else 0,
                        )

                    # For ZOGY: same stars for both PSFs; keep native pixel convention
                    if (
                        "zogy"
                        in str(
                            input_yaml["template_subtraction"].get("method", "")
                        ).lower()
                        and not MatchingSources.empty
                    ):
                        df_zogy_science = MatchingSources[["x_pix", "y_pix"]].copy()
                        try:
                            tz = template_sources.loc[MatchingSources.index].copy()
                            if (
                                "x_centroid" in tz.columns
                                and "y_centroid" in tz.columns
                                and tz["x_centroid"].notna().all()
                                and tz["y_centroid"].notna().all()
                            ):
                                df_zogy_template = tz[
                                    ["x_centroid", "y_centroid"]
                                ].rename(
                                    columns={
                                        "x_centroid": "x_pix",
                                        "y_centroid": "y_pix",
                                    }
                                )
                            else:
                                df_zogy_template = tz[["x_pix", "y_pix"]].copy()
                        except Exception as _e:
                            logging.debug(
                                "Could not extract ZOGY template source "
                                "positions; reusing science positions: %s",
                                _e,
                            )
                            df_zogy_template = df_zogy_science.copy()
                    else:
                        df_zogy_science = None
                        df_zogy_template = None

                    ConsistentSources = MatchingSources[
                        ["x_pix", "y_pix"]
                    ].values.tolist()

                    sub_method = str(
                        input_yaml["template_subtraction"]["method"]
                    ).lower()
                    stamp_loc = (
                        os.path.join(write_dir, "stamps_positions.txt")
                        if sub_method == "hotpants"
                        else None
                    )
                    # Write coordinates to a stamp positions text file for HOTPANTS.
                    # HOTPANTS expects 1-based FITS-style pixel coordinates, so add +1.
                    if stamp_loc is not None:
                        with open(stamp_loc, "w") as f:
                            for x, y in ConsistentSources:
                                f.write(f"{x + 1} {y + 1}\n")

                else:
                    ConsistentSources = []
                    MatchingSources = pd.DataFrame(columns=["x_pix", "y_pix"])

                logging.info("%s consistent sources found.", len(ConsistentSources))
            else:
                ConsistentSources = []
                MatchingSources = pd.DataFrame(columns=["x_pix", "y_pix"])
                logging.info("Insufficient sources for matching ")

            # --- Sparse-field prior supplementation ---
            # A sparse field can exhaust the detections long before
            # the kernel is constrained: flux consistency needs a
            # measurable flux pair, which faint stars fail.  When
            # too few priors survive, pull additional stellar
            # positions from the cleaned photometric catalog.  Only
            # positions NOT covered by a science detection are
            # offered: a catalog row matching a rejected detection
            # would re-admit a source the flux-consistency or
            # refinement stages already vetoed (e.g. variables),
            # while a catalog-only position is a star the shallow
            # science detection simply missed.  Each candidate must
            # look like a measurable, non-extended star in BOTH
            # image stamps; the target and known variables are
            # banned explicitly because this path bypasses flux
            # consistency.  Runs on the no-match path too: when the
            # cross-match starves entirely, catalog astrometry still
            # knows where the stars are.
            _supp_cfg = input_yaml.get("template_subtraction", {}) or {}
            if (
                bool(_supp_cfg.get("sfft_sparse_prior_supplement", True))
                and MatchingSources is not None
            ):
                try:
                    _supp_target = int(_supp_cfg.get("sfft_sparse_prior_target", 20))
                    _supp_max_add = int(_supp_cfg.get("sfft_sparse_prior_max_add", 30))
                    _supp_max_r = float(_supp_cfg.get("sfft_stamp_fwhm_max_ratio", 1.6))
                except (TypeError, ValueError):
                    _supp_target, _supp_max_add, _supp_max_r = 20, 30, 1.6
                if (
                    _supp_max_r > 1.0
                    and len(MatchingSources) < _supp_target
                    and "CatalogPriorsPool" in dir()
                    and CatalogPriorsPool is not None
                    and len(CatalogPriorsPool) > 0
                    and {"x_pix", "y_pix"}.issubset(MatchingSources.columns)
                    and "image" in dir()
                    and image is not None
                    and "template_image" in dir()
                    and template_image is not None
                ):
                    try:
                        _ban_list = []
                        try:
                            _txp = float(input_yaml.get("target_x_pix", np.nan))
                            _typ = float(input_yaml.get("target_y_pix", np.nan))
                            if np.isfinite(_txp) and np.isfinite(_typ):
                                _ban_list.append([_txp, _typ])
                        except (TypeError, ValueError):
                            pass
                        if (
                            "variable_sources" in dir()
                            and variable_sources is not None
                            and len(variable_sources) > 0
                            and {"RA", "DEC"}.issubset(variable_sources.columns)
                            and "imageWCS" in dir()
                            and imageWCS is not None
                        ):
                            try:
                                _vx, _vy = imageWCS.all_world2pix(
                                    variable_sources["RA"].values,
                                    variable_sources["DEC"].values,
                                    0,
                                )
                                _vxy = np.column_stack([_vx, _vy])
                                _ban_list.extend(
                                    _vxy[np.isfinite(_vxy).all(axis=1)].tolist()
                                )
                            except Exception as _e:
                                logging.debug(
                                    "Variable-source ban positions could not "
                                    "be projected; skipping them: %s",
                                    _e,
                                )
                        _ban_xy = (
                            np.asarray(_ban_list, dtype=float).reshape(-1, 2)
                            if _ban_list
                            else np.empty((0, 2))
                        )
                        _ms_xy = MatchingSources[["x_pix", "y_pix"]].to_numpy(
                            dtype=float
                        )
                        _ms_xy = _ms_xy[np.isfinite(_ms_xy).all(axis=1)]
                        _cov_xy = (
                            image_sources[["x_pix", "y_pix"]].to_numpy(dtype=float)
                            if (
                                "image_sources" in dir()
                                and image_sources is not None
                                and {"x_pix", "y_pix"}.issubset(image_sources.columns)
                            )
                            else np.empty((0, 2))
                        )
                        _tpl_bad_mask = ~np.isfinite(template_image)
                        if (
                            "template_weight_path" in dir()
                            and template_weight_path is not None
                            and os.path.isfile(template_weight_path)
                        ):
                            try:
                                _tpl_wt_supp = get_image(template_weight_path)
                                if np.shape(_tpl_wt_supp) == template_image.shape:
                                    _tpl_bad_mask |= ~np.isfinite(_tpl_wt_supp) | (
                                        _tpl_wt_supp <= 0
                                    )
                            except Exception as _e:
                                logging.debug(
                                    "Could not read template weight map %s; "
                                    "skipping weight-based masking: %s",
                                    template_weight_path,
                                    _e,
                                )
                        _supp_xy = _sparse_prior_supplement(
                            CatalogPriorsPool,
                            _ms_xy,
                            _cov_xy,
                            _ban_xy,
                            image,
                            template_image,
                            ImageFWHM,
                            (template_fwhm if "template_fwhm" in dir() else ImageFWHM),
                            _supp_max_r,
                            max_add=min(
                                _supp_max_add,
                                _supp_target - len(MatchingSources),
                            ),
                            sat_sci=saturate,
                            sat_ref=(
                                _safe_header_saturate(template_header)
                                if "template_header" in dir()
                                else np.nan
                            ),
                            mask_sci=hardware_defects_mask,
                            mask_ref=_tpl_bad_mask,
                        )
                        if len(_supp_xy) > 0:
                            MatchingSources = pd.concat(
                                [
                                    MatchingSources,
                                    pd.DataFrame(
                                        {
                                            "x_pix": _supp_xy[:, 0],
                                            "y_pix": _supp_xy[:, 1],
                                            "prior_origin": "sparse_catalog",
                                            "prior_flux_vetted": False,
                                            "prior_stamp_vetted": True,
                                        }
                                    ),
                                ],
                                ignore_index=True,
                            )
                            ConsistentSources = MatchingSources[
                                ["x_pix", "y_pix"]
                            ].values.tolist()
                            # The HOTPANTS stamp file was already written
                            # without the supplemented positions; refresh
                            # it so the stamp list stays in sync.
                            if "stamp_loc" in dir() and stamp_loc is not None:
                                with open(stamp_loc, "w") as f:
                                    for sx, sy in ConsistentSources:
                                        f.write(f"{sx + 1} {sy + 1}\n")
                            logging.info(
                                f"Sparse-field supplement: added "
                                f"{len(_supp_xy)} catalog prior "
                                f"positions (morphology-vetted in "
                                f"both images) -> "
                                f"{len(MatchingSources)} priors."
                            )
                    except Exception as _supp_err:
                        logging.debug(
                            f"Sparse-field prior supplement failed "
                            f"(non-fatal): {_supp_err}"
                        )

            # Allow manual override of matching sources via YAML config
            manual_sources = input_yaml["template_subtraction"].get(
                "sfft_manual_matching_sources"
            )
            if manual_sources is not None and len(manual_sources) > 0:
                logging.info(
                    f"Using {len(manual_sources)} manual matching sources from config (sfft_manual_matching_sources)"
                )
                ConsistentSources = [[float(x), float(y)] for x, y in manual_sources]
                # Downstream code reads MatchingSources even when the override
                # bypassed the matching step that would have populated it.
                MatchingSources = pd.DataFrame(
                    ConsistentSources, columns=["x_pix", "y_pix"]
                )
                MatchingSources["prior_origin"] = "manual"
                MatchingSources["prior_flux_vetted"] = False
                MatchingSources["prior_stamp_vetted"] = False

            #  Variable Sources
            # stamp_loc = None
            if len(variable_sources) > 0:
                # quiet=True: SIP distortion inverses return NaN at
                # non-converging coordinates instead of raising NoConvergence.
                try:
                    xpix_variable_sources, ypix_variable_sources = (
                        imageWCS.all_world2pix(
                            variable_sources["RA"].values,
                            variable_sources["DEC"].values,
                            wcs_origin,
                            quiet=True,
                        )
                    )
                except TypeError:
                    xpix_variable_sources, ypix_variable_sources = (
                        imageWCS.all_world2pix(
                            variable_sources["RA"].values,
                            variable_sources["DEC"].values,
                            wcs_origin,
                        )
                    )
                variable_sources["x_pix"] = xpix_variable_sources
                variable_sources["y_pix"] = ypix_variable_sources
                _conv_ok = np.isfinite(variable_sources["x_pix"]) & np.isfinite(
                    variable_sources["y_pix"]
                )
                if not _conv_ok.all():
                    logging.info(
                        "Dropped %d/%d variable sources with non-convergent "
                        "WCS distortion inversion.",
                        int((~_conv_ok).sum()),
                        len(variable_sources),
                    )
                    variable_sources = variable_sources[_conv_ok]
                border = 1.5 * ImageFWHM
                height, width = image.shape
                mask_x = (variable_sources["x_pix"] >= border) & (
                    variable_sources["x_pix"] < width - border
                )
                mask_y = (variable_sources["y_pix"] >= border) & (
                    variable_sources["y_pix"] < height - border
                )
                variable_sources = variable_sources[mask_x & mask_y]

                # Build 1-based (x, y) pairs for SFFT's XY_PriorBan without
                # mutating variable_sources: those coords stay 0-based for all
                # SExtractor masking calls that come before AND after this point.
                masked_sources = (
                    variable_sources[["x_pix", "y_pix"]].values + 1.0
                ).tolist()
            else:
                masked_sources = []

            # Prior-free SFFT retries bypass the vetted-source list, so every
            # configured transient must remain banned even when it is absent
            # from the variable-source catalog.  The primary target is the
            # transient being measured: it can appear in SFFT's own
            # detection list but must never seed a kernel prior.
            try:
                _ptx = float(input_yaml.get("target_x_pix"))
                _pty = float(input_yaml.get("target_y_pix"))
            except (TypeError, ValueError):
                _ptx = _pty = np.nan
            if np.isfinite(_ptx) and np.isfinite(_pty):
                _p_border = 1.5 * float(ImageFWHM)
                _p_ny, _p_nx = image.shape
                if (
                    _p_border <= _ptx < _p_nx - _p_border
                    and _p_border <= _pty < _p_ny - _p_border
                ):
                    # Same 1-based convention as the variable-source and
                    # additional-target bans for XY_PriorBan.
                    masked_sources.append([_ptx + 1.0, _pty + 1.0])
            _additional_mask_xy = _additional_target_sfft_ban_xy(
                input_yaml,
                imageWCS,
                image.shape,
                ImageFWHM,
                wcs_origin,
            )
            if _additional_mask_xy:
                masked_sources.extend(_additional_mask_xy)
                logging.info(
                    "Added %d additional target position(s) to the SFFT prior ban.",
                    len(_additional_mask_xy),
                )

            #  ZOGY Method: build science and template PSF.
            # The template PSF is best built from stars selected
            # independently on the (usually deeper) reference - that
            # selection needs no matched sources, so a sparse matched pool
            # must not gate the whole block.  The science PSF uses the
            # matched stars when enough exist; otherwise the photometry
            # ePSF written earlier (PSF_model_image_<base>) is picked up
            # by _pick_psf() in subtract().
            _zogy_sci_psf = None
            _zogy_tpl_psf = None
            if (
                "zogy"
                in str(input_yaml["template_subtraction"].get("method", "")).lower()
            ):
                _zogy_min_stars = max(
                    1,
                    int(
                        input_yaml["template_subtraction"].get("zogy_min_psf_stars", 3)
                        or 3
                    ),
                )
                # zogy_psf="auto" keeps the ePSF-first build order and
                # only writes an analytic stamp when no empirical model
                # materialises; "analytic" skips the ePSF builds and
                # always hands ZOGY the fitted composite-Moffat model.
                _zogy_psf_mode = (
                    str(input_yaml["template_subtraction"].get("zogy_psf", "auto"))
                    .strip()
                    .lower()
                )
                if _zogy_psf_mode not in ("auto", "analytic"):
                    logging.warning(
                        "Unknown zogy_psf=%r; using 'auto'.",
                        _zogy_psf_mode,
                    )
                    _zogy_psf_mode = "auto"
                template_image, template_header = get_image_and_header(templateFpath)
                use_independent_template_psf = input_yaml["template_subtraction"].get(
                    "zogy_template_psf_independent", True
                )
                df_zogy_template_indep = None
                if use_independent_template_psf:
                    try:
                        (
                            template_fwhm,
                            template_fwhm_sources,
                            template_scale,
                        ) = Find_FWHM(input_yaml=input_yaml).measure_image(
                            image=template_image,
                        )
                        template_isolated = Find_FWHM(
                            input_yaml=input_yaml
                        ).filter_isolated_sources(
                            template_fwhm_sources, min_distance=template_scale
                        )
                        if len(template_isolated) >= _zogy_min_stars:
                            template_isolated = Catalog(input_yaml=input_yaml).recenter(
                                template_isolated,
                                template_image,
                                boxsize=template_scale,
                                error=None,
                            )
                            xcol = (
                                "x_pix" if "x_pix" in template_isolated.columns else "x"
                            )
                            ycol = (
                                "y_pix" if "y_pix" in template_isolated.columns else "y"
                            )
                            df_zogy_template_indep = template_isolated[
                                [xcol, ycol]
                            ].copy()
                            df_zogy_template_indep.columns = ["x_pix", "y_pix"]
                        else:
                            logging.info(
                                "Only %d isolated stars on reference.",
                                len(template_isolated),
                            )
                    except Exception as e:
                        log_warning_from_exception(
                            logging.getLogger(),
                            "Independent template PSF star selection failed",
                            e,
                        )
                n_matched_t = 0 if df_zogy_template is None else len(df_zogy_template)
                # Prefer independently selected stars (vetted isolated on
                # the reference); fall back to matched positions, then to
                # a thin independent pool when the matched pool is smaller.
                if (
                    df_zogy_template_indep is not None
                    and len(df_zogy_template_indep) >= 5
                ):
                    df_zogy_template_build = df_zogy_template_indep
                    logging.info(
                        "Building ZOGY template PSF from %d stars selected "
                        "on reference "
                        "(zogy_template_psf_independent=True).",
                        len(df_zogy_template_build),
                    )
                elif n_matched_t >= _zogy_min_stars:
                    df_zogy_template_build = df_zogy_template
                    logging.info(
                        "Building ZOGY template PSF from %d science-matched stars.",
                        n_matched_t,
                    )
                elif df_zogy_template_indep is not None:
                    df_zogy_template_build = df_zogy_template_indep
                    logging.info(
                        "Building ZOGY template PSF from only %d isolated "
                        "reference stars (matched pool: %d).",
                        len(df_zogy_template_build),
                        n_matched_t,
                    )
                else:
                    df_zogy_template_build = None
                    logging.warning(
                        "ZOGY: too few stars for a template PSF "
                        "(independent=%d, matched=%d); ZOGY will fall "
                        "back to SFFT.",
                        0
                        if df_zogy_template_indep is None
                        else len(df_zogy_template_indep),
                        n_matched_t,
                    )
                # PSF.build names its output from the image fpath base
                # (the staged copy name), not input_yaml["base"].
                _psf_base = str(
                    input_yaml.get("_psf_base_override")
                    or os.path.basename(input_yaml["fpath"]).split(".")[0]
                )
                _tpl_psf_file = os.path.join(
                    write_dir,
                    f"PSF_model_template_{_psf_base}.fits",
                )
                if _zogy_psf_mode == "analytic":
                    # Fitted composite Moffat on the reference star pool.
                    # Written under a ZOGY-specific name and passed to
                    # subtract() explicitly so it cannot be mistaken for
                    # a photometry ePSF product.
                    _zogy_tpl_psf = os.path.join(
                        write_dir, f"ZOGY_PSF_template_{_psf_base}.fits"
                    )
                    try:
                        _tpl_fwhm_an = _zogy_fwhm_fallback(
                            template_fwhm,
                            template_header.get("FWHM"),
                            ImageFWHM,
                        )
                        _tpl_stars = _analytic_star_cutouts(
                            template_image,
                            df_zogy_template_build,
                            int(2 * np.ceil(6.0 * _tpl_fwhm_an) + 1),
                        )
                        _write_analytic_psf_stamp(
                            _zogy_tpl_psf,
                            _tpl_fwhm_an,
                            input_yaml,
                            n_stars=len(_tpl_stars),
                            stars=_tpl_stars or None,
                        )
                        logging.info(
                            "ZOGY: fitted analytic template PSF "
                            "(zogy_psf=analytic, %d star cutouts, "
                            "FWHM %.2f px) -> %s",
                            len(_tpl_stars),
                            _tpl_fwhm_an,
                            os.path.basename(_zogy_tpl_psf),
                        )
                    except Exception as e:
                        _zogy_tpl_psf = None
                        log_warning_from_exception(
                            logging.getLogger(),
                            "ZOGY analytic template-PSF build failed; "
                            "ZOGY will fall back to SFFT",
                            e,
                        )
                else:
                    if df_zogy_template_build is not None:
                        try:
                            # Give the build the same template-side bad-pixel
                            # map used for prior-source vetting above
                            # (non-finite pixels plus zero/non-finite weight),
                            # so candidates on dead coverage are excluded
                            # rather than only NaN-flagged ones.
                            _tpl_build_mask = ~np.isfinite(np.asarray(template_image))
                            try:
                                if (
                                    "template_weight_path" in dir()
                                    and template_weight_path is not None
                                    and os.path.isfile(template_weight_path)
                                ):
                                    _tpl_wt_b = get_image(template_weight_path)
                                    if np.shape(_tpl_wt_b) == template_image.shape:
                                        _tpl_build_mask |= ~np.isfinite(_tpl_wt_b) | (
                                            _tpl_wt_b <= 0
                                        )
                            except Exception as _wt_exc:
                                logging.debug(
                                    "Template weight-map read failed; "
                                    "ePSF build mask uses NaN pixels "
                                    "only: %s",
                                    _wt_exc,
                                )
                            PSF(
                                image=template_image,
                                input_yaml=input_yaml,
                                header=template_header,
                            ).build(
                                psfSources=df_zogy_template_build,
                                mask=_tpl_build_mask,
                                make_template_psf=True,
                                filename_prefix="PSF_model_template",
                            )
                        except Exception as e:
                            log_warning_from_exception(
                                logging.getLogger(),
                                "ZOGY template PSF build failed",
                                e,
                            )
                    if not os.path.exists(_tpl_psf_file):
                        # The ePSF build can produce no model on starved
                        # fields (non-converged + out-of-band FWHM, too
                        # few settled stars).  ZOGY only needs a
                        # plausible PSF for its matched filter - write
                        # an analytic composite-Moffat stamp, fitted to
                        # the reference stars when they exist, rather
                        # than falling to SFFT.
                        try:
                            _tpl_fwhm_fb = _zogy_fwhm_fallback(
                                template_fwhm,
                                template_header.get("FWHM"),
                                ImageFWHM,
                            )
                            _tpl_stars = _analytic_star_cutouts(
                                template_image,
                                df_zogy_template_build,
                                int(2 * np.ceil(6.0 * _tpl_fwhm_fb) + 1),
                            )
                            _write_analytic_psf_stamp(
                                _tpl_psf_file,
                                _tpl_fwhm_fb,
                                input_yaml,
                                n_stars=len(_tpl_stars),
                                stars=_tpl_stars or None,
                            )
                            logging.warning(
                                "ZOGY: template ePSF build produced no "
                                "model; wrote %s PSF stamp "
                                "(FWHM %.2f px, %d stars) so ZOGY can "
                                "still run.",
                                "fitted analytic composite"
                                if _tpl_stars
                                else "canonical Moffat",
                                _tpl_fwhm_fb,
                                len(_tpl_stars),
                            )
                        except Exception as e:
                            log_warning_from_exception(
                                logging.getLogger(),
                                "ZOGY analytic template-PSF fallback "
                                "failed; ZOGY will fall back to SFFT",
                                e,
                            )
                # Science PSF: a dedicated matched-star build needs >=5
                # stars.  Below that the photometry ePSF written earlier
                # (built from the full vetted pool) is the better model
                # and is picked up by _pick_psf(); a small matched-star
                # build only runs as a last resort when no photometry
                # ePSF file exists.
                n_matched_s = 0 if df_zogy_science is None else len(df_zogy_science)
                _sci_psf_file = os.path.join(
                    write_dir,
                    f"PSF_model_image_{_psf_base}.fits",
                )

                _epsf_on_disk = _science_psf_models_on_disk(write_dir, _psf_base)
                _phot_analytic = epsf_model is not None and str(
                    psf_model_kind
                ).lower().startswith("analytic")

                if _zogy_psf_mode == "analytic":
                    _zogy_sci_psf = os.path.join(
                        write_dir, f"ZOGY_PSF_image_{_psf_base}.fits"
                    )
                    try:
                        _fwhm, _how = _write_sci_analytic_stamp(
                            _zogy_sci_psf,
                            ImageFWHM,
                            _phot_analytic,
                            epsf_model,
                            input_yaml,
                            image,
                            psf_source_pool,
                            df_zogy_science,
                            hardware_defects_mask,
                        )
                        logging.info(
                            "ZOGY: analytic science PSF stamp "
                            "(zogy_psf=analytic, %s, FWHM %.2f px) -> %s",
                            _how,
                            _fwhm,
                            os.path.basename(_zogy_sci_psf),
                        )
                    except Exception as e:
                        _zogy_sci_psf = None
                        log_warning_from_exception(
                            logging.getLogger(),
                            "ZOGY analytic science-PSF build failed; "
                            "ZOGY will fall back to SFFT",
                            e,
                        )
                elif (
                    not _phot_analytic
                    and not _epsf_on_disk
                    and n_matched_s >= _zogy_min_stars
                ):
                    # A matched-star rebuild on a subset of the same
                    # pool cannot improve on a model the photometry
                    # stage already vetted, so it runs only when the
                    # photometry stage left no ePSF on disk - a
                    # ZOGY-specific build is the last resort, not the
                    # default.
                    try:
                        PSF(
                            image=image,
                            input_yaml=input_yaml,
                            header=header,
                        ).build(
                            psfSources=df_zogy_science,
                            mask=hardware_defects_mask,
                            background_rms=background_rms,
                            filename_prefix="PSF_model_image",
                        )
                    except Exception as e:
                        log_warning_from_exception(
                            logging.getLogger(),
                            "ZOGY science PSF build failed",
                            e,
                        )
                _epsf_on_disk = _science_psf_models_on_disk(write_dir, _psf_base)
                if (
                    _zogy_psf_mode != "analytic"
                    and not _epsf_on_disk
                    and not os.path.exists(_sci_psf_file)
                ):
                    try:
                        _fwhm, _how = _write_sci_analytic_stamp(
                            _sci_psf_file,
                            ImageFWHM,
                            _phot_analytic,
                            epsf_model,
                            input_yaml,
                            image,
                            psf_source_pool,
                            df_zogy_science,
                            hardware_defects_mask,
                        )
                        logging.warning(
                            "ZOGY: no science ePSF available; wrote "
                            "analytic PSF stamp (%s, FWHM %.2f px) so "
                            "ZOGY can still run.",
                            _how,
                            _fwhm,
                        )
                    except Exception as e:
                        log_warning_from_exception(
                            logging.getLogger(),
                            "ZOGY analytic science-PSF fallback failed; "
                            "ZOGY will fall back to SFFT",
                            e,
                        )
                elif _zogy_psf_mode != "analytic":
                    logging.info(
                        "ZOGY: %d matched sources; %s for the science PSF.",
                        n_matched_s,
                        "reusing the photometry ePSF"
                        if _epsf_on_disk
                        else "no usable PSF source - ZOGY will fall back to SFFT",
                    )

            try:
                sfft_matched_sources = os.path.join(
                    write_dir, f"SFFT_Matching_Sources_{input_yaml['base']}.csv"
                )
                sfft_matched_sources_legacy = os.path.join(
                    write_dir, "SFFT_Matching_Sources.csv"
                )
                if not os.path.exists(sfft_matched_sources) and os.path.exists(
                    sfft_matched_sources_legacy
                ):
                    sfft_matched_sources = sfft_matched_sources_legacy
                fpath_nosub = fpath

                if os.path.exists(sfft_matched_sources):
                    os.remove(sfft_matched_sources)

                # Compute combined pipeline scale (source-detection cutout size, typically
                # 5*FWHM).  This is passed to subtract() for HOTPANTS kernel sizing.
                # SFFT computes its own kernel half-width from FWHM inside subtract().
                from ..subtraction.run_sex import (
                    clamp_scale_from_config,
                    scale_multiplier_from_config,
                )

                sci_scale = input_yaml.get("scale")
                template_fwhm = template_header.get("FWHM", 3.0)
                scale_mult = scale_multiplier_from_config(input_yaml)
                template_scale = int(
                    clamp_scale_from_config(input_yaml, scale_mult * template_fwhm)
                )
                combined_scale = (
                    max(sci_scale, template_scale)
                    if sci_scale is not None
                    else template_scale
                )
                logging.info(
                    "Subtraction pipeline scale (HOTPANTS): science=%d template=%d -> combined=%d px",
                    sci_scale if sci_scale is not None else -1,
                    template_scale,
                    combined_scale,
                )

                # --- Filter matching sources against defects mask ---
                # Reject sources that fall on diffraction spikes, saturation
                # streaks, satellite trails, or other hardware defects.  These
                # features contaminate the source's PSF stamp with extended flux
                # that is not present in the reference image, causing the source
                # to be non-linear and biasing the SFFT kernel fit.
                #
                # We check a stamp around each source (not just the central pixel)
                # because diffraction spikes are extended features.  The stamp
                # radius is based on the kernel half-width so we reject sources
                # whose kernel stamp would be significantly contaminated.
                if (
                    ConsistentSources
                    and hardware_defects_mask is not None
                    and np.ndim(hardware_defects_mask) == 2
                ):
                    _ts_cfg_def = input_yaml.get("template_subtraction", {}) or {}
                    _defects_stamp_radius = int(
                        _ts_cfg_def.get("sfft_defects_stamp_radius", 0)
                    )
                    # Default: use the kernel half-width (computed above as
                    # _ker_hw in the isolation section, or fall back to 2*FWHM)
                    if _defects_stamp_radius <= 0:
                        try:
                            _kh = int(_ker_hw) if "_ker_hw" in dir() and _ker_hw else 0
                        except Exception as _e:
                            logging.debug(
                                "Could not read kernel half-width for "
                                "defects stamp radius; using 0: %s",
                                _e,
                            )
                            _kh = 0
                        _defects_stamp_radius = max(_kh, int(2 * ImageFWHM))
                    _defects_max_frac = float(
                        _ts_cfg_def.get("sfft_defects_max_frac", 0.15)
                    )
                    _defects_min_keep = int(
                        _ts_cfg_def.get("sfft_min_prior_sources", 10)
                    )

                    _hdm = hardware_defects_mask
                    _ny, _nx = _hdm.shape
                    _r = _defects_stamp_radius
                    # Use integral image (cumulative sum) for O(1) per-source stamp mean
                    # instead of O(stamp_area) per source.  cumsum on a bool
                    # mask already yields int64; casting to float64 first
                    # would allocate a full-image float copy.
                    _integral = np.zeros((_ny + 1, _nx + 1), dtype=np.int64)
                    np.cumsum(np.cumsum(_hdm, axis=0), axis=1, out=_integral[1:, 1:])

                    _kept = []
                    _rejected = []
                    for _sx, _sy in ConsistentSources:
                        _xi = int(round(_sx))
                        _yi = int(round(_sy))
                        _y0 = max(0, _yi - _r)
                        _y1 = min(_ny, _yi + _r + 1)
                        _x0 = max(0, _xi - _r)
                        _x1 = min(_nx, _xi + _r + 1)
                        # Window sum via integral image: S = I[y1,x1] - I[y0,x1] - I[y1,x0] + I[y0,x0]
                        _area = (_y1 - _y0) * (_x1 - _x0)
                        if _area <= 0:
                            _frac = 0.0
                        else:
                            _frac = (
                                float(
                                    _integral[_y1, _x1]
                                    - _integral[_y0, _x1]
                                    - _integral[_y1, _x0]
                                    + _integral[_y0, _x0]
                                )
                                / _area
                            )
                        if _frac > _defects_max_frac:
                            _rejected.append((_sx, _sy, _frac))
                        else:
                            _kept.append([float(_sx), float(_sy)])

                    # Don't reject below the minimum source count
                    if len(_kept) < _defects_min_keep and len(_rejected) > 0:
                        logging.warning(
                            "Defects-mask filtering would leave only %d sources "
                            "(< %d minimum); keeping all %d sources but flagging "
                            "contaminated ones.",
                            len(_kept),
                            _defects_min_keep,
                            len(ConsistentSources),
                        )
                        # Sort rejected by contamination fraction (least contaminated first)
                        _rejected.sort(key=lambda r: r[2])
                        for _sx, _sy, _frac in _rejected:
                            if len(_kept) >= _defects_min_keep:
                                break
                            _kept.append([float(_sx), float(_sy)])
                            logging.info(
                                "Re-added source (%.1f, %.1f) with defect frac "
                                "%.2f to maintain minimum source count.",
                                _sx,
                                _sy,
                                _frac,
                            )

                    if len(_rejected) > 0 and len(_kept) < len(ConsistentSources):
                        logging.info(
                            "Defects-mask filtering: rejected %d/%d matching "
                            "sources on diffraction spikes/streaks/trails "
                            "(stamp_radius=%d px, max_frac=%.2f, kept=%d).",
                            len(ConsistentSources) - len(_kept),
                            len(ConsistentSources),
                            _defects_stamp_radius,
                            _defects_max_frac,
                            len(_kept),
                        )
                        for _sx, _sy, _frac in _rejected:
                            logging.debug(
                                "  Rejected source (%.1f, %.1f): defect fraction "
                                "%.2f in %dpx stamp.",
                                _sx,
                                _sy,
                                _frac,
                                _defects_stamp_radius,
                            )
                        ConsistentSources = _kept
                        # Update MatchingSources for consistency without
                        # discarding provenance/diagnostic columns.
                        MatchingSources = _filter_sources_to_positions(
                            MatchingSources, ConsistentSources
                        )

                # --- Bright star proximity check ---
                # Reject matching sources that are too close to very bright
                # stars, even if those stars are not formally saturated.  Bright
                # stars produce diffraction spikes and PSF wings that contaminate
                # nearby sources, making them non-linear between science and
                # reference images.  This is especially important for telescopes
                # with strong diffraction spike patterns (e.g., GROND).
                if ConsistentSources and image is not None:
                    _ts_cfg_bs = input_yaml.get("template_subtraction", {}) or {}
                    _bs_enabled = _ts_cfg_bs.get("sfft_bright_star_reject", True)
                    if _bs_enabled:
                        _bs_n_sigma = float(
                            _ts_cfg_bs.get("sfft_bright_star_n_sigma", 50.0)
                        )
                        _bs_radius_fwhm = float(
                            _ts_cfg_bs.get("sfft_bright_star_radius_fwhm", 5.0)
                        )
                        _bs_min_keep = int(_ts_cfg_bs.get("sfft_min_prior_sources", 10))
                        _img_arr = np.asarray(image, dtype=float)
                        _finite = np.isfinite(_img_arr)
                        if np.any(_finite):
                            _bkg_med = float(np.nanmedian(_img_arr[_finite]))
                            _bkg_std = float(np.nanstd(_img_arr[_finite]))
                            _bright_thresh = _bkg_med + _bs_n_sigma * _bkg_std
                            _bright_mask = (_img_arr >= _bright_thresh) & _finite
                            if np.any(_bright_mask):
                                from scipy.ndimage import label as _ndi_label

                                _struct = np.ones((3, 3), dtype=int)
                                _labels_bs, _n_bright = _ndi_label(
                                    _bright_mask, structure=_struct
                                )
                                from scipy.ndimage import center_of_mass as _com

                                # Zero out NaN/inf pixels so center_of_mass
                                # produces finite coordinates.  NaN pixels in
                                # the mask region would otherwise propagate
                                # into the centroid, causing cKDTree to raise
                                # "data must be finite".
                                _img_arr_finite = np.where(_finite, _img_arr, 0.0)
                                # One-pass labeled stats: bincount for sizes,
                                # center_of_mass/maximum with index= for the
                                # rest.  Labeled pixels came from _bright_mask,
                                # which excludes non-finite values, so the
                                # labeled maximum sees no NaNs.
                                from scipy.ndimage import maximum as _ndi_max

                                _lbl_counts = np.bincount(_labels_bs.ravel())
                                _idx_bs = np.flatnonzero(_lbl_counts[1:] >= 2) + 1
                                _bright_centers = []
                                if _idx_bs.size:
                                    _coms = _com(
                                        _img_arr_finite, _labels_bs, index=_idx_bs
                                    )
                                    _peaks = _ndi_max(
                                        _img_arr, _labels_bs, index=_idx_bs
                                    )
                                    for (_cy_bs, _cx_bs), _peak_bs in zip(
                                        _coms, _peaks
                                    ):
                                        _bright_centers.append(
                                            (_cx_bs, _cy_bs, float(_peak_bs))
                                        )

                                if _bright_centers:
                                    _bs_radius = _bs_radius_fwhm * ImageFWHM
                                    # Use cKDTree for O(n log m) nearest-bright-star search
                                    # instead of O(n*m) nested loop
                                    _bs_xy = np.array(
                                        [
                                            [_bx, _by]
                                            for _bx, _by, _bp in _bright_centers
                                        ]
                                    )
                                    _bs_peaks = np.array(
                                        [_bp for _bx, _by, _bp in _bright_centers]
                                    )
                                    # Guard against non-finite coordinates
                                    # (can happen if center_of_mass hits
                                    # edge cases despite NaN zeroing).
                                    _bs_finite_mask = np.all(
                                        np.isfinite(_bs_xy), axis=1
                                    )
                                    if not np.all(_bs_finite_mask):
                                        _bs_xy = _bs_xy[_bs_finite_mask]
                                        _bs_peaks = _bs_peaks[_bs_finite_mask]
                                    if len(_bs_xy) == 0:
                                        logging.debug(
                                            "Bright-star filter: no finite "
                                            "centroids; skipping."
                                        )
                                    else:
                                        from scipy.spatial import cKDTree as _bs_cKDTree

                                        _bs_tree = _bs_cKDTree(_bs_xy)
                                        _src_arr = np.asarray(
                                            ConsistentSources, dtype=float
                                        )  # shape (n, 2)
                                        # Guard query points too
                                        _src_finite = np.all(
                                            np.isfinite(_src_arr), axis=1
                                        )
                                        if not np.all(_src_finite):
                                            _src_arr = _src_arr[_src_finite]
                                        _nn_dist, _nn_idx = _bs_tree.query(
                                            _src_arr,
                                            k=1,
                                            distance_upper_bound=_bs_radius,
                                        )
                                        # cKDTree returns inf for no neighbor within radius
                                        _too_close_mask = np.isfinite(_nn_dist)
                                        _kept_bs = []
                                        _rejected_bs = []
                                        for _si in range(len(_src_arr)):
                                            if _too_close_mask[_si]:
                                                _bi = _nn_idx[_si]
                                                _rejected_bs.append(
                                                    (
                                                        _src_arr[_si, 0],
                                                        _src_arr[_si, 1],
                                                        float(_nn_dist[_si]),
                                                        float(_bs_peaks[_bi]),
                                                    )
                                                )
                                            else:
                                                _kept_bs.append(
                                                    [
                                                        float(_src_arr[_si, 0]),
                                                        float(_src_arr[_si, 1]),
                                                    ]
                                                )

                                        # Don't reject below minimum
                                        if (
                                            len(_kept_bs) < _bs_min_keep
                                            and len(_rejected_bs) > 0
                                        ):
                                            logging.warning(
                                                "Bright-star filtering would leave "
                                                "only %d sources (< %d minimum); "
                                                "keeping all %d sources.",
                                                len(_kept_bs),
                                                _bs_min_keep,
                                                len(ConsistentSources),
                                            )
                                            _kept_bs = [
                                                [float(s[0]), float(s[1])]
                                                for s in ConsistentSources
                                            ]

                                        if len(_rejected_bs) > 0 and len(
                                            _kept_bs
                                        ) < len(ConsistentSources):
                                            logging.info(
                                                "Bright-star filtering: rejected "
                                                "%d/%d matching sources near bright "
                                                "stars (radius=%.0f px = %.1f*FWHM, "
                                                "threshold=%.0f sigma, n_bright=%d, "
                                                "kept=%d).",
                                                len(ConsistentSources) - len(_kept_bs),
                                                len(ConsistentSources),
                                                _bs_radius,
                                                _bs_radius_fwhm,
                                                _bs_n_sigma,
                                                len(_bright_centers),
                                                len(_kept_bs),
                                            )
                                            for _sx, _sy, _dist, _bp in _rejected_bs:
                                                logging.debug(
                                                    "  Rejected source (%.1f, %.1f): "
                                                    "%.1f px from bright star "
                                                    "(peak=%.0f).",
                                                    _sx,
                                                    _sy,
                                                    _dist,
                                                    _bp,
                                                )
                                            ConsistentSources = _kept_bs
                                            MatchingSources = _filter_sources_to_positions(
                                                MatchingSources,
                                                ConsistentSources,
                                            )

                # Persist the pipeline-selected priors with provenance.  The
                # SFFT_Matching_Sources CSV records what SFFT ultimately used;
                # this file records which stage admitted each supplied prior.
                _prior_provenance = (
                    MatchingSources.copy()
                    if MatchingSources is not None and not MatchingSources.empty
                    else None
                )
                try:
                    if MatchingSources is not None and not MatchingSources.empty:
                        _prior_csv = os.path.join(
                            write_dir,
                            f"Pipeline_Matching_Sources_{input_yaml['base']}.csv",
                        )
                        MatchingSources.to_csv(_prior_csv, index=False)
                        _origin_counts = (
                            MatchingSources["prior_origin"]
                            .value_counts()
                            .to_dict()
                            if "prior_origin" in MatchingSources.columns
                            else {}
                        )
                        logging.info(
                            "Pipeline matching priors by origin: %s",
                            _origin_counts,
                        )
                except Exception:
                    logging.debug(
                        "Failed to write pipeline matching-source provenance CSV.",
                        exc_info=True,
                    )

                # Self-subtraction guard: subtracting an image from itself (or
                # an identical duplicate) yields a null difference that would
                # otherwise be read as a valid non-detection with zero signal.
                _self_sub = False
                try:
                    if os.path.abspath(templateFpath) == os.path.abspath(fpath):
                        _self_sub = True
                    elif os.path.exists(templateFpath) and os.path.exists(fpath):
                        try:
                            if os.stat(templateFpath).st_ino == os.stat(fpath).st_ino:
                                _self_sub = True
                        except (OSError, AttributeError):
                            pass
                except Exception as _e:
                    logging.debug(
                        "Self-subtraction guard check failed; proceeding "
                        "without it: %s",
                        _e,
                    )
                    _self_sub = False
                if _self_sub:
                    logging.warning(
                        "Science and template resolve to the same image; "
                        "skipping subtraction to avoid a null difference."
                    )
                    fpath = science_path_original
                    PreformSubtraction = False
                else:
                    _subtractor = Templates(input_yaml=input_yaml)
                    fpath, subtraction_mask, masked_centers, kernel_half_width = (
                        _subtractor.subtract(
                            scienceFpath=fpath,
                            templateFpath=templateFpath,
                            method=input_yaml["template_subtraction"]["method"],
                            matching_sources=ConsistentSources,
                            # Position-matched detection pairs are valid kernel
                            # stamps even when not flux-consistent: sparse fields
                            # otherwise starve the ZOGY LSQ solve.
                            lsq_stamp_sources=(
                                image_sources[["x_pix", "y_pix"]].values.tolist()
                                if image_sources is not None
                                and len(image_sources) > len(ConsistentSources)
                                and {"x_pix", "y_pix"} <= set(image_sources.columns)
                                else None
                            ),
                            masked_sources=masked_sources,
                            stamp_loc=stamp_loc,
                            scienceNoise=weight_fpath,
                            templateNoise=template_weight_path,
                            background_defects_mask=hardware_defects_mask,
                            scale=combined_scale,
                            science_psf=_zogy_sci_psf,
                            template_psf=_zogy_tpl_psf,
                        )
                    )
                    # The matched reference rides out on the engine - keep
                    # the array, drop the subtractor.
                    _matched_reference = getattr(
                        _subtractor, "matched_reference", None
                    )
                    _diff_variance = getattr(
                        _subtractor, "diff_variance", None
                    )
                    _subtractor = None
                if fpath is None:
                    logging.warning(
                        "Template subtraction failed or produced invalid difference image; "
                        "using original science image for photometry."
                    )
                    fpath = science_path_original
                    PreformSubtraction = False
                else:
                    PreformSubtraction = True

                    # Stage-closing summary: method, matched priors, and
                    # global difference statistics.
                    try:
                        _diff_arr = get_image(fpath)
                        _dmed = float(np.nanmedian(_diff_arr))
                        _dstd = float(np.nanstd(_diff_arr))
                        _dnan = float(np.mean(~np.isfinite(_diff_arr))) * 100.0
                        _ts_cfg = input_yaml.get("template_subtraction", {}) or {}
                        _n_match = (
                            len(ConsistentSources)
                            if ConsistentSources is not None
                            else 0
                        )
                        try:
                            _actual_backend = (
                                str(get_header(fpath).get("SUBALGO", ""))
                                .strip()
                                .lower()
                            )
                            if _actual_backend == "sfft" and os.path.isfile(
                                sfft_matched_sources
                            ):
                                _sfft_used = pd.read_csv(sfft_matched_sources)
                                _n_match = int(len(_sfft_used.dropna(how="all")))
                        except Exception as _e:
                            logging.debug(
                                "Could not read SFFT matched-sources file %s "
                                "for stage summary: %s",
                                sfft_matched_sources,
                                _e,
                            )
                        # Report the direction actually applied: the ZOGY
                        # branch can override the configured forceconv when
                        # it would require a deconvolving kernel.
                        _convd_rep = _ts_cfg.get("forceconv", "?")
                        try:
                            _convd_hdr = str(get_header(fpath).get("CONVD", "")).strip()
                            if _convd_hdr:
                                _convd_rep = _convd_hdr
                        except Exception as _e:
                            logging.debug(
                                "Could not read CONVD header for stage "
                                "summary: %s",
                                _e,
                            )
                        end_stage(
                            "%s subtraction (forceconv=%s, kernel=%s); "
                            "matched %d sources; diff med %.2f, std %.2f ADU; "
                            "%.1f%% masked",
                            _ts_cfg.get("method", "?"),
                            _convd_rep,
                            _ts_cfg.get("kernel_order", "?"),
                            _n_match,
                            _dmed,
                            _dstd,
                            _dnan,
                        )
                        del _diff_arr
                    except Exception as _se:
                        logging.debug("Subtraction summary failed: %s", _se)

                if os.path.exists(sfft_matched_sources):
                    MatchingSources = pd.read_csv(sfft_matched_sources)
                    if {
                        "X_IMAGE_REF_SCI_MEAN",
                        "Y_IMAGE_REF_SCI_MEAN",
                    }.issubset(MatchingSources.columns):
                        # X/Y_IMAGE_REF_SCI_MEAN come from SExtractor (1-based);
                        # convert to 0-based to match the pipeline convention.
                        MatchingSources["x_pix"] = (
                            MatchingSources["X_IMAGE_REF_SCI_MEAN"] - 1
                        )
                        MatchingSources["y_pix"] = (
                            MatchingSources["Y_IMAGE_REF_SCI_MEAN"] - 1
                        )
                    elif {"x_center", "y_center"}.issubset(MatchingSources.columns):
                        MatchingSources["x_pix"] = MatchingSources["x_center"]
                        MatchingSources["y_pix"] = MatchingSources["y_center"]
                    elif {"x_pix", "y_pix"}.issubset(MatchingSources.columns):
                        pass
                    elif {
                        "X_IMAGE_REF",
                        "Y_IMAGE_REF",
                        "X_IMAGE_SCI",
                        "Y_IMAGE_SCI",
                    }.issubset(MatchingSources.columns):
                        # SFFT wrote the full native catalog (no MEAN column).
                        # SExtractor coords are 1-based; the mean of the ref/sci
                        # positions reproduces the REF_SCI_MEAN convention.
                        # Convert to 0-based to match the pipeline convention.
                        _xr = pd.to_numeric(
                            MatchingSources["X_IMAGE_REF"], errors="coerce"
                        )
                        _yr = pd.to_numeric(
                            MatchingSources["Y_IMAGE_REF"], errors="coerce"
                        )
                        _xs = pd.to_numeric(
                            MatchingSources["X_IMAGE_SCI"], errors="coerce"
                        )
                        _ys = pd.to_numeric(
                            MatchingSources["Y_IMAGE_SCI"], errors="coerce"
                        )
                        MatchingSources["x_pix"] = (_xr + _xs) / 2.0 - 1.0
                        MatchingSources["y_pix"] = (_yr + _ys) / 2.0 - 1.0
                        logging.info(
                            "SFFT matched-sources: derived x_pix/y_pix from "
                            "X_IMAGE_REF/SCI mean (%d sources).",
                            len(MatchingSources),
                        )
                    elif {"X_IMAGE_SCI", "Y_IMAGE_SCI"}.issubset(
                        MatchingSources.columns
                    ):
                        # Only science-frame coords available (diff image is in
                        # the science frame). SExtractor 1-based -> 0-based.
                        MatchingSources["x_pix"] = (
                            pd.to_numeric(
                                MatchingSources["X_IMAGE_SCI"], errors="coerce"
                            )
                            - 1
                        )
                        MatchingSources["y_pix"] = (
                            pd.to_numeric(
                                MatchingSources["Y_IMAGE_SCI"], errors="coerce"
                            )
                            - 1
                        )
                        logging.info(
                            "SFFT matched-sources: derived x_pix/y_pix from "
                            "X_IMAGE_SCI (%d sources).",
                            len(MatchingSources),
                        )
                    elif {"X_IMAGE_REF", "Y_IMAGE_REF"}.issubset(
                        MatchingSources.columns
                    ):
                        MatchingSources["x_pix"] = (
                            pd.to_numeric(
                                MatchingSources["X_IMAGE_REF"], errors="coerce"
                            )
                            - 1
                        )
                        MatchingSources["y_pix"] = (
                            pd.to_numeric(
                                MatchingSources["Y_IMAGE_REF"], errors="coerce"
                            )
                            - 1
                        )
                        logging.info(
                            "SFFT matched-sources: derived x_pix/y_pix from "
                            "X_IMAGE_REF (%d sources).",
                            len(MatchingSources),
                        )
                    else:
                        logging.warning(
                            "SFFT matched-sources file missing expected coordinate columns; available=%s",
                            list(MatchingSources.columns),
                        )

                    MatchingSources["prior_origin"] = "sfft_unknown"
                    MatchingSources["prior_flux_vetted"] = False
                    MatchingSources["prior_stamp_vetted"] = False
                    _sfft_origin = (
                        MatchingSources["PRIOR_ORIGIN"].astype(str).str.lower()
                        if "PRIOR_ORIGIN" in MatchingSources.columns
                        else pd.Series("", index=MatchingSources.index)
                    )
                    if (_sfft_origin == "sfft_self_match").any():
                        MatchingSources.loc[
                            _sfft_origin == "sfft_self_match", "prior_origin"
                        ] = "sfft_self_match"
                    elif (_sfft_origin == "ecp_matched").any():
                        MatchingSources.loc[
                            _sfft_origin == "ecp_matched", "prior_origin"
                        ] = "ecp_matched"
                    elif (
                        _prior_provenance is not None
                        and (
                            (_sfft_origin == "pipeline_priors").any()
                            or not (_sfft_origin.str.len() > 0).any()
                        )
                        and {"x_pix", "y_pix"}.issubset(MatchingSources.columns)
                        and {"x_pix", "y_pix"}.issubset(_prior_provenance.columns)
                    ):
                        try:
                            _prov = _prior_provenance.copy()
                            _prov_xy = _prov[["x_pix", "y_pix"]].to_numpy(float)
                            _used_xy = MatchingSources[["x_pix", "y_pix"]].to_numpy(float)
                            _valid = np.isfinite(_prov_xy).all(axis=1)
                            _used_valid = np.isfinite(_used_xy).all(axis=1)
                            if _valid.any() and _used_valid.any():
                                _dist, _idx = cKDTree(_prov_xy[_valid]).query(
                                    _used_xy[_used_valid], k=1
                                )
                                _prov_valid = _prov[_valid].reset_index(drop=True)
                                _used_rows = np.flatnonzero(_used_valid)
                                _match_rows = _used_rows[_dist <= 2.0]
                                _prov_rows = _idx[_dist <= 2.0]
                                for _col in (
                                    "prior_origin",
                                    "prior_flux_vetted",
                                    "prior_stamp_vetted",
                                ):
                                    if _col in _prov_valid.columns:
                                        MatchingSources.loc[
                                            MatchingSources.index[_match_rows], _col
                                        ] = _prov_valid.iloc[_prov_rows][
                                            _col
                                        ].to_numpy()
                        except Exception:
                            logging.debug(
                                "Could not attach pipeline prior provenance to "
                                "SFFT matched sources.",
                                exc_info=True,
                            )
                    os.remove(sfft_matched_sources)

            except Exception as e:
                log_exception(e)
                PreformSubtraction = False

            # fpath now refers to the difference image written by subtract().
            image = get_image(fpath)
            # "No usable signal" = every pixel zero or non-finite.  np.sum
            # would return NaN whenever the diff image has masked pixels,
            # so the zero-image fallback could never fire.  This fires for
            # any all-zero/all-NaN product - including a null difference
            # from self-subtraction (science == template) - regardless of
            # whether subtraction was supposed to run: an empty diff is not
            # a valid non-detection.
            if not np.any(image) or not np.any(np.isfinite(image)):
                logging.info(
                    "TEMPLATE SUBTRACTION RETURNED ZERO IMAGE - Attempting on original image"
                )
                fpath = science_path_original
                PreformSubtraction = False
                image = get_image(fpath)

            # Difference image is written by subtract() with NaN masking only
            # (no background zeroing).  Do not re-subtract here.

        header = get_header(fpath)

        # -----------------------------------------------------------------------
        # VSCALE error propagation (DMTN-021-style variance rescaling)
        #
        # run_sfft.py measures the difference-image noise (IQR sigma) and
        # writes VSCALE = sigma_diff / sigma_sci to the header.  The
        # background_rms array was computed from the science image, so it
        # reflects the pre-subtraction noise level; the difference image is
        # noisier (reference noise + kernel L2 amplification + any unmodeled
        # covariance).
        #
        # Multiplying background_rms by VSCALE ensures that all downstream
        # error models (aperture, PSF, limiting magnitude injection) see a
        # noise floor consistent with the measured difference-image noise.
        # The difference-image PIXELS are not rescaled: their flux scale is
        # set by SFFT's kernel integral, and rescaling would bias photometry.
        #
        # Note: if remove_local_surface runs below, it recomputes background_rms
        # from the diff image directly, which is already consistent with the
        # measured noise - so the correction below is safe in both cases (it is
        # overwritten by the recomputed value when remove_local_surface is active).
        # -----------------------------------------------------------------------
        if PreformSubtraction:
            _vscale_header = float(header.get("VSCALE", 1.0))
            if (
                _vscale_header != 1.0
                and np.isfinite(_vscale_header)
                and _vscale_header > 0
            ):
                if background_rms is not None:
                    background_rms = background_rms * _vscale_header
                if abs(_vscale_header - 1.0) > 0.1:
                    logging.warning(
                        "VSCALE=%.4f in difference image header:\n"
                        "    background_rms rescaled by the same factor to\n"
                        "    keep error model consistent with image pixels.\n"
                        "    A VSCALE far from 1.0 may indicate noise model\n"
                        "    assumptions need review.",
                        _vscale_header,
                    )
                else:
                    logging.info(
                        "VSCALE=%.4f applied to background_rms for consistent error model on difference image.",
                        _vscale_header,
                    )

        # -----------------------------------------------------------------------
        # Per-pixel variance correction for SFFT difference images.
        #
        # SFFT convolves one image with a matching kernel before subtraction.
        # The convolution amplifies noise by the kernel's L2 norm
        # (sum(kernel^2)), which varies spatially for kernel_order > 0.
        # VSCALE handles the global rescaling, but the spatially-varying
        # component is not captured.  For a constant kernel (order 0), the
        # noise amplification is uniform and already absorbed by VSCALE.
        # For spatially-varying kernels (order > 0), we compute a per-pixel
        # correction map from the SFFT solution and apply it to background_rms.
        #
        # The noise variance of the convolved image is:
        #   Var(conv) = sigma^2 * sum(kernel^2)
        # The difference image variance is:
        #   Var(diff) = sigma_conv^2 + sigma_ref^2
        #             = sigma_sci^2 * sum(K^2) + sigma_ref^2
        # The correction factor relative to the un-convolved noise is:
        #   correction(x,y) = sqrt(1 + sigma_sci^2 * (sum(K(x,y)^2) - 1) / (sigma_sci^2 + sigma_ref^2))
        # sigma_sci and sigma_ref are not known separately at the target
        # position, so we use the kernel L2 norm directly as a multiplicative
        # correction on the convolved side.
        # -----------------------------------------------------------------------
        _kernel_noise_factor = None  # scalar or 2D, multiplicative on RMS
        if PreformSubtraction and background_rms is not None:
            _solpath = str(header.get("SOLPATH", "")).strip()
            _kerhw = int(header.get("KERHW", 0))
            _kerorder = int(header.get("KERORDER", header.get("KERPOLY", 0)))
            if _solpath and os.path.isfile(_solpath) and _kerhw > 0 and _kerorder > 0:
                try:
                    from sfft.utils.SFFTSolutionReader import Realize_MatchingKernel

                    _ny_img, _nx_img = image.shape
                    _L = 2 * _kerhw + 1
                    _Fpq_raw = int(header.get("BGORDER", header.get("BGPOLY", 0)))
                    _Fpq = int((_Fpq_raw + 1) * (_Fpq_raw + 2) // 2)

                    # Sample the kernel at a 4x4 grid across the image to
                    # estimate the spatial variation of the noise amplification.
                    _grid_n = 4
                    _xs = np.linspace(1, _nx_img, _grid_n)
                    _ys = np.linspace(1, _ny_img, _grid_n)
                    _XY_q = np.array([[x, y] for y in _ys for x in _xs])
                    _ker_stack = Realize_MatchingKernel(_XY_q).FromFITS(_solpath)
                    _l2_norms = []
                    for _k in _ker_stack:
                        _ker_2d = np.asarray(_k).squeeze().T
                        if _ker_2d.ndim == 2 and _ker_2d.shape[0] == _L:
                            _l2_norms.append(float(np.sqrt(np.nansum(_ker_2d**2))))
                    if _l2_norms:
                        _l2_arr = np.array(_l2_norms)
                        _l2_med = float(np.median(_l2_arr))
                        _l2_spread = float(np.std(_l2_arr))
                        # Only apply spatial correction if the kernel L2 norm
                        # varies significantly across the image (> 5% spread).
                        if _l2_med > 0 and _l2_spread / _l2_med > 0.05:
                            _l2_grid = _l2_arr.reshape(_grid_n, _grid_n)
                            from scipy.ndimage import zoom

                            _corr_map = zoom(
                                _l2_grid,
                                (_ny_img / _grid_n, _nx_img / _grid_n),
                                order=1,
                                mode="nearest",
                            )
                            _corr_map = _corr_map[:_ny_img, :_nx_img]
                            # The correction is relative to the median L2 norm
                            # (which VSCALE already absorbs).  We apply only
                            # the *excess* variation to avoid double-counting
                            # the global rescaling.
                            _kernel_noise_factor = np.where(
                                _l2_med > 0,
                                _corr_map / _l2_med,
                                1.0,
                            )
                            # Clamp: factors outside [0.5, 2.0] would indicate a
                            # bad kernel solution rather than real noise structure.
                            _kernel_noise_factor = np.clip(
                                _kernel_noise_factor, 0.5, 2.0
                            ).astype(np.float32)
                            logging.info(
                                "SFFT kernel noise amplification: median L2=%.4f, "
                                "spread=%.4f (%.1f%%). Applying per-pixel variance "
                                "correction to background_rms.",
                                _l2_med,
                                _l2_spread,
                                100 * _l2_spread / _l2_med if _l2_med > 0 else 0,
                            )
                            background_rms = background_rms * _kernel_noise_factor
                        else:
                            logging.debug(
                                "SFFT kernel L2 norm uniform (median=%.4f, spread=%.4f); "
                                "no per-pixel variance correction needed.",
                                _l2_med,
                                _l2_spread,
                            )
                except Exception as _ker_var_e:
                    logging.debug(
                        "Per-pixel kernel variance correction skipped: %s",
                        _ker_var_e,
                    )

        # -----------------------------------------------------------------------
        # Post-SFFT flux scaling correction
        #
        # SFFT applies a convolution-based flux scaling (FSCAL_CONV) to the
        # convolved image before subtraction.  When the kernel is under-constrained
        # (few sources, constant kernel), this scaling can disagree with the
        # true photometric flux ratio (FSCAL_PHOT) by several percent.  The
        # residual flux error creates dipoles at source positions.
        #
        # For CONVD=SCI (diff = Conv(SCI) - REF), the transient and source
        # residuals share FSCAL_CONV, so a multiplicative correction by
        # FSCAL_PHOT / FSCAL_CONV brings the pixels to the photometric ratio.
        # For CONVD=REF the target remains in native science units even when
        # the convolved reference scale is wrong, so the same multiplication
        # would bias the measured transient amplitude.
        # -----------------------------------------------------------------------
        _sfft_flux_correction_applied = False
        _sfft_flux_correction = None
        if PreformSubtraction:
            # ZOGY writes FSCAL_* cards with template->science semantics for
            # provenance, but its convolution kernel is always normalized to
            # unit sum: a ZOGY transient is already in science units on the
            # difference image.  Applying the SFFT-style scale inversion
            # would double-correct it, so the whole flux-scale machinery is
            # bypassed for ZOGY products.
            _sub_is_zogy = (
                str(header.get("FORCECON", "") or "").strip().upper() == "ZOGY"
                or str(header.get("SUBALGO", "") or "").strip().lower() == "zogy"
            )
            # Estimator/provenance propagation: the subtraction backend, its
            # quality class and the flux-scale estimator identity must ride
            # with the photometry so a light curve mixing ZOGY/SFFT/HOTPANTS
            # epochs (or uncalibrated-scale epochs) is visible downstream
            # rather than silently homogenised.
            input_yaml["_sub_backend"] = str(header.get("SUBALGO", "") or "")
            input_yaml["_sub_diffqual"] = str(header.get("DIFFQUAL", "") or "")
            input_yaml["_sub_fscalsrc"] = str(header.get("FSCALSRC", "") or "")
            input_yaml["_sub_aligvsrc"] = str(
                header.get("ALIGVSRC", "") or ""
            )
            # Noise-correlation correction: resampling/convolution correlate
            # pixels, so white-noise aperture errors are optimistic by the
            # empirically measured inflation factor.  Warn loudly and stash
            # the factor for the photometric error budget.
            try:
                _noise_infl = float(header.get("DIFFAINF", 0.0) or 0.0)
            except (TypeError, ValueError):
                _noise_infl = 0.0
            if np.isfinite(_noise_infl) and _noise_infl > 1.2:
                input_yaml["aperture_noise_inflation"] = _noise_infl
                # The caveat itself was WARNed during diff-quality
                # assessment (difference_quality.py); this line only
                # records that the factor was wired into the error budget.
                logging.info(
                    "Aperture noise inflation factor %.2fx (r=%.1f px) "
                    "applied to photometric errors.",
                    _noise_infl,
                    float(header.get("DIFFAIR", 0.0) or 0.0),
                )
            _fscal_conv = float(header.get("FSCAL_CONV", header.get("FSCAL", 0.0)))
            _fscal_phot = float(header.get("FSCAL_PHOT", 0.0))
            _fscal_disc = float(header.get("FSCAL_DISC", np.nan))
            if not (np.isfinite(_fscal_disc) and _fscal_disc > 0):
                _fscal_disc = (
                    abs(_fscal_conv - _fscal_phot)
                    / max(abs(_fscal_conv), abs(_fscal_phot), 1e-10)
                    * 100.0
                    if _fscal_conv > 0 and _fscal_phot > 0
                    else np.nan
                )
            _sfft_convd = _sfft_actual_convd(header)
            _sfft_flux_correction = (
                None
                if _sub_is_zogy
                else _sfft_photometric_flux_correction(
                    header,
                    convd=_sfft_convd,
                )
            )
            if _sfft_flux_correction is not None:
                logging.info(
                    "Applying post-SFFT flux scaling correction: FSCAL_CONV=%.4f "
                    "FSCAL_PHOT=%.4f (%.1f%% mismatch) -> diff image scaled by %.4f",
                    _fscal_conv,
                    _fscal_phot,
                    _fscal_disc,
                    _sfft_flux_correction,
                )
                image = image * _sfft_flux_correction
                _sfft_flux_correction_applied = True
                if background_rms is not None:
                    background_rms = background_rms * abs(_sfft_flux_correction)
            elif np.isfinite(_fscal_disc) and _fscal_disc > 3.0 and not _sub_is_zogy:
                # REF leaves the transient in native science units, and an SCI
                # correction outside the guarded range is deliberately not
                # applied.  In either case the residual scale uncertainty
                # belongs in the photometric error budget.  (For ZOGY the
                # discrepancy describes the template scale, not the transient.)
                input_yaml["flux_scale_discrep_frac"] = _fscal_disc / 100.0
                logging.warning(
                    "SFFT flux scaling discrepancy %.1f%% (CONVD=%s, "
                    "uncorrected) - folding into photometry error budget.",
                    _fscal_disc,
                    _sfft_convd or "unknown",
                )

        # -----------------------------------------------------------------------
        # ForceConv PSF consistency check
        #
        # When SFFT uses ForceConv=SCI, the difference image has the REFERENCE
        # PSF (broader), not the science PSF. The PSF model (epsf_model) was
        # built from the science image. For target photometry on the difference
        # image, the PSF model should match the difference image's PSF.
        #
        # We retrieve the SFFT kernel from the solution FITS file, realize it at
        # the target position, and convolve the science ePSF with this kernel to
        # produce a diff-image-matched PSF model. We also adjust the FWHM in
        # input_yaml so the PSF fitting bound and target FWHM reporting use the
        # correct (reference) FWHM.
        # -----------------------------------------------------------------------
        _forceconv_diff = None
        _epsf_original = None
        _is_sfft_diff = False
        _epsf_from_diffpsf = False
        _sfft_science_gain = np.nan
        # The model that matches the SCIENCE image.  The subtraction block
        # below may convolve epsf_model with the SFFT kernel (ForceConv=SCI)
        # or replace it entirely (ZOGY diff PSF); any later refit on the
        # science image (e.g. redo_sources) must use this snapshot instead.
        _epsf_science = epsf_model
        if PreformSubtraction:
            _forceconv_hdr = str(header.get("FORCECON", "")).strip().upper()
            # CONVD records what was actually convolved.  FORCECON can remain a
            # requested mode (AUTO) or be stale after a direction veto, so it
            # cannot override the measured direction used for photometry.
            _convd = str(header.get("CONVD", "")).strip().upper()
            if _convd in ("SCI", "REF", "ZOGY"):
                _forceconv_diff = _convd
                if _forceconv_hdr and _forceconv_hdr != _convd:
                    logging.info(
                        "Using actual CONVD=%s (FORCECON=%s): difference image "
                        "has %s PSF.",
                        _convd,
                        _forceconv_hdr,
                        (
                            "reference"
                            if _convd == "SCI"
                            else "science"
                            if _convd == "REF"
                            else "geometric-mean"
                        ),
                    )
            elif _forceconv_hdr == "AUTO":
                # Old SFFT products may lack CONVD.  SFFT AUTO convolves the
                # sharper image to match the broader one.
                _auto_sci_fwhm = float(header.get("FWHM_SCI", 0))
                _auto_ref_fwhm = float(header.get("FWHM_REF", 0))
                if _auto_sci_fwhm > 0 and _auto_ref_fwhm > 0:
                    if _auto_sci_fwhm <= _auto_ref_fwhm:
                        _forceconv_diff = "SCI"
                        logging.info(
                            "SFFT ForceConv=AUTO resolved to SCI "
                            "(science FWHM=%.2f <= ref FWHM=%.2f): "
                            "difference image has reference PSF.",
                            _auto_sci_fwhm,
                            _auto_ref_fwhm,
                        )
                    else:
                        _forceconv_diff = "REF"
                        logging.info(
                            "SFFT ForceConv=AUTO resolved to REF "
                            "(science FWHM=%.2f > ref FWHM=%.2f): "
                            "difference image has science PSF.",
                            _auto_sci_fwhm,
                            _auto_ref_fwhm,
                        )
                else:
                    _forceconv_diff = ""
            else:
                _forceconv_diff = _forceconv_hdr
            if _forceconv_diff == "ZOGY":
                # ZOGY with no pre-convolution: geometric mean PSF.
                # The science ePSF does NOT match the diff PSF.
                # Use the exact ZOGY difference PSF (P_D) written by
                # _subtract_zogy as the PSF model for photometry.
                _zogy_fwhm = float(header.get("DIFFFWHM", 0))
                _zogy_sci_fwhm = float(header.get("FWHM_SCI", 0))
                if _zogy_fwhm > 0:
                    input_yaml["fwhm"] = _zogy_fwhm
                    input_yaml["science_fwhm"] = _zogy_fwhm
                    # Update aperture radius to match the geometric-mean PSF.
                    _zogy_aperture = float(
                        (input_yaml.get("photometry") or {}).get(
                            "aperture_radius", _zogy_sci_fwhm
                        )
                    )
                    if _zogy_sci_fwhm > 0 and _zogy_aperture > 0:
                        _zogy_new_aperture = odd(
                            int(np.ceil(_zogy_aperture * (_zogy_fwhm / _zogy_sci_fwhm)))
                        )
                        input_yaml["photometry"]["aperture_radius"] = _zogy_new_aperture
                        logging.info(
                            "Aperture radius updated for ZOGY geometric-mean PSF: "
                            "%.2f -> %.2f px (science FWHM=%.2f -> diff FWHM=%.2f).",
                            _zogy_aperture,
                            float(_zogy_new_aperture),
                            _zogy_sci_fwhm,
                            _zogy_fwhm,
                        )

                _diffpsf_path = str(header.get("DIFFPSF", "")).strip()
                if _diffpsf_path and os.path.isfile(_diffpsf_path):
                    try:
                        from photutils.psf import ImagePSF

                        _psf_stamp = np.asarray(
                            fits.getdata(_diffpsf_path), dtype=float
                        )
                        _psf_h, _psf_w = _psf_stamp.shape
                        _psf_model_zogy = ImagePSF(
                            data=_psf_stamp,
                            flux=1.0,
                            x_0=float(_psf_w // 2),
                            y_0=float(_psf_h // 2),
                            oversampling=1,
                        )
                        epsf_model = _psf_model_zogy
                        do_aperture_ONLY = False
                        logging.info(
                            "ZOGY: using exact difference PSF (P_D) from %s "
                            "for photometry (%dx%d px, FWHM=%.2f). "
                            "ePSF replaced with ZOGY diff PSF model.",
                            _diffpsf_path,
                            _psf_h,
                            _psf_w,
                            _zogy_fwhm,
                        )
                    except Exception as _zpsf_e:
                        logging.warning(
                            "ZOGY: failed to load diff PSF stamp (%s); "
                            "using science ePSF with geometric-mean FWHM. "
                            "Photometry may have PSF mismatch.",
                            _zpsf_e,
                        )
                else:
                    logging.warning(
                        "ZOGY difference image has geometric-mean PSF "
                        "(FWHM=%.2f px) but no DIFFPSF file found. "
                        "Using science ePSF - photometry may have PSF mismatch.",
                        _zogy_fwhm,
                    )
            elif (
                _forceconv_diff == "REF"
                and str(header.get("FORCECON", "")).strip().upper() == "ZOGY"
            ):
                # ZOGY with reference pre-convolved to science PSF.
                # The difference image has the science PSF, so the science
                # ePSF matches directly -- no FWHM or aperture adjustment needed.
                _zogy_sci_fwhm = float(header.get("FWHM_SCI", 0))
                if _zogy_sci_fwhm > 0:
                    input_yaml["fwhm"] = _zogy_sci_fwhm
                    input_yaml["science_fwhm"] = _zogy_sci_fwhm
                logging.info(
                    "ZOGY CONVD=REF: difference image has science PSF "
                    "(FWHM=%.2f px). ePSF matches directly - no adjustment needed.",
                    _zogy_sci_fwhm,
                )
                # Prefer the exact diff PSF written by _subtract_zogy: it
                # is the stamp the subtraction actually used, which may be
                # a star-stack/Moffat substitute when the saved ePSF was
                # rejected as degenerate.  Only ZOGY writes the card.
                _diffpsf_path = (
                    str(header.get("DIFFPSF", "")).strip()
                    if str(header.get("FORCECON", "")).strip().upper() == "ZOGY"
                    else ""
                )
                if _diffpsf_path and os.path.isfile(_diffpsf_path):
                    try:
                        from photutils.psf import ImagePSF

                        _psf_stamp = np.asarray(
                            fits.getdata(_diffpsf_path), dtype=float
                        )
                        _psf_h, _psf_w = _psf_stamp.shape
                        epsf_model = ImagePSF(
                            data=_psf_stamp,
                            flux=1.0,
                            x_0=float(_psf_w // 2),
                            y_0=float(_psf_h // 2),
                            oversampling=1,
                        )
                        # CONVD=REF means the diff PSF IS the science PSF
                        # (possibly repaired) -- when the science ePSF
                        # build failed it is also the right model for any
                        # later refit on the science image.
                        if _epsf_science is None:
                            _epsf_science = epsf_model
                        do_aperture_ONLY = False
                        logging.info(
                            "ZOGY CONVD=REF: using subtraction PSF stamp "
                            "from %s (%dx%d px) for photometry.",
                            _diffpsf_path,
                            _psf_h,
                            _psf_w,
                        )
                    except Exception as _e:
                        logging.warning(
                            "ZOGY CONVD=REF: failed to load DIFFPSF stamp "
                            "(%s); falling back to the science ePSF.",
                            _e,
                        )
                        _diffpsf_path = ""
                else:
                    _diffpsf_path = ""
                # If science ePSF build failed (sparse field), load the
                # PSF model file built by the ZOGY PSF builder.
                if epsf_model is None and not _diffpsf_path:
                    _sci_psf_base = f"PSF_model_image_{os.path.splitext(os.path.basename(science_path_original))[0]}.fits"
                    # Gridded-PSF runs keep model FITS under PSF_MODELS/;
                    # the plain layout writes them next to the outputs.
                    _sci_psf_file = os.path.join(write_dir, "PSF_MODELS", _sci_psf_base)
                    if not os.path.isfile(_sci_psf_file):
                        _sci_psf_file = os.path.join(write_dir, _sci_psf_base)
                    if os.path.isfile(_sci_psf_file):
                        try:
                            from photutils.psf import ImagePSF

                            with fits.open(_sci_psf_file) as _phdul:
                                _psf_stamp = np.asarray(_phdul[0].data, dtype=float)
                                _psf_hdr = _phdul[0].header
                            _psf_h, _psf_w = _psf_stamp.shape
                            # The saved stamp may live on an oversampled ePSF
                            # grid; honour the recorded OVERSAMP so the model
                            # maps correctly to native pixels (x_0/y_0 are in
                            # *native* output-grid units).
                            _psf_os = int(_psf_hdr.get("OVERSAMP", 1) or 1)
                            if _psf_os > 1:
                                _n_native = int(
                                    _psf_hdr.get(
                                        "PSFNPIX",
                                        int(round((_psf_w - 1) / _psf_os)),
                                    )
                                )
                                _x0 = (_n_native - 1) / 2.0
                                _origin = (
                                    float(_psf_hdr.get("PSFX0", (_psf_w - 1) / 2.0)),
                                    float(_psf_hdr.get("PSFY0", (_psf_h - 1) / 2.0)),
                                )
                                epsf_model = ImagePSF(
                                    data=_psf_stamp,
                                    flux=1.0,
                                    x_0=_x0,
                                    y_0=_x0,
                                    origin=_origin,
                                    oversampling=_psf_os,
                                )
                            else:
                                epsf_model = ImagePSF(
                                    data=_psf_stamp,
                                    flux=1.0,
                                    x_0=float(_psf_w // 2),
                                    y_0=float(_psf_h // 2),
                                    oversampling=1,
                                )
                            do_aperture_ONLY = False
                            _epsf_science = epsf_model
                            logging.info(
                                "ZOGY CONVD=REF: loaded science PSF model from %s "
                                "(%dx%d px) for photometry.",
                                os.path.basename(_sci_psf_file),
                                _psf_h,
                                _psf_w,
                            )
                        except Exception as _e:
                            logging.warning(
                                "ZOGY CONVD=REF: failed to load science PSF model (%s); "
                                "PSF photometry will be skipped.",
                                _e,
                            )
            elif _forceconv_diff == "SCI":
                _ref_fwhm_hdr = float(header.get("FWHM_REF", 0))
                _sci_fwhm_hdr = float(header.get("FWHM_SCI", 0))
                # Save original science ePSF for potential re-realization at target position
                _epsf_original = epsf_model

                # SFFT CONVD=SCI scales a science transient by the solved
                # convolution flux scale.  The photometry gain must invert that
                # final pixel scale so the difference flux returns to the same
                # e-/s convention used by the pre-subtraction zeropoint.
                _is_sfft_diff = (
                    "SOLPATH" in header or "FSCAL" in header or "FSCAL_CONV" in header
                ) and not _sub_is_zogy
                if _is_sfft_diff:
                    try:
                        _sci_gain = float(input_yaml.get("gain", 0.0))
                    except (TypeError, ValueError):
                        _sci_gain = np.nan
                    _sfft_science_gain = _sci_gain
                    _effective_gain = _sfft_difference_gain(
                        header,
                        _sci_gain,
                        convd=_forceconv_diff,
                        flux_corrected=_sfft_flux_correction_applied,
                    )
                    if np.isfinite(_effective_gain) and _effective_gain > 0:
                        _scale_key = (
                            "FSCAL_PHOT"
                            if _sfft_flux_correction_applied
                            else "FSCAL_CONV"
                        )
                        _scale_val = float(header.get(_scale_key, np.nan))
                        if abs(_effective_gain - _sci_gain) > 0.001:
                            logging.info(
                                "Updating gain for CONVD=SCI photometry: %.5g -> %.5g "
                                "e-/ADU (%s=%.5g).",
                                _sci_gain,
                                _effective_gain,
                                _scale_key,
                                _scale_val,
                            )
                        input_yaml["gain"] = _effective_gain
                    else:
                        logging.warning(
                            "CONVD=SCI SFFT gain correction failed; keeping "
                            "science gain %.5g e-/ADU.",
                            _sci_gain,
                        )

                if _ref_fwhm_hdr > 0 and _sci_fwhm_hdr > 0:
                    logging.info(
                        "ForceConv=SCI: difference image has reference PSF "
                        "(FWHM=%.2f px) instead of science PSF (FWHM=%.2f px). "
                        "Adjusting FWHM for target photometry and convolving ePSF to match.",
                        _ref_fwhm_hdr,
                        _sci_fwhm_hdr,
                    )
                    input_yaml["fwhm"] = _ref_fwhm_hdr

                    # Update aperture radius to match the convolved (reference) PSF.
                    # The aperture was originally sized from the science FWHM at line ~3367;
                    # after convolution the diff-image PSF is broader, so the aperture must
                    # scale proportionally to avoid underestimating counts_ref in limiting
                    # magnitude injection/recovery.
                    _sci_aperture = float(
                        (input_yaml.get("photometry") or {}).get(
                            "aperture_radius", _sci_fwhm_hdr
                        )
                    )
                    if _sci_fwhm_hdr > 0 and _sci_aperture > 0:
                        _new_aperture = odd(
                            int(
                                np.ceil(_sci_aperture * (_ref_fwhm_hdr / _sci_fwhm_hdr))
                            )
                        )
                        input_yaml["photometry"]["aperture_radius"] = _new_aperture
                        logging.info(
                            "Aperture radius updated for convolved PSF: %.2f -> %.2f px "
                            "(science FWHM=%.2f -> reference FWHM=%.2f).",
                            _sci_aperture,
                            float(_new_aperture),
                            _sci_fwhm_hdr,
                            _ref_fwhm_hdr,
                        )

                    # ZOGY CONVD=SCI: the diff carries the exact reference
                    # stamp the subtraction used (possibly a repaired
                    # substitute) -- prefer DIFFPSF over the science ePSF,
                    # which does not describe the diff image here.
                    if str(header.get("FORCECON", "")).strip().upper() == "ZOGY":
                        _zdiffpsf = str(header.get("DIFFPSF", "")).strip()
                        if _zdiffpsf and os.path.isfile(_zdiffpsf):
                            try:
                                from photutils.psf import ImagePSF

                                _zstamp = np.asarray(
                                    fits.getdata(_zdiffpsf), dtype=float
                                )
                                _zh, _zw = _zstamp.shape
                                epsf_model = ImagePSF(
                                    data=_zstamp,
                                    flux=1.0,
                                    x_0=float(_zw // 2),
                                    y_0=float(_zh // 2),
                                    oversampling=1,
                                )
                                _epsf_from_diffpsf = True
                                do_aperture_ONLY = False
                                logging.info(
                                    "ZOGY CONVD=SCI: using subtraction PSF "
                                    "stamp from %s (%dx%d px) for photometry.",
                                    _zdiffpsf,
                                    _zh,
                                    _zw,
                                )
                            except Exception as _e:
                                logging.warning(
                                    "ZOGY CONVD=SCI: failed to load DIFFPSF "
                                    "stamp (%s); keeping science ePSF.",
                                    _e,
                                )

                    # --- Convolve ePSF with SFFT kernel to match diff-image PSF ---
                    _solpath = str(header.get("SOLPATH", "")).strip()
                    if epsf_model is not None and _solpath and os.path.isfile(_solpath):
                        try:
                            from photutils.psf import GriddedPSFModel
                            from sfft.utils.SFFTSolutionReader import (
                                Realize_MatchingKernel,
                            )

                            _kerhw = int(header.get("KERHW", 0))
                            _kerorder = int(
                                header.get("KERORDER", header.get("KERPOLY", 0))
                            )
                            _L = 2 * _kerhw + 1

                            _ny, _nx = image.shape
                            # SFFT uses Fortran coordinates: X = column, Y = row
                            # Target position will be set after WCS conversion below;
                            # for a constant kernel (order 0) position doesn't matter.
                            # Use image centre as default (correct for order 0, approximate for >0).
                            _cx = (float(_nx) + 1.0) / 2.0
                            _cy = (float(_ny) + 1.0) / 2.0
                            _is_gridded_epsf = isinstance(epsf_model, GriddedPSFModel)
                            if _is_gridded_epsf:
                                # Each grid cell gets the kernel realized at
                                # its own fiducial position - the matching
                                # kernel is spatially varying, so one kernel
                                # cannot serve the whole field.  SFFT expects
                                # 1-based Fortran coordinates.
                                _XY_q = (
                                    np.asarray(epsf_model.grid_xypos, dtype=float) + 1.0
                                )
                            else:
                                _XY_q = np.array([[_cx, _cy]])

                            _ker_stack = Realize_MatchingKernel(_XY_q).FromFITS(
                                _solpath
                            )
                            # SFFT stores images/kernel in transposed (X, Y) = (col, row)
                            # order.  Transpose to numpy (Y, X) = (row, col) for fftconvolve.
                            _ker_2d = np.asarray(_ker_stack[0]).squeeze().T

                            if _is_gridded_epsf:
                                _ker_list = [
                                    np.asarray(_ker_stack[i]).squeeze().T
                                    for i in range(len(_XY_q))
                                ]
                                if all(
                                    _kk.ndim == 2 and _kk.shape[0] == _L
                                    for _kk in _ker_list
                                ):
                                    from ..photometry.psf import (
                                        convolve_gridded_epsf_with_kernel,
                                    )

                                    (
                                        _epsf_conv_model,
                                        _epsf_native_cube,
                                        _epsf_conv_cube,
                                    ) = convolve_gridded_epsf_with_kernel(
                                        epsf_model, _ker_list
                                    )
                                    epsf_model = _epsf_conv_model
                                    logging.info(
                                        "Gridded ePSF convolved with per-cell "
                                        "SFFT kernels (%d cells, KerHW=%d px, "
                                        "order=%d): each cell uses the kernel "
                                        "realized at its fiducial position.",
                                        len(_ker_list),
                                        _kerhw,
                                        _kerorder,
                                    )
                                    # Keep the existing 3-panel diagnostic:
                                    # show the cell nearest the image centre.
                                    _ic = int(
                                        np.argmin(
                                            (_XY_q[:, 0] - _cx) ** 2
                                            + (_XY_q[:, 1] - _cy) ** 2
                                        )
                                    )
                                    _epsf_native = _epsf_native_cube[_ic]
                                    _epsf_conv_native = _epsf_conv_cube[_ic]
                                    _ker_2d = _ker_list[_ic]

                                    # Kernel spatial-variation systematic,
                                    # same estimator as the single-ePSF path.
                                    if _kerorder > 0:
                                        try:
                                            _n_sample = 9
                                            _xs_k = np.linspace(1, _nx, _n_sample)
                                            _ys_k = np.linspace(1, _ny, _n_sample)
                                            _XY_sample = np.array(
                                                [[x, y] for y in _ys_k for x in _xs_k]
                                            )
                                            _ker_sample = Realize_MatchingKernel(
                                                _XY_sample
                                            ).FromFITS(_solpath)
                                            _ker_arrays = []
                                            for _ks in _ker_sample:
                                                _k2d = np.asarray(_ks).squeeze().T
                                                if (
                                                    _k2d.ndim == 2
                                                    and _k2d.shape[0] == _L
                                                ):
                                                    _ker_arrays.append(_k2d)
                                            if len(_ker_arrays) >= 4:
                                                _ker_stack_arr = np.stack(_ker_arrays)
                                                _ker_med = np.median(
                                                    _ker_stack_arr, axis=0
                                                )
                                                _ker_std = np.std(
                                                    _ker_stack_arr, axis=0
                                                )
                                                _nonzero = np.abs(_ker_med) > 1e-8
                                                if np.any(_nonzero):
                                                    _frac_var = np.median(
                                                        _ker_std[_nonzero]
                                                        / np.abs(_ker_med[_nonzero])
                                                    )
                                                    _psf_model_err_frac = float(
                                                        np.clip(
                                                            _frac_var * 0.5, 0.0, 0.20
                                                        )
                                                    )
                                                    if _psf_model_err_frac > 0.005:
                                                        input_yaml[
                                                            "psf_kernel_model_err_frac"
                                                        ] = _psf_model_err_frac
                                                        logging.info(
                                                            "SFFT kernel spatial variation: "
                                                            "median fractional variation=%.4f -> "
                                                            "PSF model error fraction=%.4f "
                                                            "(will be added as systematic to PSF photometry).",
                                                            _frac_var,
                                                            _psf_model_err_frac,
                                                        )
                                        except Exception as _ker_unc_e:
                                            logging.debug(
                                                "Kernel uncertainty estimation skipped: %s",
                                                _ker_unc_e,
                                            )

                                    # --- Diagnostic plot (same 3-panel format
                                    # as the single-ePSF path): centre-cell
                                    # ePSF / its kernel / convolved ePSF ---
                                    try:
                                        import matplotlib

                                        matplotlib.use("Agg", force=True)
                                        import matplotlib.pyplot as plt
                                        from astropy.visualization import ZScaleInterval

                                        from ..core.plotting_utils import (
                                            apply_autophot_mplstyle,
                                            get_plot_color,
                                            get_plot_ext,
                                            overlay_mask_hatch,
                                            safe_tight_layout,
                                        )

                                        apply_autophot_mplstyle()
                                        _zs = ZScaleInterval()
                                        _cmap_v = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
                                        _cmap_v = _cmap_v.with_extremes(bad="none")

                                        _fig, _axes = plt.subplots(
                                            1, 3, figsize=(15, 5)
                                        )
                                        _fig.suptitle(
                                            f"PSF Convolution - gridded ePSF cell {_ic} "
                                            f"(ForceConv=SCI, KerHW={_kerhw}, order={_kerorder})\n"
                                            f"{base_filename}",
                                            fontsize=11,
                                        )
                                        _v0 = _zs.get_limits(_epsf_native)
                                        _im0 = _axes[0].imshow(
                                            _epsf_native,
                                            origin="lower",
                                            cmap=_cmap_v,
                                            vmin=_v0[0],
                                            vmax=_v0[1],
                                        )
                                        overlay_mask_hatch(
                                            _axes[0], ~np.isfinite(_epsf_native)
                                        )
                                        _axes[0].set_title(
                                            "Science ePSF - centre cell\n(native pixels)"
                                        )
                                        _axes[0].set_xlabel("X (px)")
                                        _axes[0].set_ylabel("Y (px)")
                                        _fig.colorbar(
                                            _im0, ax=_axes[0], fraction=0.046, pad=0.04
                                        )
                                        _v1 = _zs.get_limits(_ker_2d)
                                        _im1 = _axes[1].imshow(
                                            _ker_2d,
                                            origin="lower",
                                            cmap=_cmap_v,
                                            vmin=_v1[0],
                                            vmax=_v1[1],
                                        )
                                        overlay_mask_hatch(
                                            _axes[1], ~np.isfinite(_ker_2d)
                                        )
                                        _axes[1].set_title(
                                            f"SFFT Kernel at cell fiducial\n({_ker_2d.shape[0]}x{_ker_2d.shape[1]} px)"
                                        )
                                        _axes[1].set_xlabel("X (px)")
                                        _axes[1].set_ylabel("Y (px)")
                                        _fig.colorbar(
                                            _im1, ax=_axes[1], fraction=0.046, pad=0.04
                                        )
                                        _v2 = _zs.get_limits(_epsf_conv_native)
                                        _im2 = _axes[2].imshow(
                                            _epsf_conv_native,
                                            origin="lower",
                                            cmap=_cmap_v,
                                            vmin=_v2[0],
                                            vmax=_v2[1],
                                        )
                                        overlay_mask_hatch(
                                            _axes[2], ~np.isfinite(_epsf_conv_native)
                                        )
                                        _axes[2].set_title(
                                            "Convolved ePSF - centre cell\n(diff-image PSF, native px)"
                                        )
                                        _axes[2].set_xlabel("X (px)")
                                        _axes[2].set_ylabel("Y (px)")
                                        _fig.colorbar(
                                            _im2, ax=_axes[2], fraction=0.046, pad=0.04
                                        )
                                        safe_tight_layout(_fig, rect=[0, 0, 1, 0.92])
                                        _plot_path = os.path.join(
                                            os.path.dirname(fpath),
                                            f"PSF_Convolution_{os.path.splitext(base_filename)[0]}{get_plot_ext(input_yaml)}",
                                        )
                                        _fig.savefig(
                                            _plot_path,
                                            dpi=150,
                                            bbox_inches="tight",
                                            facecolor=get_plot_color(
                                                "figure_facecolor"
                                            ),
                                        )
                                        plt.close(_fig)
                                        logging.info(
                                            "Saved PSF convolution diagnostic plot: %s",
                                            os.path.basename(_plot_path),
                                        )
                                    except Exception as _pe:
                                        logging.debug(
                                            "PSF convolution plot failed: %s", _pe
                                        )
                                        if "_fig" in locals():
                                            plt.close(_fig)
                                else:
                                    logging.warning(
                                        "SFFT per-cell kernel realization "
                                        "failed (shapes %s, expected %dx%d); "
                                        "using unconvolved gridded ePSF.",
                                        str([_kk.shape for _kk in _ker_list]),
                                        _L,
                                        _L,
                                    )
                                    _ker_2d = None
                            elif _ker_2d.ndim == 2 and _ker_2d.shape[0] == _L:
                                # The SFFT kernel operates in native
                                # (un-oversampled) pixel space while the ePSF
                                # may be oversampled.  convolve_epsf_with_kernel
                                # applies the kernel to every oversampled phase
                                # at once (each native-pixel tap shifts by a
                                # whole sampling period on the ePSF grid), so
                                # the stamp is never resampled.
                                from ..photometry.psf import convolve_epsf_with_kernel

                                (
                                    _epsf_conv_model,
                                    _epsf_native,
                                    _epsf_conv_native,
                                ) = convolve_epsf_with_kernel(epsf_model, _ker_2d)
                                epsf_model = _epsf_conv_model
                                # Record where the kernel was realised: on a
                                # spatially-varying SFFT kernel the convolved
                                # PSF is only correct near this position.
                                try:
                                    epsf_model._autophot_sfft_kernel_xy = (
                                        float(bg_target_x_pix),
                                        float(bg_target_y_pix),
                                    )
                                except Exception as _e:
                                    logging.debug(
                                        "Could not record SFFT kernel "
                                        "realization position on ePSF: %s",
                                        _e,
                                    )
                                logging.info(
                                    "ePSF convolved with SFFT kernel (KerHW=%d px, order=%d): "
                                    "PSF model now matches difference-image PSF (FWHM=%.2f px).",
                                    _kerhw,
                                    _kerorder,
                                    _ref_fwhm_hdr,
                                )

                                # --- SFFT kernel uncertainty estimation ---
                                # For spatially-varying kernels (order > 0), the
                                # kernel realized at the target position has
                                # uncertainty from the polynomial fit to the
                                # spatially-varying kernel coefficients.  We
                                # estimate this by sampling the kernel at
                                # multiple positions and measuring the pixel-
                                # to-pixel variation.  The fractional PSF
                                # model error is propagated as a systematic
                                # on the PSF photometry.
                                if _kerorder > 0:
                                    try:
                                        _n_sample = 9
                                        _xs_k = np.linspace(1, _nx, _n_sample)
                                        _ys_k = np.linspace(1, _ny, _n_sample)
                                        _XY_sample = np.array(
                                            [[x, y] for y in _ys_k for x in _xs_k]
                                        )
                                        _ker_sample = Realize_MatchingKernel(
                                            _XY_sample
                                        ).FromFITS(_solpath)
                                        _ker_arrays = []
                                        for _ks in _ker_sample:
                                            _k2d = np.asarray(_ks).squeeze().T
                                            if _k2d.ndim == 2 and _k2d.shape[0] == _L:
                                                _ker_arrays.append(_k2d)
                                        if len(_ker_arrays) >= 4:
                                            _ker_stack_arr = np.stack(_ker_arrays)
                                            # Pixel-to-pixel variation across
                                            # spatial positions, normalized by
                                            # the median kernel at each pixel.
                                            _ker_med = np.median(_ker_stack_arr, axis=0)
                                            _ker_std = np.std(_ker_stack_arr, axis=0)
                                            _nonzero = np.abs(_ker_med) > 1e-8
                                            if np.any(_nonzero):
                                                _frac_var = np.median(
                                                    _ker_std[_nonzero]
                                                    / np.abs(_ker_med[_nonzero])
                                                )
                                                # The PSF model error is the
                                                # fractional kernel variation
                                                # times the flux fraction in
                                                # the convolved PSF (typically
                                                # ~0.5 for a matching kernel).
                                                # Clamp to [0, 0.2] (20% is
                                                # extreme; indicates bad fit).
                                                _psf_model_err_frac = float(
                                                    np.clip(_frac_var * 0.5, 0.0, 0.20)
                                                )
                                                if _psf_model_err_frac > 0.005:
                                                    input_yaml[
                                                        "psf_kernel_model_err_frac"
                                                    ] = _psf_model_err_frac
                                                    logging.info(
                                                        "SFFT kernel spatial variation: "
                                                        "median fractional variation=%.4f -> "
                                                        "PSF model error fraction=%.4f "
                                                        "(will be added as systematic to PSF photometry).",
                                                        _frac_var,
                                                        _psf_model_err_frac,
                                                    )
                                    except Exception as _ker_unc_e:
                                        logging.debug(
                                            "Kernel uncertainty estimation skipped: %s",
                                            _ker_unc_e,
                                        )

                                # --- Diagnostic plot: original ePSF / kernel / convolved ePSF ---
                                try:
                                    import matplotlib

                                    matplotlib.use("Agg", force=True)
                                    import matplotlib.pyplot as plt
                                    from astropy.visualization import ZScaleInterval

                                    from ..core.plotting_utils import (
                                        apply_autophot_mplstyle,
                                        get_plot_color,
                                        get_plot_ext,
                                        overlay_mask_hatch,
                                        safe_tight_layout,
                                    )

                                    apply_autophot_mplstyle()
                                    _zs = ZScaleInterval()
                                    _cmap_v = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
                                    _cmap_v = _cmap_v.with_extremes(bad="none")

                                    _fig, _axes = plt.subplots(1, 3, figsize=(15, 5))
                                    _fig.suptitle(
                                        f"PSF Convolution (ForceConv=SCI, KerHW={_kerhw}, order={_kerorder})\n"
                                        f"{base_filename}",
                                        fontsize=11,
                                    )
                                    # Original ePSF (native resolution for fair comparison)
                                    _v0 = _zs.get_limits(_epsf_native)
                                    _im0 = _axes[0].imshow(
                                        _epsf_native,
                                        origin="lower",
                                        cmap=_cmap_v,
                                        vmin=_v0[0],
                                        vmax=_v0[1],
                                    )
                                    overlay_mask_hatch(
                                        _axes[0], ~np.isfinite(_epsf_native)
                                    )
                                    _axes[0].set_title(
                                        "Original Science ePSF\n(native pixels)"
                                    )
                                    _axes[0].set_xlabel("X (px)")
                                    _axes[0].set_ylabel("Y (px)")
                                    _fig.colorbar(
                                        _im0, ax=_axes[0], fraction=0.046, pad=0.04
                                    )
                                    # SFFT kernel
                                    _v1 = _zs.get_limits(_ker_2d)
                                    _im1 = _axes[1].imshow(
                                        _ker_2d,
                                        origin="lower",
                                        cmap=_cmap_v,
                                        vmin=_v1[0],
                                        vmax=_v1[1],
                                    )
                                    overlay_mask_hatch(_axes[1], ~np.isfinite(_ker_2d))
                                    _axes[1].set_title(
                                        f"SFFT Matching Kernel\n({_ker_2d.shape[0]}x{_ker_2d.shape[1]} px)"
                                    )
                                    _axes[1].set_xlabel("X (px)")
                                    _axes[1].set_ylabel("Y (px)")
                                    _fig.colorbar(
                                        _im1, ax=_axes[1], fraction=0.046, pad=0.04
                                    )
                                    # Convolved ePSF (native resolution)
                                    _v2 = _zs.get_limits(_epsf_conv_native)
                                    _im2 = _axes[2].imshow(
                                        _epsf_conv_native,
                                        origin="lower",
                                        cmap=_cmap_v,
                                        vmin=_v2[0],
                                        vmax=_v2[1],
                                    )
                                    overlay_mask_hatch(
                                        _axes[2], ~np.isfinite(_epsf_conv_native)
                                    )
                                    _axes[2].set_title(
                                        "Convolved ePSF\n(diff-image PSF, native px)"
                                    )
                                    _axes[2].set_xlabel("X (px)")
                                    _axes[2].set_ylabel("Y (px)")
                                    _fig.colorbar(
                                        _im2, ax=_axes[2], fraction=0.046, pad=0.04
                                    )
                                    safe_tight_layout(_fig, rect=[0, 0, 1, 0.92])
                                    _plot_path = os.path.join(
                                        os.path.dirname(fpath),
                                        f"PSF_Convolution_{os.path.splitext(base_filename)[0]}{get_plot_ext(input_yaml)}",
                                    )
                                    _fig.savefig(
                                        _plot_path,
                                        dpi=150,
                                        bbox_inches="tight",
                                        facecolor=get_plot_color("figure_facecolor"),
                                    )
                                    plt.close(_fig)
                                    logging.info(
                                        "Saved PSF convolution diagnostic plot: %s",
                                        os.path.basename(_plot_path),
                                    )
                                except Exception as _pe:
                                    logging.debug(
                                        "PSF convolution plot failed: %s", _pe
                                    )
                                    if "_fig" in locals():
                                        plt.close(_fig)
                            else:
                                logging.warning(
                                    "SFFT kernel realization failed (shape %s, expected %dx%d); "
                                    "using unconvolved science ePSF for diff photometry.",
                                    str(_ker_2d.shape),
                                    _L,
                                    _L,
                                )
                        except Exception as _e:
                            logging.warning(
                                "Failed to convolve ePSF with SFFT kernel: %s. "
                                "Using unconvolved science ePSF (shape mismatch may bias flux).",
                                _e,
                            )
                    elif epsf_model is not None and not _epsf_from_diffpsf:
                        # No SFFT solution file (e.g. HOTPANTS fallback).
                        # Convolve ePSF with a Gaussian kernel sized to match
                        # the FWHM difference so the PSF model approximates the
                        # broader reference PSF in the diff image.  Skipped when
                        # epsf_model is already the exact diff-image stamp
                        # (ZOGY DIFFPSF): convolving it again would
                        # over-broaden the model and bias the fit flux.
                        try:
                            from astropy.convolution import Gaussian2DKernel

                            from ..photometry.psf import convolve_epsf_with_kernel

                            _fwhm_diff = np.sqrt(
                                max(_ref_fwhm_hdr, 0) ** 2 - max(_sci_fwhm_hdr, 0) ** 2
                            )
                            if _fwhm_diff > 0.1:
                                _gauss_sigma = _fwhm_diff / 2.3548
                                _gauss_kernel = Gaussian2DKernel(
                                    _gauss_sigma,
                                    x_size=int(2 * int(np.ceil(_gauss_sigma * 3)) + 1),
                                    y_size=int(2 * int(np.ceil(_gauss_sigma * 3)) + 1),
                                )
                                from photutils.psf import GriddedPSFModel as _GPM

                                if isinstance(epsf_model, _GPM):
                                    from ..photometry.psf import (
                                        convolve_gridded_epsf_with_kernel,
                                    )

                                    _n_cells = len(epsf_model.grid_xypos)
                                    (
                                        _epsf_conv_model,
                                        _epsf_native,
                                        _epsf_conv_native,
                                    ) = convolve_gridded_epsf_with_kernel(
                                        epsf_model,
                                        [_gauss_kernel.array] * _n_cells,
                                    )
                                else:
                                    (
                                        _epsf_conv_model,
                                        _epsf_native,
                                        _epsf_conv_native,
                                    ) = convolve_epsf_with_kernel(
                                        epsf_model, _gauss_kernel.array
                                    )
                                epsf_model = _epsf_conv_model
                                logging.info(
                                    "ePSF convolved with Gaussian kernel (sigma=%.2f px, "
                                    "FWHM_diff=%.2f px) to approximate reference PSF "
                                    "(no SFFT kernel available, e.g. HOTPANTS).",
                                    _gauss_sigma,
                                    _fwhm_diff,
                                )
                            else:
                                logging.info(
                                    "FWHM difference too small (%.2f px); using unconvolved ePSF.",
                                    _fwhm_diff,
                                )
                        except Exception as _e:
                            logging.warning(
                                "Gaussian ePSF convolution failed: %s. "
                                "Using unconvolved science ePSF for diff photometry.",
                                _e,
                            )
            elif _forceconv_diff == "REF":
                logging.debug(
                    "ForceConv=REF: difference image has science PSF (consistent with PSF model)."
                )

        imageWCS = get_wcs(header)
        if imageWCS is None:
            # subtract() guarantees a science-grid WCS on the difference
            # image, and the non-subtraction path carries the plate-solved
            # science WCS, so reaching this point with no WCS means the
            # file on disk was replaced or corrupted.  Reuse the target
            # pixel recorded before subtraction rather than crash on
            # AttributeError or silently misplace the target.
            _tx_stored = input_yaml.get("target_x_pix")
            _ty_stored = input_yaml.get("target_y_pix")
            if (
                _tx_stored is not None
                and _ty_stored is not None
                and np.isfinite(_tx_stored)
                and np.isfinite(_ty_stored)
            ):
                logging.error(
                    "No usable WCS in %s; keeping pre-subtraction target "
                    "pixel (%.3f, %.3f).",
                    os.path.basename(fpath),
                    float(_tx_stored),
                    float(_ty_stored),
                )
                target_x_pix, target_y_pix = (
                    float(_tx_stored),
                    float(_ty_stored),
                )
            else:
                raise RuntimeError(
                    f"No usable WCS in {fpath} and no stored target pixel; "
                    "cannot locate the target on this image."
                )
        else:
            target_x_pix, target_y_pix = imageWCS.all_world2pix(
                input_yaml["target_ra"],
                input_yaml["target_dec"],
                wcs_origin,
            )

        # Prevent downstream local background failures when WCS maps the
        # target outside the trimmed image (this can happen when a plate
        # solution WCS is used but its projection/distortion model disagrees
        # with the pipeline's internal alignment expectations).
        # For local background fitting only, clamp x/y into image bounds so
        # `remove_local_surface()` does not hard-fail when the plate solution
        # maps the expected transient position outside the trimmed frame.
        # Keep `target_x_pix/y_pix` unchanged for the actual transient centroid
        # fitting (so we do not silently "move" the transient).
        ny, nx = image.shape[0], image.shape[1]
        bg_target_x_pix = (
            float(target_x_pix) if np.isfinite(target_x_pix) else float(nx) / 2.0
        )
        bg_target_y_pix = (
            float(target_y_pix) if np.isfinite(target_y_pix) else float(ny) / 2.0
        )
        if not (0 <= bg_target_x_pix < nx and 0 <= bg_target_y_pix < ny):
            margin = int(max(1, np.ceil(1.0 * float(ImageFWHM))))
            xlo = min(max(0, margin), nx - 1)
            ylo = min(max(0, margin), ny - 1)
            xhi = max(0, nx - 1 - margin)
            yhi = max(0, ny - 1 - margin)
            bg_target_x_pix = float(np.clip(bg_target_x_pix, xlo, xhi))
            bg_target_y_pix = float(np.clip(bg_target_y_pix, ylo, yhi))
            logging.warning(
                "Target pixel from WCS (%.1f, %.1f) outside image (%dx%d); clamping to (%.1f, %.1f) only for local background fit.",
                float(target_x_pix) if np.isfinite(target_x_pix) else float("nan"),
                float(target_y_pix) if np.isfinite(target_y_pix) else float("nan"),
                int(nx),
                int(ny),
                bg_target_x_pix,
                bg_target_y_pix,
            )

        input_yaml["target_ra"] = target_coords.ra.degree
        input_yaml["target_dec"] = target_coords.dec.degree
        input_yaml["target_x_pix"] = target_x_pix
        input_yaml["target_y_pix"] = target_y_pix

        # The solved SFFT kernel sum is the local flux scale.  A spatially
        # varying kernel can make that target scale differ from the header's
        # field mean, so refine the photometric gain at the target position
        # before any aperture, PSF, or limiting-magnitude measurements.
        if (
            _forceconv_diff == "SCI"
            and _is_sfft_diff
            and np.isfinite(target_x_pix)
            and np.isfinite(target_y_pix)
            and np.isfinite(_sfft_science_gain)
            and _sfft_science_gain > 0
        ):
            _solpath_gain = str(header.get("SOLPATH", "")).strip()
            if _solpath_gain and os.path.isfile(_solpath_gain):
                try:
                    from sfft.utils.SFFTSolutionReader import Realize_FluxScaling

                    _xy_fortran = np.array(
                        [
                            [
                                float(target_x_pix) + 1.0,
                                float(target_y_pix) + 1.0,
                            ]
                        ]
                    )
                    _local_fscal_arr = np.asarray(
                        Realize_FluxScaling(_xy_fortran).FromFITS(_solpath_gain),
                        dtype=float,
                    ).reshape(-1)
                    if _local_fscal_arr.size == 0:
                        raise ValueError("empty local SFFT flux scale")
                    _local_fscal = float(_local_fscal_arr[0])
                    if (
                        _sfft_flux_correction_applied
                        and _sfft_flux_correction is not None
                    ):
                        _local_fscal *= _sfft_flux_correction
                    if not (np.isfinite(_local_fscal) and _local_fscal > 0):
                        raise ValueError(
                            f"non-positive local SFFT flux scale {_local_fscal}"
                        )
                    _target_gain = _sfft_difference_gain(
                        header,
                        _sfft_science_gain,
                        convd="SCI",
                        flux_scale=_local_fscal,
                    )
                    if np.isfinite(_target_gain) and _target_gain > 0:
                        _current_gain = float(input_yaml.get("gain", np.nan))
                        if (
                            not np.isfinite(_current_gain)
                            or abs(_target_gain - _current_gain) > 0.001
                        ):
                            logging.info(
                                "SFFT target flux scale %.5f gives gain %.5g "
                                "e-/ADU at (%.1f, %.1f).",
                                _local_fscal,
                                _target_gain,
                                float(target_x_pix),
                                float(target_y_pix),
                            )
                        input_yaml["gain"] = _target_gain
                except Exception as _gain_e:
                    logging.debug(
                        "Target-local SFFT gain refinement failed: %s", _gain_e
                    )

        # --- Re-realize SFFT kernel at target position for spatially-varying kernels ---
        # When KerPolyOrder > 0, the SFFT kernel changes across the field.
        # The initial realization used the image centre; now that we know the
        # target position, re-realize and re-convolve the ePSF for accuracy.
        # A GriddedPSFModel is skipped: each cell was already convolved with
        # the kernel realized at its own fiducial, and evaluate() interpolates
        # the local PSF at the target position - more correct than any single
        # re-realized kernel.
        try:
            from photutils.psf import GriddedPSFModel as _GPM_re

            _epsf_is_gridded = isinstance(epsf_model, _GPM_re)
        except Exception as _e:
            logging.debug(
                "GriddedPSFModel check failed; treating ePSF as "
                "non-gridded: %s",
                _e,
            )
            _epsf_is_gridded = False
        if _epsf_is_gridded and _forceconv_diff == "SCI":
            logging.info(
                "Gridded ePSF: skipping target-position kernel "
                "re-realization - each grid cell already carries the "
                "kernel realized at its own fiducial."
            )
        if (
            _forceconv_diff == "SCI"
            and epsf_model is not None
            and _epsf_original is not None
            and not _epsf_is_gridded
            and PreformSubtraction
            and np.isfinite(target_x_pix)
            and np.isfinite(target_y_pix)
        ):
            _solpath = str(header.get("SOLPATH", "")).strip()
            _kerorder_re = int(header.get("KERORDER", header.get("KERPOLY", 0)))
            if _kerorder_re > 0 and _solpath and os.path.isfile(_solpath):
                try:
                    from sfft.utils.SFFTSolutionReader import Realize_MatchingKernel

                    from ..photometry.psf import convolve_epsf_with_kernel

                    _kerhw_re = int(header.get("KERHW", 0))
                    _L_re = 2 * _kerhw_re + 1
                    # SFFT Fortran coordinates: X = column, Y = row, 1-based.
                    _XY_q_re = np.array(
                        [
                            [
                                float(target_x_pix) + 1.0,
                                float(target_y_pix) + 1.0,
                            ]
                        ]
                    )

                    _ker_stack_re = Realize_MatchingKernel(_XY_q_re).FromFITS(_solpath)
                    # Transpose from SFFT (X, Y) to numpy (Y, X) for fftconvolve
                    _ker_2d_re = np.asarray(_ker_stack_re[0]).squeeze().T

                    if _ker_2d_re.ndim == 2 and _ker_2d_re.shape[0] == _L_re:
                        (
                            epsf_model,
                            _epsf_native_re,
                            _epsf_conv_native_re,
                        ) = convolve_epsf_with_kernel(_epsf_original, _ker_2d_re)
                        logging.info(
                            "ePSF re-convolved with SFFT kernel at target position "
                            "(%.1f, %.1f) for spatially-varying kernel (order=%d).",
                            float(target_x_pix),
                            float(target_y_pix),
                            _kerorder_re,
                        )

                        # --- Diagnostic plot: original ePSF / target kernel / re-convolved ePSF ---
                        try:
                            import matplotlib

                            matplotlib.use("Agg", force=True)
                            import matplotlib.pyplot as plt
                            from astropy.visualization import ZScaleInterval

                            from ..core.plotting_utils import (
                                apply_autophot_mplstyle,
                                get_plot_color,
                                get_plot_ext,
                                overlay_mask_hatch,
                                safe_tight_layout,
                            )

                            apply_autophot_mplstyle()
                            _zs_r = ZScaleInterval()
                            _cmap_vr = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
                            _cmap_vr = _cmap_vr.with_extremes(bad="none")

                            _fig_r, _axes_r = plt.subplots(1, 3, figsize=(15, 5))
                            _fig_r.suptitle(
                                f"PSF Re-convolution at target ({target_x_pix:.1f}, {target_y_pix:.1f})\n"
                                f"ForceConv=SCI, KerHW={_kerhw_re}, order={_kerorder_re} | {base_filename}",
                                fontsize=11,
                            )
                            _v0r = _zs_r.get_limits(_epsf_native_re)
                            _im0r = _axes_r[0].imshow(
                                _epsf_native_re,
                                origin="lower",
                                cmap=_cmap_vr,
                                vmin=_v0r[0],
                                vmax=_v0r[1],
                            )
                            overlay_mask_hatch(
                                _axes_r[0], ~np.isfinite(_epsf_native_re)
                            )
                            _axes_r[0].set_title(
                                "Original Science ePSF\n(native pixels)"
                            )
                            _axes_r[0].set_xlabel("X (px)")
                            _axes_r[0].set_ylabel("Y (px)")
                            _fig_r.colorbar(
                                _im0r, ax=_axes_r[0], fraction=0.046, pad=0.04
                            )
                            _v1r = _zs_r.get_limits(_ker_2d_re)
                            _im1r = _axes_r[1].imshow(
                                _ker_2d_re,
                                origin="lower",
                                cmap=_cmap_vr,
                                vmin=_v1r[0],
                                vmax=_v1r[1],
                            )
                            overlay_mask_hatch(_axes_r[1], ~np.isfinite(_ker_2d_re))
                            _axes_r[1].set_title(
                                f"Kernel at target pos\n({_ker_2d_re.shape[0]}x{_ker_2d_re.shape[1]} px)"
                            )
                            _axes_r[1].set_xlabel("X (px)")
                            _axes_r[1].set_ylabel("Y (px)")
                            _fig_r.colorbar(
                                _im1r, ax=_axes_r[1], fraction=0.046, pad=0.04
                            )
                            _v2r = _zs_r.get_limits(_epsf_conv_native_re)
                            _im2r = _axes_r[2].imshow(
                                _epsf_conv_native_re,
                                origin="lower",
                                cmap=_cmap_vr,
                                vmin=_v2r[0],
                                vmax=_v2r[1],
                            )
                            overlay_mask_hatch(
                                _axes_r[2], ~np.isfinite(_epsf_conv_native_re)
                            )
                            _axes_r[2].set_title(
                                "Re-convolved ePSF\n(target kernel, native px)"
                            )
                            _axes_r[2].set_xlabel("X (px)")
                            _axes_r[2].set_ylabel("Y (px)")
                            _fig_r.colorbar(
                                _im2r, ax=_axes_r[2], fraction=0.046, pad=0.04
                            )
                            safe_tight_layout(_fig_r, rect=[0, 0, 1, 0.92])
                            _plot_path_re = os.path.join(
                                os.path.dirname(fpath),
                                f"PSF_Reconv_Target_{os.path.splitext(base_filename)[0]}{get_plot_ext(input_yaml)}",
                            )
                            _fig_r.savefig(
                                _plot_path_re,
                                dpi=150,
                                bbox_inches="tight",
                                facecolor=get_plot_color("figure_facecolor"),
                            )
                            plt.close(_fig_r)
                            logging.info(
                                "Saved PSF re-convolution diagnostic plot: %s",
                                os.path.basename(_plot_path_re),
                            )
                        except Exception as _pe_re:
                            logging.debug("PSF re-convolution plot failed: %s", _pe_re)
                            if "_fig_r" in locals():
                                plt.close(_fig_r)
                except Exception as _e:
                    logging.debug(
                        "Re-realization of SFFT kernel at target position failed: %s "
                        "(using image-centre kernel realization).",
                        _e,
                    )

        # For subtraction diagnostics: keep a copy of the pre-local-background
        # image so the difference panel reflects the raw subtraction output.
        # Local background subtraction is a photometry aid and can visually
        # suppress real residual structure in the difference image.
        diff_image_for_plot = (
            image if not PreformSubtraction else np.array(image, copy=True)
        )

        # Optional: LPI-style local background infill under the transient only
        # (structured backgrounds). This is a small-stamp, target-only correction
        # inspired by Saydjari & Finkbeiner 2022 (ApJ 933:155).
        phot_cfg = input_yaml.get("photometry") or {}
        lpi_extra_flux_err = np.nan
        if bool(phot_cfg.get("lpi_background_for_target", False)):
            try:
                # Optional external module (Saydjari & Finkbeiner 2022 LPI
                # background prediction); not shipped with the repo.  The
                # block below exits gracefully when it is unavailable.
                from .lpi_background import (  # type: ignore  # pyrefly: ignore[missing-import]
                    predict_background_under_source,
                    save_lpi_diagnostic_plot,
                )

                fwhm_px = float(ImageFWHM)
                inner_r = (
                    float(phot_cfg.get("lpi_inner_radius_scale_fwhm", 1.5)) * fwhm_px
                )
                outer_r = (
                    float(phot_cfg.get("lpi_outer_radius_scale_fwhm", 4.5)) * fwhm_px
                )
                half = int(
                    np.ceil(
                        float(phot_cfg.get("lpi_stamp_half_size_scale_fwhm", 6.0))
                        * fwhm_px
                    )
                )
                raw_min_shift = phot_cfg.get("lpi_min_shift_px", None)
                min_shift_px = (
                    float(raw_min_shift)
                    if raw_min_shift is not None
                    else float(outer_r)
                )
                # Snapshot the local stamp before applying LPI (for safety checks).
                stamp_before = np.array(
                    image[
                        max(0, int(np.rint(bg_target_y_pix)) - half) : min(
                            image.shape[0], int(np.rint(bg_target_y_pix)) + half + 1
                        ),
                        max(0, int(np.rint(bg_target_x_pix)) - half) : min(
                            image.shape[1], int(np.rint(bg_target_x_pix)) + half + 1
                        ),
                    ],
                    dtype=float,
                    copy=True,
                )
                bg_pred, bg_sig = predict_background_under_source(
                    image,
                    x0=float(bg_target_x_pix),
                    y0=float(bg_target_y_pix),
                    inner_radius_px=inner_r,
                    outer_radius_px=outer_r,
                    stamp_half_size_px=half,
                    n_samples=int(phot_cfg.get("lpi_n_samples", 250)),
                    sample_window_px=int(phot_cfg.get("lpi_sample_window_px", 30)),
                    min_shift_px=min_shift_px,
                    ridge_lambda=float(phot_cfg.get("lpi_ridge_lambda", 0.01)),
                    rng_seed=input_yaml.get("rng_seed", None),
                )
                # Apply only inside the hidden region (bg_pred is 0 elsewhere).
                y0i = int(np.rint(float(bg_target_y_pix)))
                x0i = int(np.rint(float(bg_target_x_pix)))
                y1 = max(0, y0i - half)
                y2 = min(image.shape[0], y0i + half + 1)
                x1 = max(0, x0i - half)
                x2 = min(image.shape[1], x0i + half + 1)
                sy1 = half - (y0i - y1)
                sx1 = half - (x0i - x1)
                sy2 = sy1 + (y2 - y1)
                sx2 = sx1 + (x2 - x1)
                image[y1:y2, x1:x2] = image[y1:y2, x1:x2] - bg_pred[sy1:sy2, sx1:sx2]

                # Safety: if the LPI correction would remove essentially all signal in the PSF core,
                # skip it (this indicates the regression learned the source, not the background).
                try:
                    stamp_after = np.array(
                        image[y1:y2, x1:x2], dtype=np.float32, copy=False
                    )
                except ValueError:
                    # NumPy 2.0+ raises ValueError if copy cannot be avoided
                    stamp_after = np.asarray(image[y1:y2, x1:x2], dtype=np.float32)
                yy0, xx0 = np.mgrid[0 : bg_pred.shape[0], 0 : bg_pred.shape[1]]
                rr0 = np.hypot(xx0 - half, yy0 - half)
                core = rr0 <= float(inner_r)
                core_before = float(np.nansum(stamp_before[core[sy1:sy2, sx1:sx2]]))
                core_after = float(np.nansum(stamp_after[core[sy1:sy2, sx1:sx2]]))
                if np.isfinite(core_before) and np.isfinite(core_after):
                    # If the pre-LPI core sum is <= 0 (possible in noisy/oversubtracted
                    # difference images), the ratio test is not meaningful. In that case,
                    # conservatively skip LPI and keep the original image.
                    if core_before <= 0:
                        image[y1:y2, x1:x2] = (
                            image[y1:y2, x1:x2] + bg_pred[sy1:sy2, sx1:sx2]
                        )
                        raise RuntimeError(
                            "LPI core-flux safety triggered (core_before<=0; ratio undefined); "
                            "skipping LPI to preserve transient flux."
                        )
                    frac = core_after / core_before
                    if frac < 0.2:
                        # Revert subtraction in the stamp region.
                        image[y1:y2, x1:x2] = (
                            image[y1:y2, x1:x2] + bg_pred[sy1:sy2, sx1:sx2]
                        )
                        raise RuntimeError(
                            f"LPI core-flux safety triggered (core_after/core_before={frac:.3f}); "
                            "skipping LPI to preserve transient flux."
                        )

                # Mark that LPI has already been applied to the target region in this image.
                # This prevents double-application in PSF.fit (which would suppress real flux).
                input_yaml["_lpi_target_applied_to_image"] = True

                # Optional diagnostic plot (no "saved plot" log line).
                try:
                    if bool(phot_cfg.get("lpi_save_diagnostic_plot", True)):
                        from ..core.plotting_utils import get_plot_ext

                        base0 = os.path.splitext(os.path.basename(fpath))[0]
                        write_dir0 = os.path.dirname(fpath)
                        save_png = os.path.join(
                            write_dir0,
                            f"Injection_Target_{base0}{get_plot_ext(input_yaml)}",
                        )
                        save_lpi_diagnostic_plot(
                            image=diff_image_for_plot if PreformSubtraction else image,
                            x0=float(bg_target_x_pix),
                            y0=float(bg_target_y_pix),
                            stamp_half_size_px=int(half),
                            inner_radius_px=float(inner_r),
                            outer_radius_px=float(outer_r),
                            bg_pred=np.asarray(bg_pred, float),
                            bg_sig=np.asarray(bg_sig, float),
                            save_path=str(save_png),
                            title=f"LPI target background infill: {base0}",
                        )
                except Exception as _e:
                    logging.debug(
                        "LPI background-infill diagnostic plot failed: %s", _e
                    )

                # Convert per-pixel predicted background scatter (in image units)
                # into an additional flux uncertainty term inside the transient
                # aperture. This is a conservative proxy for correlated-background
                # uncertainty (Saydjari & Finkbeiner 2022).
                # NOTE: bg_sig is in image units (ADU) while flux_AP_err is in
                # e-/s, so the aperture-integrated scatter must be multiplied
                # by the gain before the exposure-time conversion.
                try:
                    phot_ap_rad = (input_yaml.get("photometry") or {}).get(
                        "aperture_radius", None
                    )
                    if phot_ap_rad is None:
                        phot_ap_rad = float(
                            (input_yaml.get("photometry") or {}).get(
                                "aperture_size", 1.7
                            )
                        ) * float(ImageFWHM)
                    ap_rad = float(phot_ap_rad)
                    yy, xx = np.mgrid[0 : bg_sig.shape[0], 0 : bg_sig.shape[1]]
                    rr = np.hypot(xx - half, yy - half)
                    ap_mask = rr <= ap_rad
                    sig_ap = np.asarray(bg_sig, float)[ap_mask]
                    sig_ap = sig_ap[np.isfinite(sig_ap)]
                    if sig_ap.size > 0:
                        extra_counts_err = float(np.sqrt(np.sum(sig_ap**2)))
                        exptime = float(input_yaml["exposure_time"])
                        _lpi_gain = float(resolve_gain_e_per_adu(None, input_yaml))
                        if (
                            np.isfinite(exptime)
                            and exptime > 0
                            and np.isfinite(_lpi_gain)
                            and _lpi_gain > 0
                        ):
                            lpi_extra_flux_err = extra_counts_err * _lpi_gain / exptime
                except Exception as _e:
                    logging.debug(
                        "LPI extra flux-error term could not be computed; "
                        "leaving as NaN: %s",
                        _e,
                    )
                    lpi_extra_flux_err = np.nan

                logging.info(
                    "Target LPI background infill applied (inner=%.1f px, outer=%.1f px, samples=%d).",
                    float(inner_r),
                    float(outer_r),
                    int(phot_cfg.get("lpi_n_samples", 250)),
                )
            except Exception as e:
                log_warning_from_exception(
                    logging.getLogger(__name__.rsplit(".", 1)[-1]),
                    "Target LPI background infill failed; continuing without it",
                    e,
                )

        # The injection/recovery limiting-magnitude trials run later on this
        # same difference image; stash the LPI floor so recovered errors carry
        # the same systematic term the real photometry does, otherwise the
        # reported limit is deeper than a real source could reach.
        input_yaml["_lpi_extra_flux_err_for_limits"] = (
            float(lpi_extra_flux_err) if np.isfinite(lpi_extra_flux_err) else np.nan
        )

        # Optional uniform DC lift in the local subtract box (see `background:` YAML).
        # We also reuse the *same* local-fit cutout for target AP, target PSF,
        # and injected limiting magnitude so these measurements are consistent.
        local_cutout_nonneg_lift = 0.0
        local_cutout_box = None
        if input_yaml["photometry"].get("remove_local_surface", 3):
            # DC lift disabled: adding a uniform offset to difference image
            # pixels inflates the Poisson term in calc_total_error (abs(image*gain)),
            # overestimating noise and underestimating SNR.  Flux is unbiased
            # because AP/PSF annulus subtraction cancels the constant, but the
            # error model is corrupted.  Keep pixels at their true near-zero values.
            try:
                if "background" not in input_yaml or input_yaml["background"] is None:
                    input_yaml["background"] = {}
                input_yaml["background"]["local_nonnegative_target_offset"] = False
            except Exception as _e:
                logging.debug(
                    "Could not set local_nonnegative_target_offset on the "
                    "background config: %s",
                    _e,
                )
            bg_remover = BackgroundSubtractor(input_yaml)
            # Reuse the diff-image RMS map already corrected by VSCALE and
            # the kernel-noise factor; recomputing it here runs a full-image
            # source-mask + Background2D pass that costs ~20 s on 3 MP frames.
            _pre_rms = (
                background_rms
                if isinstance(background_rms, np.ndarray)
                and np.shape(background_rms) == np.shape(image)
                else None
            )
            # Use a slightly larger exclusion radius around the target so that
            # extended host light is not pulled into the local background model.
            image, bkg_map, background_rms, nn_meta = bg_remover.remove_local_surface(
                image,
                x0=bg_target_x_pix,
                y0=bg_target_y_pix,
                box_half_size=int(25 * ImageFWHM),
                fwhm_pixels=ImageFWHM,
                exclude_inner_radius=2.0 * ImageFWHM,
                precomputed_rms=_pre_rms,
            )
            try:
                local_cutout_nonneg_lift = float(nn_meta.get("lift", 0.0) or 0.0)
                local_cutout_box = nn_meta.get("box")
            except Exception as _e:
                logging.debug(
                    "Could not read nonneg-lift metadata; assuming no "
                    "lift: %s",
                    _e,
                )
                local_cutout_nonneg_lift = 0.0
                local_cutout_box = None
        # remove_local_surface signature:
        # image, x0, y0, box_half_size=100, fwhm_pixels=None,
        # exclude_inner_radius=8, dilate_factor=2.0

        # -------------------------------------------------------------------------
        # Additional targets: compute pixel coordinates for simultaneous fitting
        # -------------------------------------------------------------------------
        # _additional_targets_in_image: list of dicts with keys
        #   name, ra, dec, x_pix, y_pix, in_image (bool)
        # Targets outside the image frame are kept (with in_image=False) so a
        # NaN row can be written to their output CSV, but they are excluded
        # from the simultaneous PSF fit.
        _additional_targets_in_image = []
        _additional_targets_for_fit = []  # only those inside the image
        _has_additional_targets = False
        try:
            _at_resolved = input_yaml.get("_additional_targets_resolved") or []
            if _at_resolved:
                _has_additional_targets = True
                for _at in _at_resolved:
                    _at_name = str(_at.get("name", "AdditionalTarget"))
                    _at_ra = float(_at["ra"])
                    _at_dec = float(_at["dec"])
                    try:
                        _at_x, _at_y = imageWCS.all_world2pix(
                            _at_ra, _at_dec, wcs_origin
                        )
                    except Exception as _e:
                        logging.debug(
                            "WCS transform failed for additional target at "
                            "(%.6f, %.6f): %s",
                            _at_ra,
                            _at_dec,
                            _e,
                        )
                        _at_x, _at_y = np.nan, np.nan
                    _in_img = (
                        np.isfinite(_at_x)
                        and np.isfinite(_at_y)
                        and 0 <= _at_x < image.shape[1]
                        and 0 <= _at_y < image.shape[0]
                    )
                    _entry = {
                        "name": _at_name,
                        "ra": _at_ra,
                        "dec": _at_dec,
                        "x_pix": float(_at_x),
                        "y_pix": float(_at_y),
                        "in_image": bool(_in_img),
                    }
                    _additional_targets_in_image.append(_entry)
                    if _in_img:
                        _additional_targets_for_fit.append(_entry)
                    else:
                        logging.info(
                            "Additional target '%s' is outside image bounds "
                            "(pix %.1f, %.1f); will write NaN output only.",
                            _at_name,
                            float(_at_x),
                            float(_at_y),
                        )
                if _additional_targets_for_fit:
                    logging.info(
                        "Additional targets for simultaneous PSF fit: %s",
                        ", ".join(t["name"] for t in _additional_targets_for_fit),
                    )
        except Exception as _at_exc:
            logging.warning(
                "Additional-target pixel-coordinate computation failed: %s", _at_exc
            )
            _has_additional_targets = False

        # Residual aperture correction for difference-image AP photometry.
        # The CoG correction was measured on the science image at the science
        # aperture radius (stored in aperture_correction_radius), but the
        # ZOGY / ForceConv=SCI branches rescaled photometry.aperture_radius to
        # the diff PSF.  AP photometry on the difference image then encloses a
        # different PSF fraction than the science aperture that ZP_AP was
        # fitted on, so inst_AP + ZP_AP lands off the total-flux scale by the
        # fraction ratio.  Measure the enclosed fraction of the delivered
        # diff-PSF model at the rescaled radius and store the signed residual
        # (ac_diff - ac_sci) for every AP inst->calibrated conversion below.
        input_yaml["aperture_correction_diff_resid"] = 0.0
        input_yaml["aperture_correction_diff_resid_err"] = 0.0
        if PreformSubtraction:
            try:
                _sci_apr = float(input_yaml.get("aperture_correction_radius", np.nan))
                _dif_apr = float(
                    (input_yaml.get("photometry") or {}).get("aperture_radius", np.nan)
                )
                _ap_corr_sci = float(input_yaml.get("aperture_correction", np.nan))
                if (
                    np.isfinite(_sci_apr)
                    and np.isfinite(_dif_apr)
                    and abs(_dif_apr - _sci_apr) > 0.05
                    and np.isfinite(_ap_corr_sci)
                ):
                    _resid_model = epsf_model
                    if _resid_model is None:
                        # Aperture-only runs carry no delivered PSF model;
                        # the analytic composite-Moffat at the diff FWHM
                        # (input_yaml["fwhm"] was updated to it) is the same
                        # shape the PSF fallback would have built.
                        try:
                            from ..photometry.psf import _analytic_psf_stamp

                            _an_fwhm = max(1.0, float(input_yaml["fwhm"]))
                            _resid_model, _ = _analytic_psf_stamp(
                                _an_fwhm,
                                1,
                                int(2 * np.ceil(6.0 * _an_fwhm) + 1),
                                max(
                                    1.1,
                                    float(phot_cfg.get("psf_init_moffat_beta", 4.765)),
                                ),
                                stars=None,
                                phot_cfg=phot_cfg,
                            )
                        except Exception as _e:
                            logging.debug(
                                "Analytic residual-model build failed; "
                                "skipping residual subtraction: %s",
                                _e,
                            )
                            _resid_model = None
                    try:
                        _txy = imageWCS.all_world2pix(
                            float(input_yaml["target_ra"]),
                            float(input_yaml["target_dec"]),
                            wcs_origin,
                        )
                    except Exception as _e:
                        logging.debug(
                            "Target WCS transform for enclosed-fraction "
                            "diagnostic failed: %s",
                            _e,
                        )
                        _txy = None
                    _frac_d = (
                        _psf_model_enclosed_fraction(
                            _resid_model, _dif_apr, target_xy=_txy
                        )
                        if _resid_model is not None
                        else np.nan
                    )
                    if np.isfinite(_frac_d) and 0.0 < _frac_d <= 1.0:
                        _ap_corr_dif = 2.5 * np.log10(_frac_d)
                        input_yaml["aperture_correction_diff_resid"] = float(
                            _ap_corr_dif - _ap_corr_sci
                        )
                        _ap_corr_e = float(
                            input_yaml.get("aperture_correction_err", 0.0) or 0.0
                        )
                        input_yaml["aperture_correction_diff_resid_err"] = float(
                            np.hypot(
                                _ap_corr_e if np.isfinite(_ap_corr_e) else 0.0,
                                0.003,
                            )
                        )
                        logging.info(
                            "Diff-aperture residual correction: %.3f +/- %.3f "
                            "mag (diff PSF enclosed fraction %.4f at %.1f px "
                            "vs science CoG correction %.3f mag at %.1f px).",
                            input_yaml["aperture_correction_diff_resid"],
                            input_yaml["aperture_correction_diff_resid_err"],
                            _frac_d,
                            _dif_apr,
                            _ap_corr_sci,
                            _sci_apr,
                        )
                    else:
                        logging.info(
                            "Diff aperture radius rescaled %.1f -> %.1f px but "
                            "no usable PSF model for the residual aperture "
                            "correction; AP photometry keeps the science "
                            "aperture scale.",
                            _sci_apr,
                            _dif_apr,
                        )
            except Exception as _apres_e:
                logging.debug("Diff-aperture residual correction failed: %s", _apres_e)

        # -------------------------------------------------------------------------
        # Build a shared target cutout for AP / PSF / limiting magnitude
        # -------------------------------------------------------------------------
        target_cutout = None
        target_cutout_rms = None
        target_cutout_mask = None
        target_cutout_srcmask = None
        cutout_x0 = 0
        cutout_y0 = 0
        cutout_target_x = float(bg_target_x_pix)
        cutout_target_y = float(bg_target_y_pix)
        # Target-mask diagnostics surfaced in the output CSV.  Bound here so
        # the output section stays valid if the source-mask merge below is
        # skipped (no defects mask, cutout discarded, or early failure).
        _target_phot_flags = []
        _target_mask_frac = np.nan
        _target_annulus_mask_frac = np.nan

        # defects_mask already unions detected sources (host galaxy,
        # neighbours) with hardware defects; fold in the post-pass
        # hardware mask too so CR unions are not lost.
        _full_src_defects = None
        if defects_mask is not None and np.ndim(defects_mask) == 2:
            _full_src_defects = np.asarray(defects_mask, dtype=bool)
            if (
                hardware_defects_mask is not None
                and np.ndim(hardware_defects_mask) == 2
                and hardware_defects_mask.shape == _full_src_defects.shape
            ):
                _full_src_defects |= np.asarray(hardware_defects_mask, dtype=bool)

        # Limits is instantiated here only for its get_cutout method.
        from ..analysis.limits import Limits

        getDetectionLimits = Limits(input_yaml=input_yaml, catalog=CatalogSources)

        try:
            # get_cutout so the target cutout matches the limiting-magnitude
            # test geometry.
            cutout_result = getDetectionLimits.get_cutout(image=image)
            if cutout_result is not None:
                target_cutout, cutout_cx, cutout_cy = cutout_result
                # cutout_cx/cy are the target's cutout-local position; the
                # origin offset is needed to map fitted positions back to
                # full-image pixels.
                cutout_x0 = float(bg_target_x_pix) - float(cutout_cx)
                cutout_y0 = float(bg_target_y_pix) - float(cutout_cy)
                # RMS cutout must share the science cutout geometry.
                if background_rms is not None and np.ndim(background_rms) == 2:
                    rms_result = getDetectionLimits.get_cutout(image=background_rms)
                    if rms_result is not None:
                        target_cutout_rms, _, _ = rms_result
                        target_cutout_rms = np.abs(
                            np.asarray(target_cutout_rms, dtype=float)
                        )
                # Same for the hardware defects mask.
                if (
                    hardware_defects_mask is not None
                    and np.ndim(hardware_defects_mask) == 2
                ):
                    mask_result = getDetectionLimits.get_cutout(
                        image=hardware_defects_mask
                    )
                    if mask_result is not None:
                        target_cutout_mask, _, _ = mask_result
                        target_cutout_mask = np.asarray(target_cutout_mask, dtype=bool)
                if _full_src_defects is not None:
                    smask_result = getDetectionLimits.get_cutout(
                        image=_full_src_defects
                    )
                    if smask_result is not None:
                        target_cutout_srcmask, _, _ = smask_result
                        target_cutout_srcmask = np.asarray(
                            target_cutout_srcmask, dtype=bool
                        )
                # Target position in cutout-local coordinates, as returned by
                # Cutout2D.position_cutout.  Do NOT assume the geometric centre
                # of the array: near image edges the cutout is partial and the
                # target sits offset from shape/2.
                cutout_target_x = float(cutout_cx)
                cutout_target_y = float(cutout_cy)
        except Exception as e:
            logging.warning(
                "get_cutout failed for target cutout: %s, falling back to direct slicing",
                e,
            )
            target_cutout = None
            target_cutout_rms = None
            target_cutout_mask = None
            target_cutout_srcmask = None

        # Fallback to direct slicing if get_cutout failed
        if target_cutout is None and local_cutout_box is not None:
            try:
                y0b, y1b, x0b, x1b = [int(v) for v in local_cutout_box]
                cutout_y0, cutout_x0 = int(y0b), int(x0b)
                target_cutout = np.asarray(image[y0b:y1b, x0b:x1b], dtype=np.float64)
                # Background RMS cutout (if available) so error models match.
                if background_rms is not None and np.ndim(background_rms) == 2:
                    target_cutout_rms = np.asarray(
                        background_rms[y0b:y1b, x0b:x1b], dtype=np.float64
                    )
                # Hardware defects mask cutout (if available)
                if (
                    hardware_defects_mask is not None
                    and np.ndim(hardware_defects_mask) == 2
                ):
                    target_cutout_mask = np.asarray(
                        hardware_defects_mask[y0b:y1b, x0b:x1b], dtype=bool
                    )
                if _full_src_defects is not None:
                    target_cutout_srcmask = np.asarray(
                        _full_src_defects[y0b:y1b, x0b:x1b], dtype=bool
                    )
                cutout_target_x = float(bg_target_x_pix) - float(x0b)
                cutout_target_y = float(bg_target_y_pix) - float(y0b)
            except Exception as _e:
                logging.debug(
                    "Target cutout extraction for background infill "
                    "failed; skipping: %s",
                    _e,
                )
                target_cutout = None
                target_cutout_rms = None
                target_cutout_mask = None
                target_cutout_srcmask = None

        # If a DC lift was applied (only when explicitly enabled via YAML), log it.
        # By default the lift is disabled because it inflates the Poisson noise term
        # in calc_total_error on difference images.
        if (
            target_cutout is not None
            and np.isfinite(local_cutout_nonneg_lift)
            and float(local_cutout_nonneg_lift) != 0.0
        ):
            logging.warning(
                "Target cutout: uniform DC lift %.6g is active -- this inflates the "
                "Poisson noise term in calc_total_error. Disable "
                "local_nonnegative_target_offset for unbiased error estimates.",
                float(local_cutout_nonneg_lift),
            )

        # Fallback: if local cutout wasn't built, use full image as before.
        # When additional targets are present, force the full image so that all
        # targets (which may be spread across the frame) are in the data passed
        # to the simultaneous PSF fit.
        if _has_additional_targets and target_cutout is not None:
            # Check whether every additional target for fitting falls inside
            # the cutout.  If any is outside, discard the cutout and use the
            # full image.
            _all_in_cutout = True
            for _at in _additional_targets_for_fit:
                _lx = _at["x_pix"] - cutout_x0
                _ly = _at["y_pix"] - cutout_y0
                if not (
                    0 <= _lx < target_cutout.shape[1]
                    and 0 <= _ly < target_cutout.shape[0]
                ):
                    _all_in_cutout = False
                    break
            if not _all_in_cutout:
                logging.info(
                    "Additional targets span beyond the target cutout; using full "
                    "image for simultaneous PSF fit."
                )
                target_cutout = None
                target_cutout_rms = None
                target_cutout_mask = None
                target_cutout_srcmask = None
                cutout_x0 = 0
                cutout_y0 = 0
                cutout_target_x = float(bg_target_x_pix)
                cutout_target_y = float(bg_target_y_pix)

        image_for_target = target_cutout if target_cutout is not None else image
        background_rms_for_target = (
            target_cutout_rms if target_cutout_rms is not None else background_rms
        )
        mask_for_target = (
            target_cutout_mask
            if target_cutout_mask is not None
            else hardware_defects_mask
        )
        # The image cutout can succeed while the mask or RMS cutout fails
        # (different get_cutout outcome), leaving image/mask/rms on mixed
        # grids; Aperture.measure raises on the shape mismatch rather than
        # degrading.  Reset to the full frame so all three share one grid.
        if (
            mask_for_target is not None
            and np.shape(mask_for_target) != np.shape(image_for_target)
        ) or (
            background_rms_for_target is not None
            and np.ndim(background_rms_for_target) == 2
            and np.shape(background_rms_for_target) != np.shape(image_for_target)
        ):
            logging.warning(
                "Target cutout/mask/RMS geometry mismatch "
                "(image %s, mask %s, rms %s); falling back to "
                "full-frame target photometry.",
                np.shape(image_for_target),
                getattr(mask_for_target, "shape", None),
                getattr(background_rms_for_target, "shape", None),
            )
            target_cutout = None
            target_cutout_rms = None
            target_cutout_mask = None
            target_cutout_srcmask = None
            image_for_target = image
            background_rms_for_target = background_rms
            mask_for_target = hardware_defects_mask
            cutout_x0 = 0
            cutout_y0 = 0
            cutout_target_x = float(bg_target_x_pix)
            cutout_target_y = float(bg_target_y_pix)

        # Scorr-variance photometry weights (subtraction epochs only).
        # The delivered diff carries a propagated per-pixel variance V_D
        # (the Scorr denominator): measured blank-sky noise + both inputs'
        # source Poisson through the matching kernel + the misregistration
        # gradient term.  background_rms only models the noise floor, so
        # pixels sitting on reference light or gradients are overweighted
        # and formal flux errors come out small.  photometric_bkg_error
        # removes the positive-flux term calc_total_error re-adds, leaving
        # the fitters' effective per-pixel sigma at sqrt(V_D).  Fallback to
        # the background model keeps every non-subtraction/legacy path
        # unchanged.
        phot_rms_for_target = background_rms_for_target
        _vd_corr = None
        if (
            PreformSubtraction
            and _diff_variance is not None
        ):
            # Corrected V_D is kept for the MF-amplitude cross-check too,
            # independent of whether it weights the fits.
            _vd_try = np.asarray(_diff_variance, dtype=float)
            if _vd_try.shape == np.shape(image):
                _vd_corr = _vd_try
                if (
                    _sfft_flux_correction_applied
                    and _sfft_flux_correction is not None
                ):
                    _vd_corr = _vd_corr * float(_sfft_flux_correction) ** 2
        if (
            PreformSubtraction
            and _vd_corr is not None
            and bool(phot_cfg.get("use_scorr_variance_weights", True))
        ):
            try:
                from ..subtraction.significance import photometric_bkg_error

                _vd = _vd_corr
                _pe_full = photometric_bkg_error(
                    _vd, image, resolve_gain_e_per_adu(None, input_yaml)
                )
                _pe_tgt = _pe_full
                if target_cutout is not None:
                    _pe_tgt = None
                    _pe_res = getDetectionLimits.get_cutout(image=_pe_full)
                    if _pe_res is not None:
                        _pe_c = np.abs(np.asarray(_pe_res[0], dtype=float))
                        if np.shape(_pe_c) == np.shape(target_cutout):
                            _pe_tgt = _pe_c
                    if _pe_tgt is None and local_cutout_box is not None:
                        # Cutout may have come from the direct-slice
                        # fallback (get_cutout geometry differs).
                        _y0v, _y1v, _x0v, _x1v = [
                            int(v) for v in local_cutout_box
                        ]
                        _pe_c = np.abs(
                            np.asarray(
                                _pe_full[_y0v:_y1v, _x0v:_x1v], dtype=float
                            )
                        )
                        if np.shape(_pe_c) == np.shape(target_cutout):
                            _pe_tgt = _pe_c
                if _pe_tgt is None or np.shape(_pe_tgt) != np.shape(
                    image_for_target
                ):
                    logging.warning(
                        "Scorr-variance photometry weights: error map %s "
                        "incompatible with target image %s; using "
                        "background_rms.",
                        np.shape(_pe_tgt)
                        if _pe_tgt is not None
                        else None,
                        np.shape(image_for_target),
                    )
                else:
                    phot_rms_for_target = _pe_tgt
                    logging.info(
                        "Photometry error model: propagated V_D "
                        "(Scorr denominator) weighting the target fits."
                    )
            except Exception as _pe_e:
                logging.warning(
                    "Scorr-variance photometry weights failed (%s); "
                    "using background_rms.",
                    _pe_e,
                )
                phot_rms_for_target = background_rms_for_target

        # Source footprints (host galaxy, neighbours) also belong in the
        # target mask: smooth residual light is not caught by the annulus
        # sigma-clip and would bias both the aperture background and the
        # PSF local background.  The measured positions are kept unmasked
        # below so the aperture/fit region itself stays usable.
        _ap_rad_eff = float(
            input_yaml.get("photometry", {}).get("aperture_radius", ImageFWHM)
        )
        # Stay inside the annulus inner edge (ap + ~0.5 FWHM gap):
        # unmasking galaxy pixels inside the annulus would put the
        # contamination straight back into the background estimate.
        _r_keep = min(
            max(_ap_rad_eff, float(ImageFWHM)),
            _ap_rad_eff + 0.5 * float(ImageFWHM),
        )
        # Local-background annulus radii, matching the recipe used by both
        # aperture.measure and the target PSF fit (inner edge = aperture +
        # gap*FWHM, outer = inner + width*FWHM).  Used to size the
        # measurement region the detected-source mask must not cannibalise
        # and for the mask-fraction diagnostics written to the output CSV.
        try:
            _fwhm_ann = float(input_yaml.get("fwhm", ImageFWHM))
        except (TypeError, ValueError):
            _fwhm_ann = np.nan
        if not np.isfinite(_fwhm_ann) or _fwhm_ann <= 0:
            _fwhm_ann = _ap_rad_eff
        _crowded_ann = bool(
            (input_yaml.get("photometry") or {}).get("crowded_field", False)
        )
        _ann_gap = float(
            (input_yaml.get("photometry") or {}).get(
                "annulus_gap_fwhm", 0.5 if _crowded_ann else 0.75
            )
        )
        _ann_wid = float(
            (input_yaml.get("photometry") or {}).get(
                "annulus_width_fwhm", 1.5 if _crowded_ann else 2.0
            )
        )
        _ann_in = float(np.ceil(_ap_rad_eff + _ann_gap * _fwhm_ann))
        _ann_out = float(np.ceil(_ann_in + _ann_wid * _fwhm_ann))
        # Mirror the worker's annulus minimum-pixel widening (aperture.py
        # annulus_min_pixels check) so the unusable-fraction triggers below
        # test the same ring the measurement actually uses; on undersampled
        # frames the worker widens past the configured width.
        _ann_min_pix = int(
            (input_yaml.get("photometry") or {}).get("annulus_min_pixels", 20)
        )
        if int(np.floor(np.pi * (_ann_out**2 - _ann_in**2))) < _ann_min_pix:
            _ann_out = float(np.ceil(np.sqrt(_ann_in**2 + _ann_min_pix / np.pi) + 1))
        # _r_fit approximates the PSF fit-window radius (the target fit box
        # grows to ~3-6 FWHM across, half-width ~1.5-3 FWHM) so the target's
        # own wings are never masked inside the fitted region.  _r_self is
        # the small disk used to identify the detected-source component the
        # target itself sits on.
        _r_fit = max(_ann_in, 3.0 * _fwhm_ann)
        _r_meas = max(_ann_out, _r_fit)
        _r_self = min(_r_keep, max(1.5, 0.5 * _fwhm_ann))
        _srcmask_for_target = (
            target_cutout_srcmask
            if target_cutout is not None and target_cutout_srcmask is not None
            else _full_src_defects
        )

        # =============================================================================
        # Targeted Photometry
        # =============================================================================

        #  Log Start of Targeted Photometry
        begin_stage(
            f"Target photometry: {input_yaml.get('target_name_display', input_yaml['target_name'])}"
        )

        # Sets the detection limit used for target detection decisions elsewhere
        # (this is distinct from limiting-magnitude recovery gating below).
        detection_limit = input_yaml["photometry"].get("detection_limit", 3)

        # Run target AP/PSF on the shared cutout when available.
        # We'll shift fitted positions back to full-image pixels afterwards.
        # Row 0 is always the primary target.  When additional targets are
        # configured and inside the image, append one row per additional target
        # so the PSF fit handles blending simultaneously.
        _tp_x = [cutout_target_x if target_cutout is not None else target_x_pix]
        _tp_y = [cutout_target_y if target_cutout is not None else target_y_pix]
        _tp_is_additional = [False]
        _tp_additional_name = [None]
        for _at in _additional_targets_for_fit:
            if target_cutout is not None:
                _atx = _at["x_pix"] - cutout_x0
                _aty = _at["y_pix"] - cutout_y0
            else:
                _atx = _at["x_pix"]
                _aty = _at["y_pix"]
            _tp_x.append(float(_atx))
            _tp_y.append(float(_aty))
            _tp_is_additional.append(True)
            _tp_additional_name.append(_at["name"])
        TargetPosition = pd.DataFrame(
            {
                "x_pix": _tp_x,
                "y_pix": _tp_y,
                "_is_additional_target": _tp_is_additional,
                "_additional_target_name": _tp_additional_name,
            }
        )
        logging.info(
            f"Transient's expected location: x = {target_x_pix:.3f} pixels, y = {target_y_pix:.3f} pixels"
        )
        if _additional_targets_for_fit:
            logging.info(
                "Simultaneous fit with %d additional target(s): %s",
                len(_additional_targets_for_fit),
                ", ".join(t["name"] for t in _additional_targets_for_fit),
            )

        if _srcmask_for_target is not None:
            _src = np.asarray(_srcmask_for_target, dtype=bool)
            _hw = (
                np.asarray(mask_for_target, dtype=bool)
                if mask_for_target is not None
                else np.zeros(_src.shape, dtype=bool)
            )
            if _src.shape == _hw.shape:
                _merged, _tflags = _merge_target_source_mask(
                    _hw,
                    _src,
                    zip(TargetPosition["x_pix"], TargetPosition["y_pix"]),
                    r_keep=_r_keep,
                    r_self=_r_self,
                    r_fit=_r_fit,
                    ann_in=_ann_in,
                    ann_out=_ann_out,
                    r_meas=_r_meas,
                    image=image_for_target,
                )
                _target_phot_flags.extend(_tflags)
                mask_for_target = _merged

        # ---------------------------------------------------------------------
        # Optional GALFIT host model (host_model.enabled): fit Sersic
        # component(s) to the host on the target cutout and photometer the
        # residual.  The galfit mask keeps the host region open (large disk
        # around the target) while all other detected sources and hardware
        # defects stay masked; the target's own disk is masked too unless a
        # PSF component is fitted for it.
        # ---------------------------------------------------------------------
        _host_cfg = input_yaml.get("host_model") or {}
        if bool(_host_cfg.get("enabled", False)):
            try:
                from ..photometry.galfit_host import find_galfit, fit_host_model

                if find_galfit(_host_cfg) is None:
                    logging.warning(
                        "host_model.enabled is set but no galfit executable "
                        "was found (PATH or host_model.galfit_path); "
                        "proceeding without host subtraction."
                    )
                else:
                    _fwhm_h = float(ImageFWHM)
                    _fit_r = float(_host_cfg.get("fit_radius_fwhm", 10.0)) * _fwhm_h
                    # Fit on a box of radius fit_radius_fwhm*FWHM around the
                    # target in full-image coordinates.  The pipeline target
                    # cutout is much smaller; a galaxy clipped by the cutout
                    # edge cannot be modelled (component centres pin at the
                    # frame edge and the residual stays structured).
                    _Hf, _Wf = image.shape
                    _bx0 = max(0, int(np.floor(bg_target_x_pix - _fit_r)))
                    _bx1 = min(_Wf, int(np.ceil(bg_target_x_pix + _fit_r)) + 1)
                    _by0 = max(0, int(np.floor(bg_target_y_pix - _fit_r)))
                    _by1 = min(_Hf, int(np.ceil(bg_target_y_pix + _fit_r)) + 1)
                    _sci_box = np.asarray(image[_by0:_by1, _bx0:_bx1], dtype=float)
                    _rms_box = (
                        np.asarray(background_rms[_by0:_by1, _bx0:_bx1], dtype=float)
                        if background_rms is not None
                        and np.ndim(background_rms) == 2
                        and background_rms.shape == image.shape
                        else None
                    )
                    # All target positions in box coordinates (primary
                    # target plus any additional targets inside the box).
                    _tgt_box = [
                        (float(bg_target_x_pix - _bx0), float(bg_target_y_pix - _by0))
                    ]
                    for _at in _additional_targets_for_fit:
                        _atxb = float(_at["x_pix"] - _bx0)
                        _atyb = float(_at["y_pix"] - _by0)
                        if 0 <= _atxb < (_bx1 - _bx0) and 0 <= _atyb < (_by1 - _by0):
                            _tgt_box.append((_atxb, _atyb))
                    _gm = None
                    _seed_mask = None
                    if (
                        _full_src_defects is not None
                        and _full_src_defects.shape == image.shape
                    ):
                        _hw_g = (
                            np.asarray(
                                hardware_defects_mask[_by0:_by1, _bx0:_bx1],
                                dtype=bool,
                            )
                            if hardware_defects_mask is not None
                            and np.ndim(hardware_defects_mask) == 2
                            and hardware_defects_mask.shape == image.shape
                            else np.zeros(_sci_box.shape, dtype=bool)
                        )
                        # Source-only layer: defects_mask unions hardware,
                        # source and CR pixels, so drop the hardware part.
                        _src_g = _full_src_defects[_by0:_by1, _bx0:_bx1] & ~_hw_g
                        _yy_g, _xx_g = np.indices(_sci_box.shape)
                        _gm = _hw_g | _src_g
                        _host_disk = np.zeros(_sci_box.shape, dtype=bool)
                        for _mx, _my in _tgt_box:
                            _host_disk |= (_xx_g - _mx) ** 2 + (
                                _yy_g - _my
                            ) ** 2 <= _fit_r**2
                        # Reopen only the detected-source component(s)
                        # near the target: that is the host.  Every other
                        # source stays masked so it cannot drag the
                        # Sersic model.
                        _near_r = max(
                            2.0 * _fwhm_h,
                            float(_host_cfg.get("seed_exclude_target_fwhm", 1.5))
                            * _fwhm_h,
                        )
                        _reopen = np.zeros(_sci_box.shape, dtype=bool)
                        _cand = _src_g & _host_disk & ~_hw_g
                        if np.any(_cand):
                            from scipy.ndimage import label as _ndi_label

                            _lab, _nl = _ndi_label(
                                _cand, structure=np.ones((3, 3), int)
                            )
                            _d2 = np.full(_nl + 1, np.inf)
                            for _mx, _my in _tgt_box:
                                for _li in range(1, _nl + 1):
                                    _cl = _lab == _li
                                    _d = np.min(
                                        (_xx_g[_cl] - _mx) ** 2
                                        + (_yy_g[_cl] - _my) ** 2
                                    )
                                    _d2[_li] = min(_d2[_li], _d)
                            _keep_lab = np.where(_d2 <= _near_r**2)[0]
                            if _keep_lab.size == 0:
                                _keep_lab = np.array([int(np.argmin(_d2[1:]) + 1)])
                            _reopen = np.isin(_lab, _keep_lab)
                        if np.any(_reopen):
                            # Source detection can merge the whole field
                            # into one giant footprint; cap the reopened
                            # region to the host's local extent around the
                            # target, or the fit chases a bright core many
                            # FWHM away and subtracts nothing locally.
                            _loc_r = max(4.0 * _fwhm_h, _near_r)
                            _loc_disk = np.zeros(_sci_box.shape, dtype=bool)
                            for _mx, _my in _tgt_box:
                                _loc_disk |= (_xx_g - _mx) ** 2 + (
                                    _yy_g - _my
                                ) ** 2 <= _loc_r**2
                            _reopen &= _loc_disk
                            # Unmask only the host footprint dilated by a
                            # few FWHM (plus target disk masking below).
                            # A large mostly-empty box lets a Sersic drift
                            # onto sky gradients and the fit runs away.
                            from scipy.ndimage import (
                                binary_dilation as _ndilate,
                            )

                            _fit_reg = _ndilate(
                                _reopen,
                                iterations=int(np.ceil(3.0 * _fwhm_h)),
                            )
                            _gm = ~(_fit_reg & ~_hw_g)
                        else:
                            # Nothing detected near the target to model.
                            _gm = None
                        # Seed positions should come from the reopened
                        # host pixels, not an arbitrary bright pixel.
                        _seed_mask = (_reopen & ~_hw_g).copy()
                        if _gm is not None and not bool(
                            _host_cfg.get("fit_point_source", False)
                        ):
                            # Keep target flux out of the host fit; a real
                            # point source inside the host disk would
                            # otherwise be absorbed into the Sersic model.
                            for _mx, _my in _tgt_box:
                                _t_disk = (_xx_g - _mx) ** 2 + (
                                    _yy_g - _my
                                ) ** 2 <= _r_keep**2
                                _gm[_t_disk] = True
                                _seed_mask[_t_disk] = False
                    _hm_workdir = os.path.join(os.path.dirname(fpath), "galfit_host")
                    _zp_h = 22.5
                    try:
                        if np.isfinite(float(zeropoint)):
                            _zp_h = float(zeropoint)
                    except Exception as _e:
                        logging.debug(
                            "Could not parse zeropoint for GALFIT host "
                            "model; using %.1f: %s",
                            _zp_h,
                            _e,
                        )
                    try:
                        _pixel_scale_h = float(pixel_scale)
                        if not np.isfinite(_pixel_scale_h) or _pixel_scale_h <= 0:
                            _pixel_scale_h = 1.0
                    except Exception as _e:
                        logging.debug(
                            "Could not parse pixel scale for GALFIT host "
                            "model; using 1.0 arcsec/px: %s",
                            _e,
                        )
                        _pixel_scale_h = 1.0
                    if _gm is None:
                        # No detected host component near the target:
                        # nothing to subtract, so skip the fit.
                        _hm = {"success": False, "error": "no host detected"}
                        logging.info(
                            "GALFIT host stage skipped: no detected source "
                            "component near the target inside the fit box."
                        )
                    else:
                        _hm = fit_host_model(
                            _sci_box,
                            _rms_box,
                            _gm,
                            seed_mask=_seed_mask,
                            target_xy=_tgt_box[0],
                            fwhm=_fwhm_h,
                            pixel_scale=_pixel_scale_h,
                            zeropoint=_zp_h,
                            cfg=_host_cfg,
                            workdir=_hm_workdir,
                            epsf_model=None,
                            logger=logging.getLogger(__name__.rsplit(".", 1)[-1]),
                        )
                    if _hm.get("success"):
                        # A converged galfit exit is not proof of a sane
                        # model: reject components that ran away (centre
                        # outside the box, absurd size or magnitude) and
                        # keep the unsubtracted data instead.
                        _bxw = max(_sci_box.shape)
                        for _c in _hm["fit_info"].get("components", []):
                            if _c["type"] not in (
                                "sersic",
                                "expdisk",
                                "gaussian",
                                "moffat",
                            ):
                                continue
                            try:
                                _v = [float(q) for q in _c["values"]]
                            except (TypeError, ValueError):
                                _v = []
                            if len(_v) < 4:
                                continue
                            _bad_comp = (
                                not (-0.5 * _bxw < _v[0] < 1.5 * _bxw)
                                or not (-0.5 * _bxw < _v[1] < 1.5 * _bxw)
                                or not (0.0 < _v[3] < 2.0 * _bxw)
                                or not np.isfinite(_v[2])
                                or _v[2] > 40.0
                            )
                            if _bad_comp:
                                _hm["success"] = False
                                _hm["error"] = "fitted component outside sane bounds"
                                break
                    if _hm.get("success"):
                        # Slice the fitted residual/model from the galfit
                        # box back into the pipeline cutout coordinates;
                        # pixels outside the overlap keep their values.
                        _th, _tw = image_for_target.shape
                        _cx0 = int(round(cutout_x0 - _bx0))
                        _cy0 = int(round(cutout_y0 - _by0))
                        _sx0 = max(0, _cx0)
                        _sy0 = max(0, _cy0)
                        _sx1 = min(_sci_box.shape[1], _cx0 + _tw)
                        _sy1 = min(_sci_box.shape[0], _cy0 + _th)
                        _resid_cut = np.array(image_for_target, dtype=np.float64)
                        _model_cut = np.full((_th, _tw), np.nan)
                        if _sx1 > _sx0 and _sy1 > _sy0:
                            _dh = _sy1 - _sy0
                            _dw = _sx1 - _sx0
                            _dy0 = _sy0 - _cy0
                            _dx0 = _sx0 - _cx0
                            _resid_cut[_dy0 : _dy0 + _dh, _dx0 : _dx0 + _dw] = _hm[
                                "residual"
                            ][_sy0:_sy1, _sx0:_sx1]
                            _model_cut[_dy0 : _dy0 + _dh, _dx0 : _dx0 + _dw] = _hm[
                                "model"
                            ][_sy0:_sy1, _sx0:_sx1]
                        image_for_target = _resid_cut
                        # The host light is subtracted now: unmask the
                        # model-supported host footprint so residual pixels
                        # feed the annulus/fit, but keep every other detected
                        # source masked.
                        if _srcmask_for_target is not None:
                            _sky_h = _hm.get("fit_info", {}).get("sky", np.nan)
                            _model_host = _model_cut - (
                                float(_sky_h)
                                if np.isfinite(_sky_h)
                                else np.nanmedian(_model_cut)
                            )
                            _peak_h = np.nanmax(_model_host)
                            _rms_h = (
                                float(np.nanmedian(background_rms_for_target))
                                if background_rms_for_target is not None
                                else np.nan
                            )
                            _hthr = (
                                max(3.0 * _rms_h, 0.02 * _peak_h)
                                if np.isfinite(_rms_h) and _rms_h > 0
                                else 0.02 * _peak_h
                            )
                            _host_support = (
                                np.asarray(_srcmask_for_target, dtype=bool)
                                & np.isfinite(_model_host)
                                & (_model_host > _hthr)
                            )
                            _m2 = (
                                np.asarray(mask_for_target, dtype=bool)
                                if mask_for_target is not None
                                else np.zeros(_host_support.shape, dtype=bool)
                            )
                            _m2[_host_support] = False
                            _yy_c, _xx_c = np.indices(_m2.shape)
                            for _mx, _my in zip(
                                TargetPosition["x_pix"], TargetPosition["y_pix"]
                            ):
                                _disk2 = (_xx_c - _mx) ** 2 + (
                                    _yy_c - _my
                                ) ** 2 <= _r_keep**2
                                _m2[_disk2] = False
                            mask_for_target = _m2
                        logging.info(
                            "GALFIT host model subtracted from target cutout "
                            "(chi2nu=%s; products in %s).",
                            (
                                f"{_hm['fit_info'].get('chi2nu', np.nan):.3f}"
                                if np.isfinite(
                                    _hm.get("fit_info", {}).get("chi2nu", np.nan)
                                )
                                else "n/a"
                            ),
                            _hm_workdir,
                        )
                        if _hm.get("fit_info", {}).get("starred_params"):
                            logging.warning(
                                "GALFIT host fit has parameters pinned at "
                                "their bounds (*...* in fit.log); inspect "
                                "%s before trusting the subtraction.",
                                _hm_workdir,
                            )
                    else:
                        logging.warning(
                            "GALFIT host model unavailable (%s); using "
                            "unsubtracted cutout.",
                            _hm.get("error", "unknown"),
                        )
            except Exception as _hm_exc:
                logging.warning(
                    "GALFIT host modelling failed (%s); using unsubtracted cutout.",
                    _hm_exc,
                )

        # ---------------------------------------------------------------------
        # Target-region mask diagnostics.  Fraction of each measured
        # position's measurement region (out to ``_r_meas``, covering the
        # aperture, the PSF fit window and the background annulus) and of the
        # annulus ring itself that is unusable - masked by the delivered
        # target mask or non-finite in the data.  Written to the output CSV
        # so a target photometered through a mostly-masked region is not
        # mistaken for a clean non-detection.
        # ---------------------------------------------------------------------
        if (
            mask_for_target is not None
            and np.ndim(mask_for_target) == 2
            and np.shape(mask_for_target) == np.shape(image_for_target)
            and {"x_pix", "y_pix"}.issubset(TargetPosition.columns)
        ):
            try:
                _unusable_t = np.asarray(mask_for_target, dtype=bool) | ~np.isfinite(
                    image_for_target
                )
                # Annulus validity matches the aperture worker: finite,
                # unmasked and non-zero (zero marks SWarp padding there).
                _ann_bad_t = _unusable_t | (np.asarray(image_for_target) == 0.0)
                _yy_d, _xx_d = np.ogrid[: _unusable_t.shape[0], : _unusable_t.shape[1]]
                _frac_ann_l = []
                _frac_meas_l = []
                # Row 0 only: the output row describes the primary target, so
                # an additional target's masked region must not flag it.
                _mx = float(TargetPosition["x_pix"].iloc[0])
                _my = float(TargetPosition["y_pix"].iloc[0])
                _d2 = (_xx_d - _mx) ** 2 + (_yy_d - _my) ** 2
                _ann = (_d2 >= _ann_in**2) & (_d2 < _ann_out**2)
                _meas = _d2 <= _r_meas**2
                if np.any(_ann):
                    _frac_ann_l.append(
                        float(np.count_nonzero(_ann_bad_t & _ann))
                        / np.count_nonzero(_ann)
                    )
                if np.any(_meas):
                    _frac_meas_l.append(
                        float(np.count_nonzero(_unusable_t & _meas))
                        / np.count_nonzero(_meas)
                    )
                if _frac_ann_l:
                    _target_annulus_mask_frac = max(_frac_ann_l)
                if _frac_meas_l:
                    _target_mask_frac = max(_frac_meas_l)
                if np.isfinite(_target_mask_frac) and _target_mask_frac > 0.9:
                    _target_phot_flags.append("target_mask_gt90")
                    logging.warning(
                        "Target mask: %.0f%% of the measurement region "
                        "(r<%.0f px) is masked or non-finite; target "
                        "photometry this epoch is unreliable "
                        "(flagged in output).",
                        100.0 * _target_mask_frac,
                        _r_meas,
                    )
                if (
                    np.isfinite(_target_annulus_mask_frac)
                    and _target_annulus_mask_frac > 0.5
                ):
                    _target_phot_flags.append("target_annulus_mask_gt50")
                    logging.warning(
                        "Target mask: %.0f%% of the background annulus "
                        "(r=%.0f-%.0f px) is masked or non-finite; the "
                        "local background may fail or be unrepresentative "
                        "(flagged in output).",
                        100.0 * _target_annulus_mask_frac,
                        _ann_in,
                        _ann_out,
                    )
            except Exception as _tmd_exc:
                logging.warning("Target mask diagnostics failed: %s", _tmd_exc)

        # The subtraction mask-builder drops the whole dilated saturated
        # component containing a target (keeps it unmasked so the transient
        # is not erased); such epochs carry residual contamination risk that
        # the finite-pixel checks above cannot see.
        _mask_drops = input_yaml.get("subtraction_target_mask_drops") or []
        if _mask_drops and "target_on_dropped_mask_component" not in (
            _target_phot_flags or []
        ):
            _target_phot_flags.append("target_on_dropped_mask_component")
            logging.warning(
                "Target lies inside a saturated component that was left "
                "unmasked to preserve it (%d component(s)); this epoch may "
                "carry residual contamination (flagged in output).",
                len(_mask_drops),
            )

        # Target-local subtraction verdicts computed on the delivered
        # difference image (annulus residual statistics, convolved-side
        # defect proximity, Active-Mask ban verification).  The numeric
        # values live in the diff header cards; these strings flag the
        # threshold failures for the quality bitmask.
        _sub_resid_flags = (
            input_yaml.get("subtraction_target_residual_flags") or []
        )
        for _srf in _sub_resid_flags:
            if _srf not in (_target_phot_flags or []):
                _target_phot_flags.append(_srf)
        if _sub_resid_flags:
            logging.warning(
                "Subtraction-stage target flags: %s (see diff header "
                "TANN*/TCTDIST/BAN*/TGTACTPX cards).",
                "; ".join(_sub_resid_flags),
            )

        # Centroid-refinement box: ~1xFWHM, forced odd for a central pixel.
        boxsize = int(np.ceil(ImageFWHM))
        if boxsize % 2 == 0:
            boxsize += 1

        AperturePhotometry = Aperture(
            input_yaml=input_yaml,
            image=image_for_target,
        )
        # IMPORTANT: on difference images (and after our local-surface correction/bias),
        # the local sky in the annulus can legitimately be negative. The default
        # aperture path floors negative annulus medians to 0 (to protect Poisson
        # noise models), which will overestimate flux and can disagree with PSF.
        # For the target cutout photometry we want to subtract the annulus median
        # as measured (even if negative) to stay consistent with the local model.
        _old_enforce_nn = None
        try:
            _old_enforce_nn = bool(
                (input_yaml.get("photometry") or {}).get(
                    "enforce_nonnegative_local_background", False
                )
            )
            if "photometry" not in input_yaml or input_yaml["photometry"] is None:
                input_yaml["photometry"] = {}
            input_yaml["photometry"]["enforce_nonnegative_local_background"] = False
            logging.info(
                "Target AP: subtracting annulus median as measured (allowing negative local background)."
            )
            TargetPosition = AperturePhotometry.measure(
                sources=TargetPosition,
                plot=True,
                saveTarget=True,
                background_rms=phot_rms_for_target,
                n_jobs=input_yaml.get("n_jobs", 1),
                mask=mask_for_target,
            )
        finally:
            if _old_enforce_nn is not None:
                try:
                    input_yaml["photometry"]["enforce_nonnegative_local_background"] = (
                        bool(_old_enforce_nn)
                    )
                except Exception as _e:
                    logging.debug(
                        "Could not restore "
                        "enforce_nonnegative_local_background; config left "
                        "overridden: %s",
                        _e,
                    )
        if np.isfinite(lpi_extra_flux_err) and "flux_AP_err" in TargetPosition.columns:
            try:
                old = float(TargetPosition["flux_AP_err"].iloc[0])
                TargetPosition.loc[TargetPosition.index[0], "flux_AP_err"] = float(
                    np.sqrt(old**2 + float(lpi_extra_flux_err) ** 2)
                )
                # Keep SNR consistent with updated uncertainty if possible.
                if (
                    "flux_AP" in TargetPosition.columns
                    and "SNR" in TargetPosition.columns
                ):
                    f = float(TargetPosition["flux_AP"].iloc[0])
                    ferr = float(TargetPosition["flux_AP_err"].iloc[0])
                    if np.isfinite(f) and np.isfinite(ferr) and ferr > 0:
                        TargetPosition.loc[TargetPosition.index[0], "SNR"] = f / ferr
                        # Propagate the inflated flux error to the instrumental
                        # magnitude error column (dm = 1.0857/SNR) so the extra
                        # LPI term reaches the calibrated magnitude error budget
                        # assembled in errorTerms below.
                        _lpi_inst_err_col = f"inst_{input_yaml['imageFilter']}_AP_err"
                        if _lpi_inst_err_col in TargetPosition.columns:
                            # |flux|/flux_err: on difference images a
                            # negative flux still carries the inflated
                            # error - skipping it here would drop the LPI
                            # term exactly where it matters most.  But only
                            # write a finite magnitude error when the
                            # magnitude itself is finite: a negative-flux
                            # AP measurement reports inst_AP=NaN, and a
                            # finite err on a NaN magnitude is meaningless.
                            _lpi_inst_col = _lpi_inst_err_col[: -len("_err")]
                            _lpi_inst_val = (
                                float(TargetPosition[_lpi_inst_col].iloc[0])
                                if _lpi_inst_col in TargetPosition.columns
                                else np.nan
                            )
                            _lpi_snr = abs(f) / ferr
                            if _lpi_snr > 0 and np.isfinite(_lpi_inst_val):
                                TargetPosition.loc[
                                    TargetPosition.index[0], _lpi_inst_err_col
                                ] = float(2.5 / np.log(10.0) / _lpi_snr)
            except Exception as _e:
                logging.debug(
                    "LPI flux-error update failed; keeping pipeline "
                    "error: %s",
                    _e,
                )
        prelim_threshold = TargetPosition["threshold"].iloc[0]
        # Explicit forced-photometry mode: every target position is held at
        # the catalog coordinate.  The default adaptive mode only holds a
        # target when its in-window detection S/N falls below
        # fitting_xy_bounds_detect_snr.
        perform_ForcePhotometry = bool(
            (input_yaml.get("photometry", {}) or {}).get("force_photometry", False)
        )

        # np.full sized to all rows (primary + any additional targets).
        _n_tp = len(TargetPosition)
        TargetPosition["x_fit"] = np.full(_n_tp, np.nan)
        TargetPosition["y_fit"] = np.full(_n_tp, np.nan)
        TargetPosition["x_fit_err"] = np.full(_n_tp, np.nan)
        TargetPosition["y_fit_err"] = np.full(_n_tp, np.nan)

        # Use the global photometry fitting bound configured in arcseconds.
        # Conversion to pixels is handled in PSF.fit; here we log the expected
        # value when pixel_scale is available.
        fit_bound_arcsec = float(
            (input_yaml.get("photometry", {}) or {}).get("fitting_xy_bounds", 1.0)
        )
        _target_max_arcsec = (input_yaml.get("photometry", {}) or {}).get(
            "fitting_xy_bounds_target_arcsec", None
        )
        if _target_max_arcsec is not None:
            try:
                fit_bound_arcsec = min(fit_bound_arcsec, float(_target_max_arcsec))
            except (TypeError, ValueError):
                pass
        pix_scale = input_yaml.get("pixel_scale", np.nan)
        if np.isfinite(pix_scale) and float(pix_scale) > 0:
            fit_bound_pix = fit_bound_arcsec / float(pix_scale)
            logging.info(
                "Target PSF fitting bound: %.3f arcsec (%.2f px at %.3f arcsec/px)",
                fit_bound_arcsec,
                fit_bound_pix,
                float(pix_scale),
            )
        else:
            logging.info(
                "Target PSF fitting bound: %.3f arcsec (pixel_scale unavailable; "
                "PSF.fit will use robust fallback conversion).",
                fit_bound_arcsec,
            )

        # Stage 1: Create inverted image for negative PSF detection if enabled
        inverted_image = None
        phot_cfg = input_yaml.get("photometry", {}) or {}
        check_inverted = phot_cfg.get("check_inverted_image", False)
        if check_inverted:
            try:
                # Use the local background measured from aperture annulus
                # This is more accurate than global median for the target region
                if "local_bkg_raw" in TargetPosition.columns and np.isfinite(
                    TargetPosition["local_bkg_raw"].iloc[0]
                ):
                    bkg_median = float(TargetPosition["local_bkg_raw"].iloc[0])
                    logging.info(
                        "Using aperture annulus background for inversion: %.3f",
                        bkg_median,
                    )
                elif "local_bkg_used" in TargetPosition.columns and np.isfinite(
                    TargetPosition["local_bkg_used"].iloc[0]
                ):
                    bkg_median = float(TargetPosition["local_bkg_used"].iloc[0])
                    logging.info(
                        "Using aperture annulus background (used) for inversion: %.3f",
                        bkg_median,
                    )
                else:
                    # Fallback to global median if local background not available
                    if target_cutout is not None:
                        image_data = np.array(target_cutout, dtype=float, copy=True)
                    else:
                        image_data = np.array(image, dtype=float, copy=True)
                    bkg_median = float(np.nanmedian(image_data))
                    logging.info(
                        "Using global median background for inversion: %.3f", bkg_median
                    )

                # Work in electrons, matching the convention used in psf.py.
                gain = resolve_gain_e_per_adu(None, input_yaml)
                if target_cutout is not None:
                    image_data = np.array(target_cutout, dtype=float, copy=True) * gain
                else:
                    image_data = np.array(image, dtype=float, copy=True) * gain

                # Double background subtraction: subtract once to zero, again to negative, then flip
                # Formula: -(image_data - 2*bkg_e) = 2*bkg_e - image_data
                # Background stays at bkg_e level, negative dips become positive peaks
                bkg_e = bkg_median * gain
                bkg_sub = image_data - bkg_e
                bkg_sub2 = bkg_sub - bkg_e
                inv_data = -bkg_sub2  # No clipping, keep full range
                inverted_image = inv_data
                logging.info(
                    "Created inverted image for negative PSF detection (-(data - 2*bkg), no clip)."
                )
            except Exception as exc:
                logging.warning("Failed to create inverted image: %s", exc)
                inverted_image = None

        # Initialised outside the aperture-only gate so the subtraction-check
        # panel and the limits calls can reference them in either mode.
        mf_snr_map = None
        mf_map_kernel = None
        mf_map_edge = 0
        mf_map_resel_area = 1.0
        mf_map_factor = None
        mf_map_mask = None

        if not do_aperture_ONLY:
            # The target fit runs in cutout-local coordinates when a cutout
            # is in use; a GriddedPSFModel would then select the ePSF cell
            # from local (not detector) coordinates.  Pin the grid to the
            # local PSF at the target's detector position - spatial
            # variation across the small cutout is negligible.  Additional
            # targets inside the same cutout share this local PSF.
            _epsf_for_target = epsf_model
            if target_cutout is not None and epsf_model is not None:
                try:
                    from photutils.psf import GriddedPSFModel as _GPM_t

                    if isinstance(epsf_model, _GPM_t):
                        from ..photometry.psf import epsf_at_position

                        _epsf_for_target = epsf_at_position(
                            epsf_model,
                            float(bg_target_x_pix),
                            float(bg_target_y_pix),
                        )
                        logging.info(
                            "Gridded ePSF pinned to local PSF at detector "
                            "(%.1f, %.1f) for cutout-frame target fit.",
                            float(bg_target_x_pix),
                            float(bg_target_y_pix),
                        )
                except Exception as _pin_t:
                    logging.debug("Gridded ePSF pinning skipped: %s", _pin_t)
            # Empirical-FAP null sampling needs a field much wider than the
            # target cutout, so pass the full frame plus the cutout offset.
            # Exclude detected objects (and, failing that, catalog sources)
            # so blank sites do not land on real flux.
            _null_excl = None
            try:
                _src_for_null = (
                    detected_sources
                    if detected_sources is not None and len(detected_sources) > 0
                    else CatalogSources
                )
                if _src_for_null is not None and {"x_pix", "y_pix"}.issubset(
                    _src_for_null.columns
                ):
                    _null_excl = _src_for_null[["x_pix", "y_pix"]].to_numpy(dtype=float)
            except Exception as _e:
                logging.debug(
                    "Could not build exclusion positions for the null "
                    "annulus; disabling them: %s",
                    _e,
                )
                _null_excl = None

            # -----------------------------------------------------------------
            # Matched-filter significance map (backend-agnostic S_corr
            # equivalent): the working image, weighted by the propagated
            # per-pixel noise, convolved with the local difference-image PSF
            # and normalised by the matched-filter norm (Zackay & Ofek 2016
            # S_match; the Mattox+ 1996 TS evaluated as a scan).  Computed
            # once per frame for every backend; the target fit samples it
            # for mf_map_snr / mf_map_pfalse and it is written as
            # mfsig_<image>.fits.  Skipped for LUTRA, whose written diff
            # product is a reconstruction render (zero noise floor), not a
            # pixel difference - its amplitude map is already the MF
            # statistic.
            # -----------------------------------------------------------------
            mf_snr_map = None
            mf_map_kernel = None
            mf_map_edge = 0
            mf_map_resel_area = 1.0
            _phot_cfg_mf = input_yaml.get("photometry", {}) or {}
            try:
                if (
                    epsf_model is not None
                    and bool(_phot_cfg_mf.get("detection_mf_map", True))
                    and str(header.get("SUBALGO", "") or "").lower() != "lutra"
                ):
                    from ..photometry.mf_map import (
                        kernel_resel_area,
                        matched_filter_snr_map,
                    )
                    from ..photometry.psf import epsf_at_position
                    from ..subtraction.significance import _astrometric_noise_axis

                    _mf_fwhm = 0.0
                    for _hk in ("DIFFFWHM", "FWHM"):
                        try:
                            _v = float(header.get(_hk, 0.0) or 0.0)
                        except (TypeError, ValueError):
                            _v = 0.0
                        if np.isfinite(_v) and _v > 0:
                            _mf_fwhm = _v
                            break
                    if _mf_fwhm <= 0:
                        try:
                            _mf_fwhm = float(input_yaml.get("fwhm", 3.0) or 3.0)
                        except (TypeError, ValueError):
                            _mf_fwhm = 3.0
                    _kf = float(
                        _phot_cfg_mf.get("detection_mf_map_kernel_fwhm", 3.0)
                        or 3.0
                    )
                    _kh = int(np.clip(int(round(_kf * _mf_fwhm)), 3, 31))
                    _gyk, _gxk = np.mgrid[-_kh : _kh + 1, -_kh : _kh + 1]
                    _pm = epsf_at_position(
                        epsf_model,
                        float(bg_target_x_pix),
                        float(bg_target_y_pix),
                    )
                    _pk = np.asarray(
                        _pm.evaluate(_gxk, _gyk, flux=1.0, x_0=0.0, y_0=0.0),
                        dtype=float,
                    )
                    if _pk.shape == _gxk.shape and np.isfinite(np.nansum(_pk)):
                        _sig = background_rms
                        if _sig is None or (
                            np.ndim(_sig) == 0 and not np.isfinite(_sig)
                        ):
                            _sig = float(sigma_clipped_stats(image, sigma=3.0)[2])
                        # Registration-residual noise term (S_corr-style):
                        # per-axis sigma_ast from the diff's ASTN_X/ASTN_Y
                        # cards (explicit zeros honoured - both cards must
                        # be present), else the radial ALIGRMS/sqrt(2)
                        # floored at detection_mf_map_ast_floor_px.  The
                        # gradient comes from the backend-matched reference
                        # handed off by subtract() - the same convention
                        # the written scorr products use - never the raw
                        # science image (its transient would double-count).
                        _sa_xy = None
                        _gimg = None
                        _mf_ast_out = None
                        if PreformSubtraction and bool(
                            _phot_cfg_mf.get("detection_mf_map_astrometric", True)
                        ):
                            try:
                                if "ASTN_X" in header and "ASTN_Y" in header:
                                    _sx = float(header.get("ASTN_X") or 0.0)
                                    _sy = float(header.get("ASTN_Y") or 0.0)
                                    if not (
                                        np.isfinite(_sx) and np.isfinite(_sy)
                                    ):
                                        _sx = _sy = 0.0
                                else:
                                    # Shared radial fallback (ALIGRMS is a
                                    # radial 2-D RMS): max(floor, /sqrt(2)).
                                    # An explicit zero floor is honoured.
                                    _sx = _sy = _astrometric_noise_axis(
                                        header.get("ALIGRMS", 0.0),
                                        floor=_phot_cfg_mf.get(
                                            "detection_mf_map_ast_floor_px",
                                            0.02,
                                        ),
                                    )
                                if _matched_reference is not None:
                                    _g = np.asarray(
                                        _matched_reference, dtype=float
                                    )
                                    if _g.shape == image.shape:
                                        # The reference is in the
                                        # difference's pre-correction
                                        # units; the working image carries
                                        # the photometric flux correction,
                                        # so apply the same factor to the
                                        # gradient image.
                                        if (
                                            _sfft_flux_correction_applied
                                            and _sfft_flux_correction
                                            is not None
                                        ):
                                            _g = _g * float(
                                                _sfft_flux_correction
                                            )
                                        _sa_xy = (_sx, _sy)
                                        _gimg = _g
                                        _mf_ast_out = {}
                            except Exception as _ast_e:
                                logging.debug(
                                    "MF map astrometric term skipped: %s",
                                    _ast_e,
                                )
                        # Release the full-frame handoff array as soon as
                        # the gradient image is staged.
                        _matched_reference = None
                        # The map's bad-pixel support is exactly the
                        # frame's invalid pixels plus the hardware defect
                        # mask; the same mask is handed to the injection
                        # trials so stamp contributions share it.
                        mf_map_mask = ~np.isfinite(image)
                        if hardware_defects_mask is not None:
                            mf_map_mask |= np.asarray(
                                hardware_defects_mask, dtype=bool
                            )
                        mf_snr_map, _mf_amp_map, mf_map_edge = (
                            matched_filter_snr_map(
                                image,
                                _sig,
                                _pk,
                                mask=mf_map_mask,
                                sigma_ast_xy=_sa_xy,
                                gradient_image=_gimg,
                                astrometric_out=_mf_ast_out,
                            )
                        )
                        if _mf_ast_out is not None:
                            mf_map_factor = _mf_ast_out.get("factor")
                        # Release the full-frame gradient arrays; the map
                        # and factor are the only products needed below.
                        _gimg = _g = None
                        _mf_resel = kernel_resel_area(_pk)
                        mf_map_resel_area = (
                            float(_mf_resel)
                            if np.isfinite(_mf_resel) and _mf_resel > 0
                            else 1.0
                        )
                        # Keep the detection kernel in scope so the
                        # injection/recovery trials can reproduce the
                        # stamp's own map contribution (z_frame + z_stamp).
                        mf_map_kernel = _pk
                        if bool(
                            _phot_cfg_mf.get("detection_mf_map_write", True)
                        ):
                            _mh = header.copy()
                            _mh["SIGMETH"] = (
                                "mf",
                                "matched-filter significance (Scorr-equivalent)",
                            )
                            _mh["MFKFWHM"] = (
                                _kf,
                                "MF kernel half-width in FWHM",
                            )
                            if _sa_xy is not None:
                                _mh["ASTN_X"] = float(_sa_xy[0])
                                _mh["ASTN_Y"] = float(_sa_xy[1])
                            _mf_path = os.path.join(
                                os.path.dirname(str(fpath)),
                                "mfsig_"
                                + os.path.splitext(
                                    os.path.basename(str(fpath))
                                )[0]
                                + ".fits",
                            )
                            from ..subtraction.templates import write_fits

                            write_fits(
                                _mf_path,
                                np.asarray(mf_snr_map, dtype=np.float32),
                                _mh,
                            )
                            logging.info(
                                "Wrote matched-filter significance map: %s",
                                _mf_path,
                            )
            except Exception as _mf_e:
                logging.debug("MF significance map failed: %s", _mf_e)
                mf_snr_map = None
                mf_map_kernel = None
                mf_map_edge = 0
                mf_map_resel_area = 1.0
                mf_map_factor = None

            TargetPosition = PSF(
                image=image_for_target,
                input_yaml=input_yaml,
                header=header,
            ).fit(
                epsf_model=_epsf_for_target,
                sources=TargetPosition,
                plotTarget=True,
                forcePhotometry=perform_ForcePhotometry,
                is_target_fit=True,
                background_rms=phot_rms_for_target,
                inverted_image=inverted_image,
                mask=mask_for_target,
                null_image=image,
                null_background_rms=background_rms,
                null_mask=hardware_defects_mask,
                null_offset=(cutout_x0, cutout_y0),
                null_exclude_xy=_null_excl,
                mf_snr_map=mf_snr_map,
                mf_map_offset=(cutout_x0, cutout_y0),
                mf_map_edge=mf_map_edge,
                mf_map_resel_area=mf_map_resel_area,
            )

        # If we used a cutout for the target fit, shift results back to full-image pixels
        # so downstream logging/output stays consistent.  Shift ALL rows (the
        # primary target plus any additional targets that were fit simultaneously).
        if target_cutout is not None:
            try:
                for col in (
                    "x_pix",
                    "y_pix",
                    "x_fit",
                    "y_fit",
                    "x_fit_normal",
                    "y_fit_normal",
                    "x_fit_inverted",
                    "y_fit_inverted",
                ):
                    if col in TargetPosition.columns:
                        for _row_i in range(len(TargetPosition)):
                            if np.isfinite(TargetPosition[col].iloc[_row_i]):
                                old_val = float(TargetPosition[col].iloc[_row_i])
                                if col.startswith("x"):
                                    new_val = old_val + float(cutout_x0)
                                else:
                                    new_val = old_val + float(cutout_y0)
                                TargetPosition.loc[
                                    TargetPosition.index[_row_i], col
                                ] = new_val
            except Exception as e:
                logging.warning("Failed to convert cutout coordinates: %s", e)

            if "flags" in TargetPosition:
                # photutils >=3.1 removed the standalone decode_psf_flags;
                # the PSF_FLAGS registry maps bit values to names.
                try:
                    from photutils.psf.flags import PSF_FLAGS
                except ImportError:
                    PSF_FLAGS = None  # photutils < 3.1

                if PSF_FLAGS is not None and np.isfinite(
                    TargetPosition["flags"].iloc[0]
                ):
                    target_flags = int(TargetPosition["flags"].iloc[0])

                    # logging.info("Target Flags: %s", target_flags)
                    issues = [
                        name
                        for bit, name in PSF_FLAGS.flag_dict.items()
                        if target_flags & bit
                    ]

                    if issues:
                        logging.info("Target fitting issues: %s", issues)

        # Matched-filter amplitude at the fitted position: the fixed-
        # centroid weighted-LS flux under the propagated V_D (the Scorr
        # denominator) when handed off, else the detection map's noise
        # model.  Evaluated on a local stamp with the annulus median
        # subtracted so a host/subtraction floor cannot bias the
        # amplitude; the delivered flux_mf therefore cross-checks flux_psf
        # with the statistic that claimed the detection.  Sign-corrected
        # for inverted fits to match the delivered photometry convention.
        if mf_map_kernel is not None and len(TargetPosition) > 0:
            try:
                from ..photometry.mf_map import mf_amplitude_at

                _fx = float(TargetPosition["x_fit"].iloc[0])
                _fy = float(TargetPosition["y_fit"].iloc[0])
                if not (np.isfinite(_fx) and np.isfinite(_fy)):
                    _fx = float(TargetPosition["x_pix"].iloc[0])
                    _fy = float(TargetPosition["y_pix"].iloc[0])
                _sig_loc = (
                    np.sqrt(_vd_corr)
                    if _vd_corr is not None
                    else background_rms
                )
                if _sig_loc is not None:
                    _amp, _amp_err = mf_amplitude_at(
                        image,
                        _sig_loc,
                        mf_map_kernel,
                        _fx,
                        _fy,
                        mask=mf_map_mask,
                    )
                    _sgn = -1.0 if inverted_image is not None else 1.0
                    # amp is in diff-image units (ADU); the delivered
                    # flux_psf/flux_ap columns are rates in e-/s
                    # (image * gain / exposure_time) - match them.
                    _mf_rate = (
                        _sgn
                        * float(resolve_gain_e_per_adu(None, input_yaml))
                        / float(input_yaml.get("exposure_time", 30.0) or 30.0)
                    )
                    TargetPosition["flux_MF"] = _mf_rate * _amp
                    TargetPosition["flux_MF_err"] = abs(_mf_rate) * _amp_err
            except Exception as _mff_e:
                logging.debug("MF amplitude extraction failed: %s", _mff_e)

        # -------------------------------------------------------------------------
        # Flag targets whose photometric footprint overlaps masked defects.
        # The flag rides along in TargetPosition (and the additional-target
        # split below) so a compromised epoch is visible in the output.
        # -------------------------------------------------------------------------
        if (
            hardware_defects_mask is not None
            and np.ndim(hardware_defects_mask) == 2
            and {"x_pix", "y_pix"}.issubset(TargetPosition.columns)
        ):
            try:
                _twarn_fwhm = float(
                    (input_yaml.get("photometry") or {}).get(
                        "target_defect_warning_fwhm", 3.0
                    )
                )
                _twarn_r = _twarn_fwhm * float(ImageFWHM)
                if _twarn_r > 0:
                    _xy = TargetPosition[["x_pix", "y_pix"]].to_numpy(dtype=float)
                    _def_dist = _psf_mask_distances(
                        np.asarray(image), hardware_defects_mask, _xy
                    )
                    TargetPosition["defect_flag"] = _def_dist <= _twarn_r
                    if bool(TargetPosition["defect_flag"].iloc[0]):
                        logging.warning(
                            "Target position is within %.1f px (%.1f FWHM) of "
                            "masked defects - measured photometry may be biased "
                            "this epoch.",
                            _twarn_r,
                            _twarn_fwhm,
                        )
            except Exception as e:
                logging.warning("Target defect-flagging failed: %s", e)

        # -------------------------------------------------------------------------
        # Extract additional-target rows from TargetPosition.
        # The remaining downstream code (calibration, output, limiting magnitude)
        # assumes a single-row TargetPosition for the primary target, so we split
        # off the additional-target rows here and process them separately.
        # -------------------------------------------------------------------------
        _additional_targets_fit_results = None
        if (
            "_is_additional_target" in TargetPosition.columns
            and len(TargetPosition) > 1
        ):
            _addl_mask = TargetPosition["_is_additional_target"].astype(bool)
            _additional_targets_fit_results = TargetPosition[_addl_mask].copy()
            TargetPosition = TargetPosition[~_addl_mask].copy().reset_index(drop=True)
            logging.info(
                "Extracted %d additional-target fit result(s); primary target row retained.",
                len(_additional_targets_fit_results),
            )

        # logging.info(TargetPosition.columns)
        inverted_tag = ""
        if (
            "_inverted_fit" in TargetPosition.columns
            and TargetPosition["_inverted_fit"].iloc[0]
        ):
            inverted_tag = " [inverted]"

        # Stage 2: If inverted fit was used, run aperture photometry on inverted image
        if (
            "_inverted_fit" in TargetPosition.columns
            and TargetPosition["_inverted_fit"].iloc[0]
        ):
            if inverted_image is not None:
                try:
                    logging.info(
                        "Running aperture photometry on inverted image for inverted detection."
                    )
                    AperturePhotometryInverted = Aperture(
                        input_yaml=input_yaml,
                        image=inverted_image,
                    )
                    # Measure on inverted image (no copy needed - .measure() returns a new DataFrame)
                    TargetPositionInverted = AperturePhotometryInverted.measure(
                        sources=TargetPosition,
                        plot=True,
                        saveTarget=True,
                        background_rms=background_rms_for_target,
                        n_jobs=input_yaml.get("n_jobs", 1),
                        mask=mask_for_target,
                    )
                    # Store inverted aperture results with _inverted suffix
                    if "flux_AP" in TargetPositionInverted.columns:
                        TargetPosition["flux_AP_inverted"] = TargetPositionInverted[
                            "flux_AP"
                        ]
                    if "flux_AP_err" in TargetPositionInverted.columns:
                        TargetPosition["flux_AP_err_inverted"] = TargetPositionInverted[
                            "flux_AP_err"
                        ]
                    if "SNR" in TargetPositionInverted.columns:
                        TargetPosition["SNR_AP_inverted"] = TargetPositionInverted[
                            "SNR"
                        ]
                    if "local_bkg_raw" in TargetPositionInverted.columns:
                        TargetPosition["local_bkg_raw_inverted"] = (
                            TargetPositionInverted["local_bkg_raw"]
                        )
                    if "local_bkg_used" in TargetPositionInverted.columns:
                        TargetPosition["local_bkg_used_inverted"] = (
                            TargetPositionInverted["local_bkg_used"]
                        )
                    if "sky_bkg_total" in TargetPositionInverted.columns:
                        TargetPosition["sky_bkg_total_inverted"] = (
                            TargetPositionInverted["sky_bkg_total"]
                        )
                    if "sky_bkg_total_flux" in TargetPositionInverted.columns:
                        TargetPosition["sky_bkg_total_flux_inverted"] = (
                            TargetPositionInverted["sky_bkg_total_flux"]
                        )
                    if "noiseSky" in TargetPositionInverted.columns:
                        TargetPosition["noiseSky_inverted"] = TargetPositionInverted[
                            "noiseSky"
                        ]
                    logging.info("Aperture photometry on inverted image completed.")
                except Exception as exc:
                    logging.warning(
                        "Aperture photometry on inverted image failed: %s", exc
                    )

        # When MCMC is used, LSQ quality metrics (reduced_chi2, cfit, qfit) may be NaN.
        # Only log them when they are present and finite.
        _fit_quality = []
        if "reduced_chi2" in TargetPosition:
            reduced_chi2_value = TargetPosition["reduced_chi2"].iloc[0]
            if np.isfinite(reduced_chi2_value):
                _fit_quality.append(
                    (f"Reduced chi2{inverted_tag}", f"{reduced_chi2_value:.1e}")
                )

        if "cfit" in TargetPosition:
            cfit_value = TargetPosition["cfit"].iloc[0]
            if np.isfinite(cfit_value):
                _fit_quality.append((f"cfit{inverted_tag}", f"{cfit_value:.1e}"))

        if "qfit" in TargetPosition:
            qfit_value = TargetPosition["qfit"].iloc[0]
            if np.isfinite(qfit_value):
                _fit_quality.append(
                    (
                        f"qfit{inverted_tag}",
                        f"{qfit_value:.1e} (zero indicates a good fit)",
                    )
                )
        if _fit_quality:
            logging.info(ascii_kv("Target fit quality", _fit_quality))

        # =============================================================================
        # Limiting magnitudes
        # =============================================================================

        get_LimitingMagnitude = input_yaml["photometry"].get(
            "get_LimitingMagnitude", True
        )

        # NaN fit errors mean the PSF fit did not converge; force the
        # limiting-magnitude path.
        if np.isnan(TargetPosition["x_fit_err"].iloc[0]) or np.isnan(
            TargetPosition["y_fit_err"].iloc[0]
        ):
            logging.info("Fitting did not converge - getting limiting magnitudes")
            logging.info(
                f"Best fit transient location: x = {TargetPosition['x_fit'].iloc[0]:.3f}, y = {TargetPosition['y_fit'].iloc[0]:.3f}"
            )
            get_LimitingMagnitude = True
        else:
            logging.info(
                f"Transient fitted position{inverted_tag}:\tx = {TargetPosition['x_fit'].iloc[0]:.3f} +/- {TargetPosition['x_fit_err'].iloc[0]:.3f}, "
                f"y = {TargetPosition['y_fit'].iloc[0]:.3f} +/- {TargetPosition['y_fit_err'].iloc[0]:.3f}"
            )

        if PreformSubtraction:
            target_x_pix_expected, target_y_pix_expected = imageWCS.all_world2pix(
                input_yaml["target_ra"],
                input_yaml["target_dec"],
                wcs_origin,
            )
            # Ensure the header contains the aperture radius (pixels) used for plots.
            # Some instruments do not provide APER; derive it from the config.
            try:
                phot_cfg = input_yaml.get("photometry") or {}
                aper_rad_pix = phot_cfg.get("aperture_radius", None)
                if aper_rad_pix is None:
                    aper_size_fwhm = float(phot_cfg.get("aperture_size", 1.7))
                    aper_rad_pix = aper_size_fwhm * float(ImageFWHM)
                aper_rad_pix = float(aper_rad_pix)
                header["APER"] = aper_rad_pix
            except Exception as _e:
                logging.debug(
                    "Could not resolve aperture radius for APER header; "
                    "using 1.7 x FWHM: %s",
                    _e,
                )
                aper_rad_pix = float(1.7) * float(ImageFWHM)
            makePlots = Plot(input_yaml=input_yaml)
            weight_map_sci = None
            weight_map_ref = None
            try:
                write_dir = Path(input_yaml["fpath"]).parent
                # Try multiple possible locations for weight maps
                # Weight maps are now copied to aligned directory after SWarp
                possible_paths = [
                    write_dir / "aligned" / "science_image.weight.fits",
                    write_dir / "aligned" / "resampled" / "science_image.weight.fits",
                    write_dir / "resampled" / "science_image.weight.fits",
                    write_dir / "science_image.weight.fits",
                ]
                sci_weight_path = None
                for p in possible_paths:
                    if p.exists():
                        sci_weight_path = p
                        with fits.open(p) as hdul:
                            weight_map_sci = np.asarray(hdul[0].data, dtype=np.float32)
                        break
                if sci_weight_path is None:
                    pass  # Weight maps are optional, no warning needed

                possible_paths_ref = [
                    write_dir / "aligned" / "reference_image.weight.fits",
                    write_dir / "aligned" / "resampled" / "reference_image.weight.fits",
                    write_dir / "resampled" / "reference_image.weight.fits",
                    write_dir / "reference_image.weight.fits",
                ]
                ref_weight_path = None
                for p in possible_paths_ref:
                    if p.exists():
                        ref_weight_path = p
                        with fits.open(p) as hdul:
                            weight_map_ref = np.asarray(hdul[0].data, dtype=np.float32)
                        break
                if ref_weight_path is None:
                    pass  # Weight maps are optional, no warning needed
            except Exception as e:
                logging.warning(
                    "Could not load weight maps for subtraction check: %s", e
                )

            # WCS for the sci/ref panels so the target marker lands correctly.
            wcs_sci = None
            wcs_ref = None
            try:
                from astropy.wcs import WCS

                with fits.open(fpath_nosub) as hdul:
                    wcs_sci = WCS(hdul[0].header)
                with fits.open(templateFpath) as hdul:
                    wcs_ref = WCS(hdul[0].header)
            except Exception as e:
                logging.warning("Could not load WCS for subtraction check: %s", e)

            target_ra = input_yaml.get("target_ra")
            target_dec = input_yaml.get("target_dec")

            # Check for decorrelated difference image for additional panel
            diff_decorrelated = None
            try:
                write_dir = Path(input_yaml["fpath"]).parent
                base_name = os.path.splitext(os.path.basename(fpath))[0]
                diff_path = write_dir / f"diff_{base_name}.fits"

                # Check for both old and new naming conventions
                # New: diff_*_decorr.fits (decorrelated), diff.fits (non-decorrelated)
                # Old: diff_*_photometry.fits (non-decorrelated), diff.fits (decorrelated)
                decorr_diff_path_new = write_dir / f"diff_{base_name}_decorr.fits"
                photometry_diff_path_old = (
                    write_dir / f"diff_{base_name}_photometry.fits"
                )

                # Try new naming convention first
                if decorr_diff_path_new.exists():
                    with fits.open(decorr_diff_path_new) as hdul:
                        diff_header_check = hdul[0].header
                        decorr_status = diff_header_check.get("DECORR", (False, ""))
                        logger.info(
                            "Decorrelated difference image (new naming) DECORR header: %s",
                            decorr_status,
                        )

                        if decorr_status[0]:
                            diff_decorrelated = hdul[0].data
                            logger.debug(
                                "Adding decorrelated difference image as additional panel in subtraction check"
                            )
                        else:
                            logger.debug(
                                "Decorrelated image exists but DECORR=False, skipping additional panel"
                            )

                # Fall back to old naming convention
                elif photometry_diff_path_old.exists():
                    # Old convention: main diff.fits is decorrelated, _photometry.fits is non-decorrelated
                    # So we need to load the main diff.fits as the decorrelated version
                    if diff_path.exists():
                        with fits.open(diff_path) as hdul:
                            diff_header_check = hdul[0].header
                            decorr_status = diff_header_check.get("DECORR", (False, ""))
                            logger.debug(
                                "Main difference image (old naming) DECORR header: %s",
                                decorr_status,
                            )

                            if decorr_status[0]:
                                diff_decorrelated = hdul[0].data
                                logger.debug(
                                    "Adding decorrelated difference image (old naming) as additional panel in subtraction check"
                                )
                            else:
                                logger.debug(
                                    "Main difference image (old naming) has DECORR=False, skipping additional panel"
                                )
                    else:
                        logger.debug("Main difference image not found at %s", diff_path)
                else:
                    logger.debug(
                        "No decorrelated difference image found (checked both naming conventions)"
                    )
            except Exception as e:
                logger.warning("Could not load decorrelated difference image: %s", e)

            makePlots.subtraction_check(
                image=get_image(fpath_nosub),
                ref=get_image(templateFpath),
                diff=diff_image_for_plot,
                expected_location=[target_x_pix_expected, target_y_pix_expected],
                fitted_location=[
                    TargetPosition["x_fit"].iloc[0],
                    TargetPosition["y_fit"].iloc[0],
                ],
                inset_size=scale,
                aperture_size=float(header.get("APER", aper_rad_pix)),
                mask=subtraction_mask,
                matching_sources=MatchingSources,
                masked_sources=variable_sources,
                weight_map_sci=weight_map_sci,
                weight_map_ref=weight_map_ref,
                wcs_sci=wcs_sci,
                wcs_ref=wcs_ref,
                target_ra=target_ra,
                target_dec=target_dec,
                masked_source_centers=masked_centers,
                kernel_half_width=kernel_half_width,
                diff_decorrelated=diff_decorrelated,
                additional_locations=[
                    (_a.get("x_pix", np.nan), _a.get("y_pix", np.nan))
                    for _a in (_additional_targets_for_fit or [])
                ],
            )

        # Target FWHM should reflect the *measured target* width on this frame,
        # not the global image FWHM or the PSF model FWHM used to build the ePSF.
        #
        # `TargetPosition["fwhm_psf"]` is typically the PSF-model FWHM (often == ImageFWHM),
        # so we keep that separately in the output as `fwhm_psf` and prefer a direct
        # Gaussian-on-target measurement for `target_fwhm`.
        target_fwhm = np.nan
        target_fwhm_gauss = np.nan
        try:
            # Maximum allowed offset (pixels) for the target Gaussian centroid.
            # `Find_FWHM.fit_gaussian` caps dx/dy to 3 px internally for stability.
            max_radius_pix = 3.0
            # Use the difference image if available (PreformSubtraction=True),
            # otherwise fall back to the science image. The ConstantModel
            # background term in fit_gaussian handles the near-zero background.
            _sci = image
            _tx = float(TargetPosition["x_fit"].iloc[0])
            _ty = float(TargetPosition["y_fit"].iloc[0])
            _half = max(10, int(np.ceil(3 * ImageFWHM)))
            cutout = Cutout2D(
                _sci,
                (_tx, _ty),
                (2 * _half + 1, 2 * _half + 1),
                mode="partial",
                fill_value=np.nan,
            )
            _cutout = np.asarray(cutout.data, dtype=np.float32)
            gaussian_fits = Find_FWHM(input_yaml=input_yaml).fit_gaussian(
                _cutout,
                x=cutout.input_position_cutout[0],
                y=cutout.input_position_cutout[1],
                dx=max_radius_pix,
                dy=max_radius_pix,
                sigma=ImageFWHM / 2.335,
            )
            target_fwhm_gauss = float(gaussian_fits.get("fwhmx", np.nan))
        except Exception as _e:
            logging.debug(
                "Gaussian FWHM fit at the target position failed: %s", _e
            )
            target_fwhm_gauss = np.nan

        if np.isfinite(target_fwhm_gauss) and target_fwhm_gauss > 0:
            target_fwhm = float(target_fwhm_gauss)
        elif (
            (not do_aperture_ONLY)
            and "fwhm_psf" in TargetPosition.columns
            and np.isfinite(TargetPosition["fwhm_psf"].iloc[0])
        ):
            # Fallback only if Gaussian fit failed.
            target_fwhm = float(TargetPosition["fwhm_psf"].iloc[0])
        else:
            target_fwhm = float(ImageFWHM) if np.isfinite(ImageFWHM) else np.nan

        # If the target PSF S/N is very low, any target-width estimate is
        # effectively unconstrained and can be misleading. In that case, do not
        # report a target FWHM.
        try:
            target_snr_psf = np.nan
            if (
                (not do_aperture_ONLY)
                and "flux_PSF" in TargetPosition.columns
                and "flux_PSF_err" in TargetPosition.columns
            ):
                _f = float(TargetPosition["flux_PSF"].iloc[0])
                _fe = float(TargetPosition["flux_PSF_err"].iloc[0])
                if np.isfinite(_fe) and _fe > 0:
                    target_snr_psf = float(np.abs(_f) / _fe)
            if np.isfinite(target_snr_psf) and target_snr_psf < 3.0:
                target_fwhm = np.nan
        except Exception as _e:
            logging.debug(
                "Target S/N gate for FWHM reporting failed: %s", _e
            )

        #  Position Offset Analysis
        target_coords = SkyCoord(
            target_ra,
            target_dec,
            unit=(u.deg, u.deg),
            frame="icrs",
        )

        # Use origin=0 for consistent 0-based indexing (matching numpy arrays)
        # Guard against NaN x_fit/y_fit (PSF fit failure) which would crash SkyCoord.
        fitted_ra_deg = np.nan
        fitted_dec_deg = np.nan
        separation = np.nan
        try:
            _xf = float(TargetPosition["x_fit"].iloc[0])
            _yf = float(TargetPosition["y_fit"].iloc[0])
            if np.isfinite(_xf) and np.isfinite(_yf):
                extracted_position = imageWCS.all_pix2world(_xf, _yf, 0)
                fitted_ra_deg = float(extracted_position[0])
                fitted_dec_deg = float(extracted_position[1])
                coords_science_i = SkyCoord(
                    fitted_ra_deg,
                    fitted_dec_deg,
                    unit=(u.deg, u.deg),
                    frame="icrs",
                )
                separation = float(coords_science_i.separation(target_coords).arcsecond)
        except Exception as e:
            logging.warning("Could not compute fitted WCS position / separation: %s", e)
        try:
            # Prefer PSF-based beta when flux and error are available (better for detection criteria)
            if (
                not do_aperture_ONLY
                and "flux_PSF" in TargetPosition.columns
                and "flux_PSF_err" in TargetPosition.columns
            ):
                f_psf = float(TargetPosition["flux_PSF"].iloc[0])
                f_psf_err = float(TargetPosition["flux_PSF_err"].iloc[0])
                if np.isfinite(f_psf) and np.isfinite(f_psf_err) and f_psf_err > 0:
                    target_beta = float(beta_psf(detection_limit, f_psf, f_psf_err))
                else:
                    flux_col = "flux_AP"
                    target_beta = beta_aperture(
                        n=detection_limit,
                        flux_aperture=float(TargetPosition[flux_col].iloc[0]),
                        sigma=float(TargetPosition["noiseSky"].iloc[0]),
                        npix=float(TargetPosition["area"].iloc[0]),
                        noise_factor=(
                            float(TargetPosition["noise_factor"].iloc[0])
                            if "noise_factor" in TargetPosition.columns
                            else 1.0
                        ),
                    )
            else:
                flux_col = (
                    "flux_PSF" if "flux_PSF" in TargetPosition.columns else "flux_AP"
                )
                target_beta = beta_aperture(
                    n=detection_limit,
                    flux_aperture=float(TargetPosition[flux_col].iloc[0]),
                    sigma=float(TargetPosition["noiseSky"].iloc[0]),
                    npix=float(TargetPosition["area"].iloc[0]),
                    noise_factor=(
                        float(TargetPosition["noise_factor"].iloc[0])
                        if "noise_factor" in TargetPosition.columns
                        else 1.0
                    ),
                )
        except Exception as _e:
            logging.debug(
                "Aperture beta correction at the target failed: %s", _e
            )
            target_beta = np.nan

        # Collect target diagnostics into a single key/value block so the
        # metrics align under one heading instead of scattered \t-padded lines.
        _targ_diag = []

        snr_ap = float(TargetPosition["SNR"].iloc[0])
        _targ_diag.append(("S/N (aperture)", f"{snr_ap:.1f}"))

        # If inverted fit was used, also log the inverted SNR for aperture
        if (
            "_inverted_fit" in TargetPosition.columns
            and TargetPosition["_inverted_fit"].iloc[0]
        ):
            # |flux| because the inverted-fit flux is negative by construction.
            if (
                "flux_AP" in TargetPosition.columns
                and "flux_AP_err" in TargetPosition.columns
            ):
                ap_flux = float(TargetPosition["flux_AP"].iloc[0])
                ap_err = float(TargetPosition["flux_AP_err"].iloc[0])
                if ap_err > 0 and np.isfinite(ap_err):
                    snr_ap_inverted = np.abs(ap_flux) / ap_err
                    _targ_diag.append(
                        ("SNR (aperture) [inverted]", f"{snr_ap_inverted:.1f}")
                    )

        if (
            not do_aperture_ONLY
            and "flux_PSF" in TargetPosition.columns
            and "flux_PSF_err" in TargetPosition.columns
        ):
            flux_psf = float(TargetPosition["flux_PSF"].iloc[0])
            flux_psf_err = float(TargetPosition["flux_PSF_err"].iloc[0])
            snr_psf = (
                np.abs(flux_psf)
                / flux_psf_err  # Use absolute flux for SNR (significance is always positive)
                if flux_psf_err > 0 and np.isfinite(flux_psf_err)
                else np.nan
            )
            if np.isfinite(snr_psf):
                _targ_diag.append(
                    (f"SNR (PSF, pre-uncal){inverted_tag}", f"{snr_psf:.1f}")
                )
            # Difference-image PSF before inverted replacement (negative flux = oversubtraction dip)
            if (
                "_inverted_fit" in TargetPosition.columns
                and TargetPosition["_inverted_fit"].iloc[0]
                and "flux_PSF_normal" in TargetPosition.columns
            ):
                fn = float(TargetPosition["flux_PSF_normal"].iloc[0])
                fne = float(TargetPosition["flux_PSF_err_normal"].iloc[0])
                if np.isfinite(fn) and np.isfinite(fne) and fne > 0:
                    _targ_diag.append(
                        (
                            "PSF pre-invert",
                            f"flux={fn:.4g} +/- {fne:.4g} e/s, "
                            f"SNR={np.abs(fn) / fne:.1f}",
                        )
                    )
                elif np.isfinite(fn):
                    _targ_diag.append(("PSF pre-invert", f"flux={fn:.4g} e/s"))
        _targ_diag.append(
            (
                "Threshold",
                f"{TargetPosition['threshold'].iloc[0]:.1f} x background std",
            )
        )
        _targ_diag.append(("Detectability", f"{target_beta * 100:.1f} %"))
        _targ_diag.append(("Target FWHM", f"{target_fwhm:.1f} px"))

        dx_pix = TargetPosition["x_fit"].iloc[0] - input_yaml["target_x_pix"]
        dy_pix = TargetPosition["y_fit"].iloc[0] - input_yaml["target_y_pix"]
        offset_pix = np.sqrt(dx_pix**2 + dy_pix**2)

        _targ_diag.append(
            (
                "Position offset",
                f"expected ({input_yaml['target_x_pix']:.3f}, "
                f"{input_yaml['target_y_pix']:.3f}) -> fitted "
                f"({TargetPosition['x_fit'].iloc[0]:.3f}, "
                f"{TargetPosition['y_fit'].iloc[0]:.3f}) px | "
                f"dx={dx_pix:+.3f}, dy={dy_pix:+.3f} | total={offset_pix:.3f} px",
            )
        )

        if not np.isnan(TargetPosition["x_fit_err"].iloc[0]) and not np.isnan(
            TargetPosition["y_fit_err"].iloc[0]
        ):
            sky_center = SkyCoord(
                fitted_ra_deg,
                fitted_dec_deg,
                unit=(u.deg, u.deg),
                frame="icrs",
            )
            # pixel_to_world uses 0-based indexing by default (matching numpy arrays)
            sky_dx = imageWCS.pixel_to_world(
                TargetPosition["x_fit"].iloc[0] + TargetPosition["x_fit_err"].iloc[0],
                TargetPosition["y_fit"].iloc[0],
            )
            sky_dy = imageWCS.pixel_to_world(
                TargetPosition["x_fit"].iloc[0],
                TargetPosition["y_fit"].iloc[0] + TargetPosition["y_fit_err"].iloc[0],
            )
            ra_err = sky_center.separation(sky_dx).arcsecond
            dec_err = sky_center.separation(sky_dy).arcsecond
            fitting_error_arcsec = np.sqrt(ra_err**2 + dec_err**2)
            _targ_diag.append(
                (
                    "Fitting uncertainty",
                    f"{TargetPosition['x_fit_err'].iloc[0]:.3f}, "
                    f"{TargetPosition['y_fit_err'].iloc[0]:.3f} px",
                )
            )
        else:
            ra_err = np.nan
            dec_err = np.nan
            fitting_error_arcsec = 0
            _targ_diag.append(("Fitting uncertainty", "N/A (fit did not converge)"))

        # pixel_to_world uses 0-based indexing by default (matching numpy arrays)
        expected_sky = imageWCS.pixel_to_world(
            input_yaml["target_x_pix"], input_yaml["target_y_pix"]
        )
        fitted_sky = imageWCS.pixel_to_world(
            TargetPosition["x_fit"].iloc[0], TargetPosition["y_fit"].iloc[0]
        )

        # cos(dec) makes dRA a true angular offset rather than a coordinate difference.
        dra_arcsec = (
            (fitted_sky.ra.degree - expected_sky.ra.degree)
            * 3600
            * np.cos(np.radians(expected_sky.dec.degree))
        )
        ddec_arcsec = (fitted_sky.dec.degree - expected_sky.dec.degree) * 3600
        _targ_diag.append(
            (
                "Sky offset",
                f'dRA={dra_arcsec:+.3f}", dDec={ddec_arcsec:+.3f}" | '
                f"total {separation:.3f} +/- {fitting_error_arcsec:.3f} arcsec",
            )
        )
        if _targ_diag:
            log_status(ascii_kv("Target diagnostics", _targ_diag))

        fitted_ra_deg = fitted_sky.ra.degree
        fitted_dec_deg = fitted_sky.dec.degree

        # =============================================================================
        # Calibration and Output
        # =============================================================================
        end_stage()
        begin_stage("Calibrated magnitudes (AP and PSF on target)")
        #  Calibrate Magnitudes
        # Primary-target row label; must be bound even when no zeropoint is
        # available, since downstream code (limits, output dict) uses it.
        idx = TargetPosition.index[0]

        _cal_applied = []
        for method in ["AP", "PSF"]:
            if (
                method not in image_zeropoint
                or "zeropoint" not in image_zeropoint[method]
            ):
                logging.warning(
                    "%s zeropoint not available - magnitudes stay instrumental", method
                )
                continue
            inst_col = f"inst_{input_yaml['imageFilter']}_{method}"
            if inst_col not in TargetPosition.columns:
                logging.info(
                    f"{method} column not in TargetPosition (fit may have failed) - setting to NaN"
                )
                TargetPosition[inst_col] = [np.nan]
                TargetPosition[f"{inst_col}_err"] = [np.nan]
                TargetPosition[f"{input_yaml['imageFilter']}_{method}"] = [np.nan]
                TargetPosition[f"{input_yaml['imageFilter']}_{method}_err"] = [np.nan]
                continue
            # Add SFFT kernel model uncertainty to PSF flux error.
            # The kernel's spatial variation (for kernel_order > 0) introduces
            # a PSF model error that is not captured by the PSF fit covariance.
            # This is a fractional error on the flux, added in quadrature.
            if (
                method == "PSF"
                and PreformSubtraction
                and "psf_kernel_model_err_frac" in input_yaml
            ):
                _ker_err_frac = float(input_yaml.get("psf_kernel_model_err_frac", 0.0))
                if _ker_err_frac > 0 and "flux_PSF" in TargetPosition.columns:
                    _f_psf = float(TargetPosition["flux_PSF"].iloc[0])
                    if np.isfinite(_f_psf) and abs(_f_psf) > 0:
                        _ker_flux_err = _ker_err_frac * abs(_f_psf)
                        _inst_err_col = f"{inst_col}_err"
                        # Fold into flux_PSF_err too: otherwise the reported
                        # S/N (flux/err) is optimistic relative to the
                        # magnitude error that already carries this term.
                        if "flux_PSF_err" in TargetPosition.columns:
                            _old_f_err = float(TargetPosition["flux_PSF_err"].iloc[0])
                            if np.isfinite(_old_f_err):
                                TargetPosition.at[idx, "flux_PSF_err"] = float(
                                    np.hypot(_old_f_err, _ker_flux_err)
                                )
                        if _inst_err_col in TargetPosition.columns:
                            _old_inst_err = float(TargetPosition[_inst_err_col].iloc[0])
                            if np.isfinite(_old_inst_err):
                                # Convert flux error to magnitude error and
                                # add in quadrature: dm = 1.0857 * dF / F
                                _ker_mag_err = 1.0857 * _ker_flux_err / abs(_f_psf)
                                TargetPosition.at[idx, _inst_err_col] = float(
                                    np.sqrt(_old_inst_err**2 + _ker_mag_err**2)
                                )
                                logging.info(
                                    "PSF: Adding kernel model uncertainty %.4f mag "
                                    "(fractional=%.4f) to instrumental magnitude error.",
                                    _ker_mag_err,
                                    _ker_err_frac,
                                )
            # The LPI background infill runs before the PSF fit, so its
            # predicted-scatter term belongs in the PSF error budget exactly
            # as it does for AP (folded at the flux_AP_err update above) -
            # same aperture-integrated conservative proxy, already in e-/s.
            if (
                method == "PSF"
                and np.isfinite(lpi_extra_flux_err)
                and "flux_PSF_err" in TargetPosition.columns
            ):
                _lpi_f_err = float(TargetPosition["flux_PSF_err"].iloc[0])
                if np.isfinite(_lpi_f_err):
                    TargetPosition.at[idx, "flux_PSF_err"] = float(
                        np.hypot(_lpi_f_err, lpi_extra_flux_err)
                    )
                _lpi_inst_col = f"{inst_col}_err"
                _lpi_flux = (
                    float(TargetPosition["flux_PSF"].iloc[0])
                    if "flux_PSF" in TargetPosition.columns
                    else np.nan
                )
                if (
                    _lpi_inst_col in TargetPosition.columns
                    and np.isfinite(_lpi_flux)
                    and abs(_lpi_flux) > 0
                ):
                    _lpi_old_ierr = float(TargetPosition[_lpi_inst_col].iloc[0])
                    if np.isfinite(_lpi_old_ierr):
                        _lpi_mag_err = 1.0857 * lpi_extra_flux_err / abs(_lpi_flux)
                        TargetPosition.at[idx, _lpi_inst_col] = float(
                            np.hypot(_lpi_old_ierr, _lpi_mag_err)
                        )
            # Uncorrected SFFT flux-scale discrepancy: the kernel integral and
            # aperture scales disagree by this fraction, a calibration bias
            # on every diff flux that no per-pixel error
            # term sees.  Carry it as a fractional flux error on both
            # methods so the S/N and mag error reflect the scale ambiguity.
            _fscal_frac = float(input_yaml.get("flux_scale_discrep_frac", 0.0) or 0.0)
            # Attach subtraction provenance to the photometry row so a
            # light curve cannot silently mix estimators or hide
            # quality-capped epochs.
            if PreformSubtraction:
                for _prov_col, _prov_key in (
                    ("sub_backend", "_sub_backend"),
                    ("diff_quality", "_sub_diffqual"),
                    ("flux_scale_src", "_sub_fscalsrc"),
                    ("align_verification", "_sub_aligvsrc"),
                ):
                    _prov_val = str(input_yaml.get(_prov_key, "") or "")
                    if _prov_val:
                        TargetPosition.at[idx, _prov_col] = _prov_val
            if PreformSubtraction and _fscal_frac > 0:
                _f_col = "flux_AP" if method == "AP" else "flux_PSF"
                _fe_col = f"{_f_col}_err"
                if (
                    _f_col in TargetPosition.columns
                    and _fe_col in TargetPosition.columns
                ):
                    _fs_flux = float(TargetPosition[_f_col].iloc[0])
                    _fs_err = float(TargetPosition[_fe_col].iloc[0])
                    if (
                        np.isfinite(_fs_flux)
                        and abs(_fs_flux) > 0
                        and np.isfinite(_fs_err)
                    ):
                        TargetPosition.at[idx, _fe_col] = float(
                            np.hypot(_fs_err, _fscal_frac * abs(_fs_flux))
                        )
                _fs_inst_err = f"{inst_col}_err"
                _fs_flux_val = (
                    float(TargetPosition[_f_col].iloc[0])
                    if _f_col in TargetPosition.columns
                    else np.nan
                )
                if (
                    _fs_inst_err in TargetPosition.columns
                    and np.isfinite(_fs_flux_val)
                    and abs(_fs_flux_val) > 0
                ):
                    _fs_old = float(TargetPosition[_fs_inst_err].iloc[0])
                    if np.isfinite(_fs_old):
                        TargetPosition.at[idx, _fs_inst_err] = float(
                            np.hypot(_fs_old, 1.0857 * _fscal_frac)
                        )
            # NOTE: the empirically measured aperture noise inflation
            # (DIFFAINF) is deliberately NOT folded into the error budget
            # here.  The injection-based uncertainty calibration below
            # (scale_error_columns) measures the true error distribution on
            # the actual products - including correlated noise, depth
            # variation and crowding jointly - and is the correct mechanism
            # for this correction.  A parallel multiplicative scaling would
            # double-correct when injection calibration is active and fight
            # it when marginal; DIFFAINF remains in the header/manifest as a
            # diagnostic and drives the loud warning at subtraction time.
            try:
                # Calibrated magnitude: inst_mag + ZP. ZP_AP is fitted on raw
                # flux_AP and already embeds the aperture loss; the measured
                # aperture correction is stored for AP/PSF scale bridging.

                # BUG 155: Color term correction for the target.
                # The ZP was computed after subtracting slope * color_diff from
                # calibrator delta_mags, so ZP = median(m_cat - m_inst - slope*color)
                # - anchored at color_diff = 0.
                # For the target: cal_mag = m_inst + ZP + slope * color_target.
                # If the target has catalog colors (known variable), apply the
                # actual correction.  If not (transient), apply
                # slope * median_color as the best estimate and carry
                # |slope| * color_scatter plus |slope_err| * |median_color|
                # as systematics.
                _zp_info = image_zeropoint[method]
                _color_slope = _finite_or(_zp_info.get("color_term"), 0.0)
                _color_slope_err = _finite_or(_zp_info.get("color_term_error"), 0.0)
                _color1_name = _zp_info.get("color1")
                _color2_name = _zp_info.get("color2")
                _median_color = _zp_info.get("median_color", 0.0)
                _color_scatter = _zp_info.get("color_scatter", 0.0)
                _target_color_diff = None
                _target_color_err = None
                _has_color_term = (
                    _color1_name is not None
                    and _color2_name is not None
                    and abs(_color_slope) > 1e-8
                )
                if _has_color_term:
                    # Try to look up the target's color from CatalogSources
                    try:
                        _target_ra = float(input_yaml.get("target_ra", np.nan))
                        _target_dec = float(input_yaml.get("target_dec", np.nan))
                        if (
                            np.isfinite(_target_ra)
                            and np.isfinite(_target_dec)
                            and CatalogSources is not None
                            and len(CatalogSources) > 0
                            and "RA" in CatalogSources.columns
                            and "DEC" in CatalogSources.columns
                            and _color1_name in CatalogSources.columns
                            and _color2_name in CatalogSources.columns
                        ):
                            _target_coord = SkyCoord(
                                ra=_target_ra * u.deg, dec=_target_dec * u.deg
                            )
                            _cat_coords = SkyCoord(
                                ra=CatalogSources["RA"].values * u.deg,
                                dec=CatalogSources["DEC"].values * u.deg,
                            )
                            _idx, _sep, _ = _target_coord.match_to_catalog_sky(
                                _cat_coords
                            )
                            if _sep.arcsec < 3.0:
                                _c1_val = float(CatalogSources.iloc[_idx][_color1_name])
                                _c2_val = float(CatalogSources.iloc[_idx][_color2_name])
                                _target_color_diff = _c1_val - _c2_val
                                _c1_err_col = f"{_color1_name}_err"
                                _c2_err_col = f"{_color2_name}_err"
                                _c1_e = float(
                                    CatalogSources.iloc[_idx].get(_c1_err_col, 0.0)
                                    or 0.0
                                )
                                _c2_e = float(
                                    CatalogSources.iloc[_idx].get(_c2_err_col, 0.0)
                                    or 0.0
                                )
                                _target_color_err = float(np.sqrt(_c1_e**2 + _c2_e**2))
                                logging.info(
                                    f"{method}: Target color ({_color1_name}-{_color2_name}) "
                                    f"= {_target_color_diff:.3f} from catalog match "
                                    f'({_sep.arcsec:.2f}" separation). '
                                    f"Applying color correction {_color_slope:.4f} * {_target_color_diff:.3f} "
                                    f"= {_color_slope * _target_color_diff:.4f} mag."
                                )
                    except Exception as _e:
                        logging.debug(f"Color term lookup for target failed: {_e}")

                # ZP_AP is fitted on raw flux_AP (finite aperture), so it
                # already absorbs the aperture loss: inst_AP + ZP_AP is the
                # total-scale magnitude.  Adding ap_corr again would
                # double-count the correction (too bright by |ap_corr|).
                cal_mag = (
                    TargetPosition.at[idx, inst_col]
                    + image_zeropoint[method]["zeropoint"]
                )
                errorTerms = [
                    TargetPosition.at[idx, f"{inst_col}_err"],
                    image_zeropoint[method]["zeropoint_error"],
                ]
                # Spatial ZP surface (zeropoint.spatial_zp_surface):
                # delta = ZP + s(x, y), so the field-mean ZP is corrected
                # at the target's own pixel position.  The surface-fit
                # covariance at that point joins the error budget.
                _zp_surface = _zp_info.get("zp_surface")
                if isinstance(_zp_surface, dict) and _zp_surface.get("applied"):
                    _tsx = input_yaml.get("target_x_pix")
                    _tsy = input_yaml.get("target_y_pix")
                    if (
                        _tsx is not None
                        and _tsy is not None
                        and np.isfinite(float(_tsx))
                        and np.isfinite(float(_tsy))
                    ):
                        _sv, _se, _s_in_hull = Zeropoint.eval_spatial_zp_surface(
                            _zp_surface, float(_tsx), float(_tsy)
                        )
                        cal_mag += _sv
                        if np.isfinite(_se) and _se > 0:
                            errorTerms.append(_se)
                        if _s_in_hull:
                            logging.info(
                                "%s: spatial ZP correction at target "
                                "(%.1f, %.1f) = %+.4f +/- %.4f mag",
                                method,
                                float(_tsx),
                                float(_tsy),
                                _sv,
                                _se,
                            )
                        else:
                            logging.warning(
                                "%s: target (%0.1f, %.1f) lies outside "
                                "the spatial ZP calibrator footprint; "
                                "applied correction %+.4f mag is an "
                                "extrapolation.",
                                method,
                                float(_tsx),
                                float(_tsy),
                                _sv,
                            )
                # Scalar-path footprint check: the field-mean ZP is only
                # constrained where inlier calibrators exist.  A target
                # outside that box gets an extrapolated ZP; warn rather
                # than inflating the error (the bias size is unknown).
                _fp = _zp_info.get("zp_calibrator_footprint")
                if isinstance(_fp, (list, tuple)) and len(_fp) == 4:
                    _fpx_ok = all(np.isfinite(float(v)) for v in _fp)
                    _ftx = input_yaml.get("target_x_pix")
                    _fty = input_yaml.get("target_y_pix")
                    if (
                        _fpx_ok
                        and _ftx is not None
                        and _fty is not None
                        and np.isfinite(float(_ftx))
                        and np.isfinite(float(_fty))
                        and not (
                            _fp[0] - 1e-6 <= float(_ftx) <= _fp[1] + 1e-6
                            and _fp[2] - 1e-6 <= float(_fty) <= _fp[3] + 1e-6
                        )
                    ):
                        logging.warning(
                            "%s: target (%.1f, %.1f) lies outside the inlier "
                            "calibrator footprint x=[%.1f, %.1f] "
                            "y=[%.1f, %.1f]; the field-mean zeropoint is an "
                            "extrapolation at the target position.",
                            method,
                            float(_ftx),
                            float(_fty),
                            float(_fp[0]),
                            float(_fp[1]),
                            float(_fp[2]),
                            float(_fp[3]),
                        )

                # Rescaled diff aperture: inst_AP encloses a different PSF
                # fraction than the science aperture ZP_AP was fitted on.
                # The residual bridges the two so inst + ZP stays on the
                # total-flux scale.
                if method == "AP":
                    _ap_res, _ap_re = _ap_resid_terms(input_yaml)
                    if _ap_res != 0.0:
                        cal_mag += _ap_res
                        if _ap_re > 0:
                            errorTerms.append(_ap_re)

                # Apply color term correction to target (BUG 155)
                if _has_color_term:
                    if _target_color_diff is not None and np.isfinite(
                        _target_color_diff
                    ):
                        # Target has catalog colors: apply actual correction
                        _color_corr = _color_slope * _target_color_diff
                        cal_mag += _color_corr
                        # Error: independent terms added in quadrature,
                        # consistent with zeropoint._apply_color_correction:
                        # sqrt((slope_err * |color_diff|)^2 + (|slope| * sigma_color)^2)
                        _color_corr_terms = []
                        if _color_slope_err is not None and np.isfinite(
                            _color_slope_err
                        ):
                            _color_corr_terms.append(
                                abs(_color_slope_err) * abs(_target_color_diff)
                            )
                        if _target_color_err is not None and np.isfinite(
                            _target_color_err
                        ):
                            _color_corr_terms.append(
                                abs(_color_slope) * _target_color_err
                            )
                        _color_corr_err = (
                            float(np.sqrt(np.sum(np.square(_color_corr_terms))))
                            if _color_corr_terms
                            else 0.0
                        )
                        if _color_corr_err > 0:
                            errorTerms.append(_color_corr_err)
                    elif (_color_scatter or 0.0) > 0 or (
                        _median_color is not None and np.isfinite(_median_color)
                    ):
                        # Target color unknown: the ZP is anchored at
                        # color_diff = 0 (calibrator deltas had
                        # slope * color_diff subtracted), so the target's
                        # expected magnitude is ZP + slope * E[color], not
                        # ZP + slope * 0.  Use the calibrator median color
                        # as E[color]; the residual uncertainty is the
                        # scatter around it plus the slope-error term on
                        # the correction itself.
                        try:
                            _med_c = float(_median_color)
                            if not np.isfinite(_med_c):
                                _med_c = 0.0
                        except (TypeError, ValueError):
                            _med_c = 0.0
                        if abs(_med_c) > 0:
                            cal_mag += _color_slope * _med_c
                        _color_syst_terms = [
                            abs(_color_slope) * max(_color_scatter or 0.0, 0.0)
                        ]
                        if _color_slope_err is not None and np.isfinite(
                            _color_slope_err
                        ):
                            _color_syst_terms.append(
                                abs(_color_slope_err) * abs(_med_c)
                            )
                        _color_syst = float(
                            np.sqrt(np.sum(np.square(_color_syst_terms)))
                        )
                        if _color_syst > 0:
                            errorTerms.append(_color_syst)
                        logging.info(
                            f"{method}: Target color unknown; applied median "
                            f"calibrator color {_med_c:.3f} "
                            f"(correction {_color_slope * _med_c:+.4f} mag) "
                            f"and color-term systematic {_color_syst:.4f} mag."
                        )
                TargetPosition.at[idx, f"{input_yaml['imageFilter']}_{method}"] = (
                    cal_mag
                )
                # Add systematic error floor (flat-fielding, PSF model, etc.)
                _sys_floor = float(
                    (input_yaml.get("photometry") or {}).get(
                        "systematic_error_floor_mag", 0.0
                    )
                )
                if _sys_floor > 0:
                    errorTerms.append(_sys_floor)
                # A finite error on a NaN magnitude is meaningless: quadrature_add
                # skips NaN terms, so a failed fit (cal_mag NaN) would otherwise
                # still report a finite error from the zeropoint/systematic
                # terms.  Keep value and error null together.
                _dropped_err_terms = []
                _cal_err = quadrature_add(errorTerms, _dropped_err_terms)
                if _dropped_err_terms and np.isfinite(cal_mag):
                    logging.warning(
                        "%s: %d non-finite term(s) dropped from the %s_err "
                        "error budget - the reported error is a lower bound "
                        "on the intended budget.",
                        method,
                        len(_dropped_err_terms),
                        f"{input_yaml['imageFilter']}_{method}",
                    )
                    _target_phot_flags.append("mag_err_terms_missing")
                if not np.isfinite(cal_mag):
                    _cal_err = np.nan
                TargetPosition.at[idx, f"{input_yaml['imageFilter']}_{method}_err"] = (
                    _cal_err
                )
                inst_err_col = f"{inst_col}_err"
                cal_mag_col = f"{input_yaml['imageFilter']}_{method}"
                cal_err_col = f"{input_yaml['imageFilter']}_{method}_err"

                # Skip logging for failed PSF fits (NaN instrumental magnitude)
                _inst_val = TargetPosition.at[idx, inst_col]
                if method == "PSF" and not np.isfinite(_inst_val):
                    logging.info(
                        "Instrumental %s %s%s-band magnitude: NaN (PSF fit failed or "
                        "near-zero flux; using aperture photometry only)",
                        method,
                        input_yaml["imageFilter"],
                        inverted_tag if method == "PSF" else "",
                    )
                    logging.info(
                        "Calibrated %s %s%s-band magnitude: NaN (PSF fit failed)",
                        method,
                        input_yaml["imageFilter"],
                        inverted_tag if method == "PSF" else "",
                    )
                else:
                    logging.info(
                        "Instrumental %s %s%s-band magnitude: %.3f +/- %.3f [mag]",
                        method,
                        input_yaml["imageFilter"],
                        inverted_tag if method == "PSF" else "",
                        TargetPosition.at[idx, inst_col],
                        TargetPosition.at[idx, inst_err_col],
                    )

                    logging.info(
                        "Calibrated %s %s%s-band magnitude: %.3f +/- %.3f [mag]",
                        method,
                        input_yaml["imageFilter"],
                        inverted_tag if method == "PSF" else "",
                        TargetPosition.at[idx, cal_mag_col],
                        TargetPosition.at[idx, cal_err_col],
                    )
                if np.isfinite(cal_mag):
                    _cal_applied.append(
                        (method, float(image_zeropoint[method]["zeropoint"]))
                    )

            except Exception as e:
                log_exception(e)
                TargetPosition.at[idx, inst_col] = np.nan
                TargetPosition.at[idx, f"{inst_col}_err"] = np.nan
                TargetPosition.at[idx, f"{input_yaml['imageFilter']}_{method}"] = np.nan
                TargetPosition.at[idx, f"{input_yaml['imageFilter']}_{method}_err"] = (
                    np.nan
                )

        # ------------------------------------------------------------------
        # Propagate the difference-image systematic terms into the inverted
        # (fading-source) error columns.  The primary AP/PSF columns above
        # receive the SFFT kernel-model, flux-scale, and LPI background-infill
        # terms; the inverted measurements are separate fits on the same
        # difference image and would otherwise be reported as more precise.
        # These are fractional/systematic terms, folded in quadrature.
        # ------------------------------------------------------------------
        if PreformSubtraction and idx in TargetPosition.index:
            _ker_frac_inv = float(
                input_yaml.get("psf_kernel_model_err_frac", 0.0) or 0.0
            )
            _fscal_frac_inv = float(
                input_yaml.get("flux_scale_discrep_frac", 0.0) or 0.0
            )
            _inv_mag_sys = (2.5 / np.log(10.0)) * (
                max(_ker_frac_inv, 0.0) + max(_fscal_frac_inv, 0.0)
            )
            if "inst_inverted_err" in TargetPosition.columns:
                _iie = float(TargetPosition.at[idx, "inst_inverted_err"])
                if np.isfinite(_iie) and _inv_mag_sys > 0:
                    TargetPosition.at[idx, "inst_inverted_err"] = float(
                        np.hypot(_iie, _inv_mag_sys)
                    )
            _inv_flux = (
                float(TargetPosition.at[idx, "flux_PSF_inverted"])
                if "flux_PSF_inverted" in TargetPosition.columns
                else np.nan
            )
            if (
                np.isfinite(lpi_extra_flux_err)
                and np.isfinite(_inv_flux)
                and abs(_inv_flux) > 0
                and "inst_inverted_err" in TargetPosition.columns
            ):
                _iie = float(TargetPosition.at[idx, "inst_inverted_err"])
                if np.isfinite(_iie):
                    TargetPosition.at[idx, "inst_inverted_err"] = float(
                        np.hypot(
                            _iie,
                            (2.5 / np.log(10.0))
                            * float(lpi_extra_flux_err)
                            / abs(_inv_flux),
                        )
                    )
            if (
                np.isfinite(lpi_extra_flux_err)
                and "flux_AP_err_inverted" in TargetPosition.columns
            ):
                _fae = float(TargetPosition.at[idx, "flux_AP_err_inverted"])
                if np.isfinite(_fae):
                    TargetPosition.at[idx, "flux_AP_err_inverted"] = float(
                        np.hypot(_fae, float(lpi_extra_flux_err))
                    )

        # Close the section with an outcome line so the header always has a
        # result under it even when every method lacked a zeropoint.
        if _cal_applied:
            end_stage(
                "zero point applied to %s",
                ", ".join(f"{m} {z:.3f} mag" for m, z in _cal_applied),
            )
        else:
            log_result("[SKIP] no calibrated magnitudes produced")

        # =============================================================================
        # Other Transients Photometry (optional, default False)
        # Performs PSF + aperture photometry on other transient-like sources
        # from the SIMBAD variable-source query (SN*, No*, DN*, NL*, CV*, etc.)
        # =============================================================================
        _other_transients_df = None
        if input_yaml.get("do_other_transients", False):
            try:
                _transient_otypes = {"SN*", "No*", "DN*", "NL*", "CV*", "AM*", "DQ*"}
                _ot_sources = (
                    variable_sources[
                        variable_sources["OTYPE_opt"].isin(_transient_otypes)
                    ].copy()
                    if (
                        variable_sources is not None
                        and not variable_sources.empty
                        and "OTYPE_opt" in variable_sources.columns
                    )
                    else pd.DataFrame()
                )

                # Exclude the primary target (match by proximity within 3 px)
                if not _ot_sources.empty and "x_pix" in _ot_sources.columns:
                    _tx = float(input_yaml.get("target_x_pix", np.nan))
                    _ty = float(input_yaml.get("target_y_pix", np.nan))
                    if np.isfinite(_tx) and np.isfinite(_ty):
                        _dx = _ot_sources["x_pix"].astype(float).values - _tx
                        _dy = _ot_sources["y_pix"].astype(float).values - _ty
                        _dist = np.sqrt(_dx**2 + _dy**2)
                        _ot_sources = _ot_sources[_dist > 3.0].copy()

                if not _ot_sources.empty:
                    log_status(
                        border_msg(
                            f"Other transients: {len(_ot_sources)} sources found "
                            f"(types: {', '.join(sorted(_ot_sources['OTYPE_opt'].unique()))})"
                        )
                    )

                    _ot_results = []
                    for _, _ot_row in _ot_sources.iterrows():
                        _ot_x = float(_ot_row["x_pix"])
                        _ot_y = float(_ot_row["y_pix"])
                        _ot_name = str(_ot_row.get("MAIN_ID", ""))
                        _ot_otype = str(_ot_row.get("OTYPE_opt", ""))

                        if not (np.isfinite(_ot_x) and np.isfinite(_ot_y)):
                            continue
                        if not (
                            0 <= _ot_x < image.shape[1] and 0 <= _ot_y < image.shape[0]
                        ):
                            continue

                        _ot_df = pd.DataFrame({"x_pix": [_ot_x], "y_pix": [_ot_y]})

                        try:
                            _ot_ap = Aperture(
                                input_yaml=input_yaml,
                                image=image,
                            ).measure(
                                sources=_ot_df.copy(),
                                plot=False,
                                saveTarget=False,
                                background_rms=background_rms,
                                n_jobs=1,
                                mask=hardware_defects_mask,
                            )
                        except Exception as _ap_err:
                            logging.debug(
                                "Other transient AP failed for %s: %s",
                                _ot_name,
                                _ap_err,
                            )
                            _ot_ap = _ot_df.copy()

                        if not do_aperture_ONLY and epsf_model is not None:
                            # On forceconv=SCI the diff-image ePSF was
                            # convolved with the SFFT kernel realised at
                            # the primary target position; for a
                            # spatially-varying kernel it is only correct
                            # near that position.
                            _ker_xy = getattr(
                                epsf_model, "_autophot_sfft_kernel_xy", None
                            )
                            if _ker_xy is not None:
                                _dk = float(
                                    np.hypot(
                                        _ot_x - _ker_xy[0],
                                        _ot_y - _ker_xy[1],
                                    )
                                )
                                if _dk > 2.0 * max(float(ImageFWHM), 1.0):
                                    logging.warning(
                                        "Other transient at (%.1f, %.1f) is "
                                        "%.0f px from the SFFT kernel "
                                        "realisation (%.1f, %.1f): on a "
                                        "spatially-varying kernel the "
                                        "convolved PSF is only correct near "
                                        "the primary target - treat its PSF "
                                        "flux with care.",
                                        _ot_x,
                                        _ot_y,
                                        _dk,
                                        _ker_xy[0],
                                        _ker_xy[1],
                                    )
                            try:
                                _ot_psf = PSF(
                                    image=image,
                                    input_yaml=input_yaml,
                                    header=header,
                                ).fit(
                                    epsf_model=epsf_model,
                                    sources=_ot_df.copy(),
                                    plotTarget=False,
                                    is_target_fit=False,
                                    background_rms=background_rms,
                                    mask=hardware_defects_mask,
                                )
                            except Exception as _psf_err:
                                logging.debug(
                                    "Other transient PSF failed for %s: %s",
                                    _ot_name,
                                    _psf_err,
                                )
                                _ot_psf = _ot_df.copy()
                        else:
                            _ot_psf = _ot_df.copy()

                        _ot_record = {
                            "name": _ot_name,
                            "otype": _ot_otype,
                            "ra": float(_ot_row.get("RA", np.nan)),
                            "dec": float(_ot_row.get("DEC", np.nan)),
                            "x_pix": _ot_x,
                            "y_pix": _ot_y,
                            "mjd": input_yaml.get("MJD", np.nan),
                            "filter": input_yaml.get("imageFilter", ""),
                            "filename": input_yaml.get("base", ""),
                        }

                        for _method in ["AP", "PSF"]:
                            _src_df = _ot_ap if _method == "AP" else _ot_psf
                            _inst_col = f"inst_{input_yaml['imageFilter']}_{_method}"
                            _cal_col = f"{input_yaml['imageFilter']}_{_method}"
                            _inst_err_col = f"{_inst_col}_err"
                            _cal_err_col = f"{_cal_col}_err"

                            _inst_mag = (
                                float(_src_df.iloc[0][_inst_col])
                                if _inst_col in _src_df.columns
                                else np.nan
                            )
                            _inst_err = (
                                float(_src_df.iloc[0][_inst_err_col])
                                if _inst_err_col in _src_df.columns
                                else np.nan
                            )

                            _zp = np.nan
                            _zp_err = np.nan
                            if _method in image_zeropoint:
                                _zp = float(
                                    image_zeropoint[_method].get("zeropoint", np.nan)
                                )
                                _zp_err = float(
                                    image_zeropoint[_method].get(
                                        "zeropoint_error", np.nan
                                    )
                                )

                            _cal_mag = np.nan
                            _cal_err = np.nan
                            if np.isfinite(_inst_mag) and np.isfinite(_zp):
                                # Same convention as the primary and
                                # additional-target paths: unknown color
                                # pivots the correction to the median
                                # calibrator color, and the error budget
                                # carries the color systematic plus the
                                # image-level systematics.
                                _ot_zpi = image_zeropoint[_method]
                                _cal_mag = _inst_mag + _zp
                                _ot_terms = [
                                    t for t in (_inst_err, _zp_err) if np.isfinite(t)
                                ]
                                # Same rescaled-diff-aperture residual as the
                                # primary target calibration.
                                if _method == "AP":
                                    _ap_res, _ot_re = _ap_resid_terms(input_yaml)
                                    if _ap_res != 0.0:
                                        _cal_mag += _ap_res
                                        if _ot_re > 0:
                                            _ot_terms.append(_ot_re)
                                _o_slope = _finite_or(_ot_zpi.get("color_term"), 0.0)
                                _o_slope_err = _finite_or(
                                    _ot_zpi.get("color_term_error"), 0.0
                                )
                                _o_med = _finite_or(_ot_zpi.get("median_color"), 0.0)
                                _o_scat = _finite_or(_ot_zpi.get("color_scatter"), 0.0)
                                if (
                                    _ot_zpi.get("color1") is not None
                                    and _ot_zpi.get("color2") is not None
                                    and abs(_o_slope) > 1e-8
                                ):
                                    _cal_mag += _o_slope * _o_med
                                    _o_sys = float(
                                        np.hypot(
                                            abs(_o_slope) * _o_scat,
                                            abs(_o_slope_err) * abs(_o_med),
                                        )
                                    )
                                    if _o_sys > 0:
                                        _ot_terms.append(_o_sys)
                                _o_floor = float(
                                    (input_yaml.get("photometry") or {}).get(
                                        "systematic_error_floor_mag", 0.0
                                    )
                                )
                                if _o_floor > 0:
                                    _ot_terms.append(_o_floor)
                                _cal_err = (
                                    quadrature_add(_ot_terms) if _ot_terms else np.nan
                                )

                            _ot_record[f"inst_mag_{_method.lower()}"] = _inst_mag
                            _ot_record[f"inst_mag_{_method.lower()}_err"] = _inst_err
                            _ot_record[f"mag_{_method.lower()}"] = _cal_mag
                            _ot_record[f"mag_{_method.lower()}_err"] = _cal_err

                        if "SNR" in _ot_ap.columns:
                            _ot_record["snr_ap"] = float(_ot_ap.iloc[0]["SNR"])
                        if "flux_AP" in _ot_ap.columns:
                            _ot_record["flux_ap"] = float(_ot_ap.iloc[0]["flux_AP"])
                        if "flux_AP_err" in _ot_ap.columns:
                            _ot_record["flux_ap_err"] = float(
                                _ot_ap.iloc[0]["flux_AP_err"]
                            )

                        _ot_results.append(_ot_record)

                    if _ot_results:
                        _other_transients_df = pd.DataFrame(_ot_results)
                        _ot_csv_path = os.path.join(
                            write_dir,
                            f"OtherTransients_{input_yaml['base']}.csv",
                        )
                        _other_transients_df.to_csv(
                            _ot_csv_path,
                            index=False,
                            float_format="%.6f",
                        )
                        logging.info(
                            "Other transients photometry saved: %s (%d sources)",
                            _ot_csv_path,
                            len(_ot_results),
                        )
                    else:
                        logging.info(
                            "Other transients: no valid sources after filtering."
                        )
                else:
                    logging.info(
                        "Other transients: no transient-like sources found in variable_sources."
                    )
            except Exception as _ot_err:
                logging.warning("Other transients photometry failed: %s", _ot_err)

        # =============================================================================
        #          Detection Limits
        # =============================================================================
        InjectedLimit = np.nan
        InjectedLimitErr = np.nan
        _multi_snr_results = None
        if (
            TargetPosition.at[idx, "threshold"] < 5
            or TargetPosition.at[idx, "SNR"] < 5
            or get_LimitingMagnitude
        ):
            snr_val = TargetPosition.at[idx, "SNR"]
            begin_stage("Limiting magnitude (injection) near target")
            # Limits instance already created earlier for get_cutout
            try:
                # Use the full image for PSF calibration to avoid coordinate conversion issues
                image_for_limiting = image
                # Early bail-out when the target cutout cannot be extracted;
                # get_injected_limit re-cuts it internally, this only skips the
                # config/logging block below on a known failure.
                if (
                    target_cutout is None
                    and getDetectionLimits.get_cutout(image=image_for_limiting) is None
                ):
                    logging.warning(
                        "getCutout returned None; skipping detection limits."
                    )
                    InjectedLimit = np.nan
                else:
                    if "limiting_magnitude" not in input_yaml or not isinstance(
                        input_yaml.get("limiting_magnitude"), dict
                    ):
                        input_yaml["limiting_magnitude"] = {}
                    lim_cfg = input_yaml["limiting_magnitude"]
                    # Match injection/recovery to how the transient is measured:
                    # aperture-only -> AP; PSF path -> PSF (explicit EMCEE still allowed).
                    _rraw = lim_cfg.get("recovery_method", "auto")
                    _rlow = str(_rraw).strip().lower() if _rraw is not None else "auto"
                    if _rlow in (
                        "auto",
                        "default",
                        "match_transient",
                        "match_target",
                    ):
                        _res = "AP" if do_aperture_ONLY else "PSF"
                        lim_cfg["recovery_method"] = _res
                        logging.info(
                            "limiting_magnitude.recovery_method auto -> %s (transient path: %s)",
                            _res,
                            "aperture-only" if do_aperture_ONLY else "PSF",
                        )
                    beta_limit = float(lim_cfg.get("beta_limit", 0.5))
                    raw_initial_guess = lim_cfg.get("initial_guess", np.nan)
                    try:
                        initial_guess = (
                            np.nan
                            if raw_initial_guess is None
                            else float(raw_initial_guess)
                        )
                    except Exception as _e:
                        logging.debug(
                            "Could not parse limiting_magnitude.initial_guess "
                            "(%r); using NaN: %s",
                            raw_initial_guess,
                            _e,
                        )
                        initial_guess = np.nan
                    try:
                        beta_sigma = float(
                            flux_upper_limit(n=3.0, sigma=1.0, beta_p=float(beta_limit))
                        )
                        beta_sigma_str = f"{beta_sigma:.2f}"
                    except Exception as _e:
                        logging.debug(
                            "Could not convert beta_limit=%r to a sigma "
                            "equivalent: %s",
                            beta_limit,
                            _e,
                        )
                        beta_sigma_str = "unknown"
                    logging.info(
                        "Limiting mag config:\tbeta_limit=%g (~%s sigma), "
                        "completeness_target=%.2f, recovery_method=%s",
                        float(beta_limit),
                        beta_sigma_str,
                        float(lim_cfg.get("completeness_target", 0.5)),
                        str(lim_cfg.get("recovery_method", "auto")),
                    )
                    detection_snr_limit = lim_cfg.get("detection_limit", None)
                    if detection_snr_limit is None:
                        # Match the pipeline's own detection gate so the
                        # reported limit means "the magnitude at which this
                        # pipeline flags a detection".
                        try:
                            detection_snr_limit = float(detection_limit)
                        except (TypeError, ValueError):
                            detection_snr_limit = 3.0
                    # The target-position injection stream is legitimate
                    # only for a non-detection: a detected source's own flux
                    # occupies the pixel and injecting there would measure
                    # stacked sources, not depth.  Sub-threshold flux
                    # (including negative S/N) is the case the stream is for.
                    # The classification must be the pipeline's REAL
                    # detection decision, not the raw S/N: the AP/matched-
                    # filter rescue branches can promote a sub-threshold
                    # source to a detection (injecting on top of it would
                    # measure a divergent "additional flux to trip the
                    # gate", reported as a spuriously deep limit), and the
                    # vetoes demote marginal ones the other way.
                    _lim_inverted = False
                    try:
                        _lim_snr_ap = float(snr_val)
                        _lim_snr_psf = np.nan
                        if (
                            not do_aperture_ONLY
                            and "flux_PSF" in TargetPosition.columns
                            and "flux_PSF_err" in TargetPosition.columns
                            and np.isfinite(
                                TargetPosition.at[idx, "flux_PSF_err"]
                            )
                            and TargetPosition.at[idx, "flux_PSF_err"] > 0
                        ):
                            _lim_snr_psf = float(
                                np.abs(TargetPosition.at[idx, "flux_PSF"])
                                / TargetPosition.at[idx, "flux_PSF_err"]
                            )
                        _lim_det = {
                            # Same primary-SNR choice the output dict uses
                            # below (PSF preferred, AP fallback).
                            "snr": (
                                _lim_snr_psf
                                if np.isfinite(_lim_snr_psf)
                                else _lim_snr_ap
                            ),
                            "snr_ap": _lim_snr_ap,
                            "separation": (
                                separation
                                if "separation" in locals()
                                else np.nan
                            ),
                        }
                        for _col, _key in (
                            ("flux_PSF", "flux_psf"),
                            ("flux_AP", "flux_ap"),
                            ("reduced_chi2", "reduced_chi2"),
                            ("prob_detect", "prob_detect"),
                            ("mf_snr", "mf_snr"),
                            ("mf_z_eff", "mf_z_eff"),
                            ("mf_shape_w", "mf_shape_w"),
                            ("delta_chi2", "delta_chi2"),
                            ("empirical_p_false", "empirical_p_false"),
                            ("mf_map_snr", "mf_map_snr"),
                            ("mf_map_pfalse", "mf_map_pfalse"),
                            ("mf_map_nvalid", "mf_map_nvalid"),
                            ("mf_map_neff", "mf_map_neff"),
                            ("mf_map_zcal", "mf_map_zcal"),
                            ("mf_map_pfalse_lo", "mf_map_pfalse_lo"),
                            ("mf_map_pfalse_hi", "mf_map_pfalse_hi"),
                        ):
                            if _col in TargetPosition.columns:
                                _lim_det[_key] = float(
                                    TargetPosition.at[idx, _col]
                                )
                        _lim_inverted = bool(
                            "_inverted_fit" in TargetPosition.columns
                            and TargetPosition.at[idx, "_inverted_fit"]
                        )
                        _lim_target_nondet = not _decide_detection(
                            _lim_det,
                            input_yaml.get("photometry", {}) or {},
                            float(detection_snr_limit),
                            bool(do_aperture_ONLY),
                            _lim_inverted,
                        )
                    except Exception as _e:
                        logging.debug(
                            "_decide_detection failed for the limit-"
                            "injection target check; falling back to the "
                            "S/N comparison: %s",
                            _e,
                        )
                        try:
                            _lim_target_nondet = bool(
                                np.isfinite(snr_val)
                                and float(snr_val) < float(detection_snr_limit)
                            )
                        except Exception as _e2:
                            logging.debug(
                                "S/N fallback for the limit-injection "
                                "target check also failed: %s",
                                _e2,
                            )
                            _lim_target_nondet = None
                    # Method-matched measured flux at the target pixel
                    # (e-/s): the residual the target-stream depth must add
                    # back to its conditional crossing to form the
                    # total-flux bound.
                    _lim_rec_method = (
                        str(lim_cfg.get("recovery_method", "PSF"))
                        .strip()
                        .upper()
                    )
                    _lim_target_flux = np.nan
                    _lim_target_flux_err = np.nan
                    # Inverted-fit epochs carry a deliberately negative
                    # flux convention; a total-flux bound does not apply.
                    if not _lim_inverted:
                        try:
                            # Keep the residual on the recovery method's
                            # own flux scale; a mismatched scale is worse
                            # than no bound (NaN falls back to the
                            # conditional crossing / control median).
                            if (
                                _lim_rec_method in {"PSF", "EMCEE", "MCMC"}
                                and "flux_PSF" in TargetPosition.columns
                            ):
                                _lim_target_flux = float(
                                    TargetPosition.at[idx, "flux_PSF"]
                                )
                                if "flux_PSF_err" in TargetPosition.columns:
                                    _lim_target_flux_err = float(
                                        TargetPosition.at[idx, "flux_PSF_err"]
                                    )
                            elif (
                                _lim_rec_method == "AP"
                                and "flux_AP" in TargetPosition.columns
                            ):
                                _lim_target_flux = float(
                                    TargetPosition.at[idx, "flux_AP"]
                                )
                                if "flux_AP_err" in TargetPosition.columns:
                                    _lim_target_flux_err = float(
                                        TargetPosition.at[idx, "flux_AP_err"]
                                    )
                        except Exception as _e:
                            logging.debug(
                                "Could not read method-matched target flux "
                                "for the limit residual: %s",
                                _e,
                            )
                            _lim_target_flux = np.nan
                            _lim_target_flux_err = np.nan
                    _lim_target_snr = float(snr_val) if np.isfinite(snr_val) else np.nan
                    # Injection needs a PSF-shaped stamp even for aperture-only
                    # recovery; when no empirical ePSF was built (build failure
                    # or too few PSF stars), substitute an analytic Moffat at
                    # the measured FWHM so the limit is still measured.
                    epsf_for_injection = epsf_model
                    if epsf_for_injection is None:
                        try:
                            epsf_for_injection = _analytic_psf_for_injection(
                                float(input_yaml.get("fwhm", 3.0))
                            )
                            if epsf_for_injection is not None:
                                logging.info(
                                    "Limiting magnitude: no ePSF model; injecting "
                                    "with analytic Moffat PSF (FWHM=%.2f px).",
                                    float(input_yaml.get("fwhm", 3.0)),
                                )
                        except Exception as _e:
                            logging.debug(
                                "Could not prepare ePSF model for "
                                "injection; analytic PSF fallback may "
                                "apply: %s",
                                _e,
                            )
                            epsf_for_injection = None
                    if epsf_for_injection is not None:
                        # Use a zeropoint consistent with the recovery/photometry method.
                        # - AP recovery -> AP zeropoint (if available)
                        # - PSF/EMCEE recovery -> PSF zeropoint preferred, else fall back to AP
                        rec_method = (
                            str(lim_cfg.get("recovery_method", "PSF")).strip().upper()
                        )
                        if rec_method in {"MCMC", "EMCEE"}:
                            rec_method = "EMCEE"
                        if rec_method in {"PSF", "EMCEE"}:
                            if (
                                "PSF" in image_zeropoint
                                and "zeropoint" in image_zeropoint["PSF"]
                            ):
                                zeropoint = image_zeropoint["PSF"]["zeropoint"]
                            elif (
                                "AP" in image_zeropoint
                                and "zeropoint" in image_zeropoint["AP"]
                            ):
                                zeropoint = image_zeropoint["AP"]["zeropoint"]
                            else:
                                zeropoint = None
                        else:
                            if (
                                "AP" in image_zeropoint
                                and "zeropoint" in image_zeropoint["AP"]
                            ):
                                zeropoint = image_zeropoint["AP"]["zeropoint"]
                            elif (
                                "PSF" in image_zeropoint
                                and "zeropoint" in image_zeropoint["PSF"]
                            ):
                                zeropoint = image_zeropoint["PSF"]["zeropoint"]
                            else:
                                zeropoint = None
                        logging.info(
                            "Performing artificial source injection (beta_limit=%.3f, snr_gate=%s)",
                            float(beta_limit),
                            (
                                "off"
                                if detection_snr_limit is None
                                else str(detection_snr_limit)
                            ),
                        )
                        # For consistency, run injection directly on the full image.
                        # Injection is centred on the supplied target position:
                        # the limit must describe depth where the source was
                        # requested, not wherever the PSF centroid converged.
                        _lp_x = float(TargetPosition.at[idx, "x_pix"])
                        _lp_y = float(TargetPosition.at[idx, "y_pix"])
                        if not (np.isfinite(_lp_x) and np.isfinite(_lp_y)):
                            _lp_x = float(TargetPosition.at[idx, "x_fit"])
                            _lp_y = float(TargetPosition.at[idx, "y_fit"])
                            logging.info(
                                "Limiting magnitude: input position is NaN; "
                                "falling back to fitted position (%.2f, %.2f) for injection.",
                                _lp_x,
                                _lp_y,
                            )
                        lim_pos = (_lp_x, _lp_y)
                        # The fitted position still gets marked on the
                        # diagnostic plot so a drifted centroid stays visible
                        # next to the requested position.
                        _lf_x = float(TargetPosition.at[idx, "x_fit"])
                        _lf_y = float(TargetPosition.at[idx, "y_fit"])
                        _lim_fitted_position = (
                            (_lf_x, _lf_y)
                            if (np.isfinite(_lf_x) and np.isfinite(_lf_y))
                            else None
                        )
                        _lim_avoid_positions = []
                        for _a in _additional_targets_for_fit or []:
                            _ax = _a.get("x_pix", np.nan)
                            _ay = _a.get("y_pix", np.nan)
                            if np.isfinite(_ax) and np.isfinite(_ay):
                                _lim_avoid_positions.append((float(_ax), float(_ay)))
                        # A GriddedPSFModel selects the ePSF cell from the
                        # (x_0, y_0) passed to evaluate(), but the injection
                        # machinery renders on cutout-local coordinates - pin
                        # the model to the local PSF at the target's detector
                        # position (spatial variation across the cutout is
                        # negligible).
                        try:
                            from photutils.psf import GriddedPSFModel as _GPM_inj

                            if isinstance(epsf_for_injection, _GPM_inj):
                                from ..photometry.psf import epsf_at_position

                                epsf_for_injection = epsf_at_position(
                                    epsf_for_injection,
                                    float(lim_pos[0]),
                                    float(lim_pos[1]),
                                )
                                logging.info(
                                    "Limiting magnitude: pinned gridded ePSF "
                                    "to local PSF at detector (%.1f, %.1f).",
                                    float(lim_pos[0]),
                                    float(lim_pos[1]),
                                )
                        except Exception as _pin_exc:
                            logging.debug("Gridded ePSF pinning skipped: %s", _pin_exc)
                        lim_rms = background_rms
                        # Limiting-magnitude injection uses the same image used for target
                        # measurement by default (including any local DC bias/lift applied by
                        # background.remove_local_surface in shifted-mean mode).
                        #
                        # Optional expert toggle: revert that lift for injection/recovery to
                        # measure depth on the raw (unshifted) image scale.
                        # NaN-fill defects (saturated pixels, streaks, trails, detected sources)
                        # so that injection site filtering and recovery photometry treat them
                        # as invalid.  Use a copy to avoid mutating the shared image array.
                        # For difference images: do NOT mask detected sources (use hardware_defects_mask
                        # which excludes the source mask). Properly subtracted diff images should have
                        # no sources, so we want to inject in those regions too.
                        # PreformSubtraction is the authoritative flag: it is
                        # True only while `image`/`fpath` hold the difference
                        # product (reset to False on the zero-image fallback),
                        # and None when the subtraction section never ran.
                        # The filename check remains as a fallback for that
                        # None case (e.g. a user-supplied difference image),
                        # but a file merely named diff_* while the flag is
                        # False does NOT flip the mask policy on its own.
                        if PreformSubtraction is None:
                            # The subtraction section never ran (early exit
                            # or an exception path that skipped it): fall
                            # back to the filename convention.
                            is_diff_image = "diff_" in os.path.basename(str(fpath))
                            if is_diff_image:
                                logging.warning(
                                    "Limiting magnitude: difference image "
                                    "inferred from filename only "
                                    "(PreformSubtraction was never set); "
                                    "check this is really a subtraction "
                                    "product."
                                )
                        else:
                            is_diff_image = bool(PreformSubtraction)
                            if not is_diff_image and "diff_" in os.path.basename(str(fpath)):
                                logging.debug(
                                    "Limiting magnitude: filename suggests a "
                                    "difference image but PreformSubtraction "
                                    "is False; treating as a science frame."
                                )
                        if is_diff_image:
                            # Copy at float32 precision then mask in place - avoids creating a
                            # temporary float64 intermediate that np.where().astype() would produce.
                            # np.array(copy=True) is required: asarray returns the same
                            # buffer when image is already float32, and the NaN fill
                            # below would then corrupt the shared science image.
                            image_for_limits = np.array(
                                image, dtype=np.float32, copy=True
                            )
                            image_for_limits[hardware_defects_mask] = np.nan
                            logging.info(
                                "Limiting magnitude: using hardware_defects_mask (no source masking) for difference image."
                            )
                        else:
                            # Use hardware_defects_mask (not defects_mask) for injection.
                            # defects_mask includes the source mask which can cover 39%+
                            # of the image.  With a 7px aperture (~154 pixels), the
                            # probability of a NaN-free aperture is (0.61)^154 ~ 0,
                            # so every candidate site fails _filter_aperture_validity.
                            # hardware_defects_mask covers only true hardware defects
                            # (NaN, zeros, saturation, bleed, satellite trails).
                            # The injection site filters already reject bright sources
                            # via _filter_pixel_statistics.
                            image_for_limits = np.array(
                                image, dtype=np.float32, copy=True
                            )
                            image_for_limits[hardware_defects_mask] = np.nan
                            _src_frac = (
                                float(np.mean(defects_mask & ~hardware_defects_mask))
                                if defects_mask is not None
                                else 0.0
                            )
                            logging.info(
                                "Limiting magnitude: using hardware_defects_mask for injection "
                                "(source mask excluded: %.1f%% of pixels would have been NaN).",
                                _src_frac * 100.0,
                            )
                        # Site mask must match the NaN-fill policy above:
                        # _full_src_defects carries the source mask built on
                        # the science frame, and on a difference image every
                        # candidate aperture overlaps a footprint left by flux
                        # the subtraction removed, so masked_sites vetoes all
                        # sites and the completeness curve comes out empty.
                        _lim_site_mask = (
                            hardware_defects_mask
                            if is_diff_image
                            else _full_src_defects
                        )
                        try:
                            lim_cfg_local = input_yaml.get("limiting_magnitude") or {}
                            revert_lift = bool(
                                lim_cfg_local.get(
                                    "revert_target_dc_bias_for_injection", False
                                )
                            )
                        except Exception as _e:
                            logging.debug(
                                "Could not read "
                                "revert_target_dc_bias_for_injection; "
                                "using False: %s",
                                _e,
                            )
                            revert_lift = False
                        if revert_lift:
                            try:
                                if (
                                    "local_cutout_nonneg_lift" in locals()
                                    and "local_cutout_box" in locals()
                                    and np.isfinite(local_cutout_nonneg_lift)
                                    and float(local_cutout_nonneg_lift) != 0.0
                                    and isinstance(local_cutout_box, (tuple, list))
                                    and len(local_cutout_box) == 4
                                ):
                                    y0b, y1b, x0b, x1b = [
                                        int(v) for v in local_cutout_box
                                    ]
                                    if (
                                        0 <= y0b < y1b <= image.shape[0]
                                        and 0 <= x0b < x1b <= image.shape[1]
                                    ):
                                        # Start from the already defect-NaN-filled array so
                                        # the DC-bias revert doesn't lose the defects mask.
                                        image_for_limits = np.asarray(
                                            image_for_limits, dtype=np.float32
                                        ).copy()
                                        image_for_limits[y0b:y1b, x0b:x1b] = (
                                            image_for_limits[y0b:y1b, x0b:x1b]
                                            - float(local_cutout_nonneg_lift)
                                        )
                                        logging.info(
                                            "Limiting magnitude: reverted local target DC bias (+%.6g) for injection box %s "
                                            "(limiting_magnitude.revert_target_dc_bias_for_injection=True).",
                                            float(local_cutout_nonneg_lift),
                                            str(local_cutout_box),
                                        )
                            except Exception as _e:
                                logging.debug(
                                    "DC-bias revert for the injection box "
                                    "failed; using the measured image "
                                    "as-is: %s",
                                    _e,
                                )
                                image_for_limits = image

                        # Consistent with target photometry (see recovery_method auto above):
                        # allow negative annulus medians (do not floor to 0) during
                        # injection/recovery measurements.
                        _old_enforce_nn_lim = None
                        try:
                            _old_enforce_nn_lim = bool(
                                (input_yaml.get("photometry") or {}).get(
                                    "enforce_nonnegative_local_background", False
                                )
                            )
                            if (
                                "photometry" not in input_yaml
                                or input_yaml["photometry"] is None
                            ):
                                input_yaml["photometry"] = {}
                            input_yaml["photometry"][
                                "enforce_nonnegative_local_background"
                            ] = False
                            lim_cfg_local = input_yaml.get("limiting_magnitude") or {}
                            snr_thresholds = lim_cfg_local.get("snr_thresholds", [3.0])

                            if len(snr_thresholds) > 1 and lim_cfg_local.get(
                                "report_all_limits", False
                            ):
                                multi_snr_results = (
                                    getDetectionLimits.get_injected_limits_multi_snr(
                                        image_for_limits,
                                        initialGuess=initial_guess,
                                        snr_thresholds=snr_thresholds,
                                        detection_cutoff=beta_limit,
                                        position=lim_pos,
                                        epsf_model=epsf_for_injection,
                                        background_rms=lim_rms,
                                        zeropoint=zeropoint,
                                        plot=True,
                                        n_jobs=lim_n_jobs,
                                        image_zeropoint=image_zeropoint,
                                        avoid_positions=_lim_avoid_positions,
                                        fitted_position=_lim_fitted_position,
                                        mask=_lim_site_mask,
                                        target_is_nondetection=_lim_target_nondet,
                                        target_flux=_lim_target_flux,
                                        target_flux_err=_lim_target_flux_err,
                                        target_snr=_lim_target_snr,
                                        mf_map=mf_snr_map,
                                        mf_map_kernel=mf_map_kernel,
                                        mf_map_resel_area=mf_map_resel_area,
                                        mf_map_edge=mf_map_edge,
                                        mf_map_factor=mf_map_factor,
                                        mf_map_mask=mf_map_mask,
                                    )
                                )

                                # Primary limit matches the detection gate when
                                # that threshold was evaluated (SNT convention);
                                # otherwise prefer 3sigma, then the first valid.
                                _det_key = None
                                try:
                                    _det_key = f"snr_{float(detection_limit)}"
                                except (TypeError, ValueError):
                                    _det_key = None
                                _lim_entry = None
                                if _det_key in multi_snr_results and multi_snr_results[
                                    _det_key
                                ].get("valid", False):
                                    _lim_entry = multi_snr_results[_det_key]
                                elif (
                                    "snr_3.0" in multi_snr_results
                                    and multi_snr_results["snr_3.0"].get("valid", False)
                                ):
                                    _lim_entry = multi_snr_results["snr_3.0"]
                                elif len(multi_snr_results) > 0:
                                    _lim_entry = next(
                                        (
                                            v
                                            for k, v in multi_snr_results.items()
                                            if k.startswith("snr_")
                                            and v.get("valid", False)
                                        ),
                                        None,
                                    )
                                if _lim_entry is not None:
                                    InjectedLimit = _lim_entry.get(
                                        "limiting_mag", np.nan
                                    )
                                    InjectedLimitErr = _lim_entry.get(
                                        "limiting_mag_err", np.nan
                                    )

                                # Store multi-SNR results for CALIB file output (deferred until output dict exists)
                                _multi_snr_results = multi_snr_results

                            else:
                                # Use single-SNR function for backward compatibility.
                                # _return_details also yields the m50 uncertainty
                                # (interpolation + site-bootstrap), which was
                                # previously computed then discarded.
                                _lim_details = getDetectionLimits.get_injected_limit(
                                    image_for_limits,
                                    initialGuess=initial_guess,
                                    detection_limit=detection_snr_limit,
                                    detection_cutoff=beta_limit,
                                    position=lim_pos,
                                    epsf_model=epsf_for_injection,
                                    background_rms=lim_rms,
                                    zeropoint=zeropoint,
                                    plot=True,
                                    n_jobs=lim_n_jobs,
                                    image_zeropoint=image_zeropoint,
                                    _return_details=True,
                                    avoid_positions=_lim_avoid_positions,
                                    fitted_position=_lim_fitted_position,
                                    mask=_lim_site_mask,
                                    target_is_nondetection=_lim_target_nondet,
                                    target_flux=_lim_target_flux,
                                    target_flux_err=_lim_target_flux_err,
                                    target_snr=_lim_target_snr,
                                    mf_map=mf_snr_map,
                                    mf_map_kernel=mf_map_kernel,
                                    mf_map_resel_area=mf_map_resel_area,
                                    mf_map_edge=mf_map_edge,
                                    mf_map_factor=mf_map_factor,
                                    mf_map_mask=mf_map_mask,
                                )
                                if isinstance(_lim_details, dict):
                                    InjectedLimit = float(
                                        _lim_details.get("inject_lmag", np.nan)
                                    )
                                    InjectedLimitErr = float(
                                        _lim_details.get("inject_lmag_err", np.nan)
                                    )
                                else:
                                    InjectedLimit = float(_lim_details)
                                    InjectedLimitErr = np.nan
                        finally:
                            if _old_enforce_nn_lim is not None:
                                try:
                                    input_yaml["photometry"][
                                        "enforce_nonnegative_local_background"
                                    ] = bool(_old_enforce_nn_lim)
                                except Exception as _e:
                                    logging.debug(
                                        "Could not restore "
                                        "enforce_nonnegative_local_background "
                                        "after limiting-magnitude run; "
                                        "config left overridden: %s",
                                        _e,
                                    )
                        # Recompute aperture beta with the same n used in injection trials
                        # (limits._injection_worker passes beta_n=3.0 into beta_aperture). Do not
                        # use photometry.detection_limit here: that is a separate pipeline gate and
                        # would make stored beta disagree with the limiting-magnitude experiment.
                        # Note: recovery_method PSF gates trials on fit SNR, but beta_aperture is
                        # still computed with n=3 for diagnostics/completeness plots.
                        if np.isfinite(InjectedLimit):
                            try:
                                target_beta = float(
                                    beta_aperture(
                                        n=float(BETA_APERTURE_SIGMA_N),
                                        flux_aperture=float(
                                            TargetPosition["flux_AP"].iloc[0]
                                        ),
                                        sigma=float(TargetPosition["noiseSky"].iloc[0]),
                                        npix=float(TargetPosition["area"].iloc[0]),
                                        noise_factor=(
                                            float(
                                                TargetPosition["noise_factor"].iloc[0]
                                            )
                                            if "noise_factor" in TargetPosition.columns
                                            else 1.0
                                        ),
                                    )
                                )
                            except Exception as _e:
                                logging.debug(
                                    "Injection-consistent beta_aperture "
                                    "recompute failed; keeping earlier "
                                    "value: %s",
                                    _e,
                                )
            except Exception as e:
                log_exception(e)
                InjectedLimit = np.nan
                InjectedLimitErr = np.nan
            if not np.isfinite(InjectedLimit):
                log_result("[SKIP] no limiting magnitude produced")

        # =============================================================================
        # Empirical uncertainty calibration (from injection/recovery trials)
        # =============================================================================
        # The limiting-magnitude machinery measures the same recovery estimator
        # on injected sources; the z-score scatter of (measured - true)/sigma
        # tells us whether the reported errors are honest.  Apply the factor to
        # the matching method's error columns on TargetPosition so everything
        # downstream (SNR, detection flag, output CSV) is consistent.
        _uncal_factor_applied = np.nan
        _uncal_applied = False
        _uncal_nsrc = 0
        _uncal_zstd = np.nan
        _uncal_res = None
        try:
            _uncal_info = getattr(getDetectionLimits, "last_uncal", None)
            _lim_cfg_uncal = input_yaml.get("limiting_magnitude") or {}
            if _uncal_info is not None and bool(
                _lim_cfg_uncal.get("uncal_apply", True)
            ):
                _uncal_res = _uncal_info.get("result")
                _uncal_method = str(_uncal_info.get("method", "PSF"))
                _uncal_factor = float(getattr(_uncal_res, "calibration_factor", np.nan))
                _uncal_nsrc = int(getattr(_uncal_res, "n_sources", 0) or 0)
                _uncal_zstd = float(getattr(_uncal_res, "z_mad_std", np.nan))
                _uncal_min = int(_lim_cfg_uncal.get("uncal_min_sources", 30))
                _uncal_clip = _lim_cfg_uncal.get("uncal_factor_clip", [0.5, 2.0])
                _clip_lo, _clip_hi = float(_uncal_clip[0]), float(_uncal_clip[1])
                # Shrinking errors (factor < 1) is only safe when the
                # post-scaling 2-sigma coverage stays acceptable: a uniform
                # error overestimate shrinks cleanly, but a compressed-core /
                # heavy-tail z distribution (structured-background injection
                # sites) would leave the tails further outside the smaller
                # errors - the harmful direction.  The shrink_safe flag is
                # computed on the raw z-scores in calibrate_uncertainties.
                _uncal_shrink_ok = bool(
                    getattr(_uncal_res, "shrink_safe", False)
                ) or _uncal_factor >= 1.0
                _uncal_ok = (
                    _uncal_res is not None
                    and _uncal_nsrc >= _uncal_min
                    and np.isfinite(_uncal_factor)
                    and _clip_lo <= _uncal_factor <= _clip_hi
                    and _uncal_shrink_ok
                )
                if (
                    not _uncal_shrink_ok
                    and _uncal_res is not None
                    and _uncal_nsrc >= _uncal_min
                    and np.isfinite(_uncal_factor)
                    and _clip_lo <= _uncal_factor <= _clip_hi
                ):
                    logging.warning(
                        "Uncertainty calibration REFUSED: factor %.3f < 1 would "
                        "shrink errors, but post-scaling 2-sigma coverage %.2f "
                        "is below the acceptance floor - the z-scores are a "
                        "compressed-core/heavy-tail mixture, not a uniform "
                        "error overestimate. Errors left unscaled.",
                        _uncal_factor,
                        float(
                            getattr(
                                _uncal_res, "fraction_within_2sigma_scaled", np.nan
                            )
                        ),
                    )
                if _uncal_ok:
                    from ..analysis.uncertainty_calibration import scale_error_columns

                    _scaled = scale_error_columns(
                        TargetPosition,
                        _uncal_factor,
                        _uncal_method,
                        input_yaml["imageFilter"],
                    )
                    # Additional targets share the same image noise model;
                    # their calibrated mag errors are recomputed downstream
                    # from the (now scaled) inst_*_err columns.
                    if _additional_targets_fit_results is not None:
                        scale_error_columns(
                            _additional_targets_fit_results,
                            _uncal_factor,
                            _uncal_method,
                            input_yaml["imageFilter"],
                        )
                    if _scaled:
                        _uncal_factor_applied = _uncal_factor
                        _uncal_applied = True
                        logging.log(
                            STATUS,
                            "Uncertainty calibration: scaled %d error columns "
                            "(%s) by factor %.3f from %d injection trials.",
                            len(_scaled),
                            _uncal_method,
                            _uncal_factor,
                            _uncal_nsrc,
                        )
                elif _uncal_res is not None:
                    logging.info(
                        "Uncertainty calibration not applied: factor=%.3f, "
                        "n=%d (min %d, clip %s)",
                        _uncal_factor,
                        _uncal_nsrc,
                        _uncal_min,
                        _uncal_clip,
                    )
        except Exception as _uncal_exc:
            logging.debug("Uncertainty calibration application skipped: %s", _uncal_exc)

        # =============================================================================
        # Save Output
        # =============================================================================

        # Pull the aperture worker's failure reason into the flag list so the
        # reported failure mode is visible in the CSV (e.g.
        # "annulus_too_many_nans") and not only in the log.
        if "fail_reason" in TargetPosition.columns:
            _fr = str(TargetPosition.at[idx, "fail_reason"] or "")
            if (
                _fr
                and _fr.lower() not in ("nan", "none")
                and _fr not in _target_phot_flags
            ):
                _target_phot_flags.append(_fr)

        #  Initialize Output Dictionary
        output = {
            # More descriptive than the full FITS path:
            # `filename` is the FITS stem used in our standardized output names.
            "filename": input_yaml["base"],
            # Keep full path for downstream code that needs to locate plot files.
            "filename_path": fpath,
            # Time objects stringify to the raw MJD value in the CSV; the
            # ISO datetime string is what a "date" column should carry.
            "date": date.iso[0],
            "mjd": date_mjd,
            "telescope": telescope,
            "instrument": instrument,
            "image_fwhm": ImageFWHM,
            "airmass": airmass,
            "exposure_time": input_yaml["exposure_time"],
            "filter": input_yaml["imageFilter"],
            "xpix": TargetPosition.at[idx, "x_fit"],
            "ypix": TargetPosition.at[idx, "y_fit"],
            "ra": fitted_ra_deg,
            "dec": fitted_dec_deg,
            "xpix_err": (
                TargetPosition.at[idx, "x_fit_err"]
                if "x_fit_err" in TargetPosition.columns
                else np.nan
            ),
            "ypix_err": (
                TargetPosition.at[idx, "y_fit_err"]
                if "y_fit_err" in TargetPosition.columns
                else np.nan
            ),
            "snr": TargetPosition.at[idx, "SNR"],
            "SNR_AP": float(TargetPosition.at[idx, "SNR"]),
            "SNR_PSF": (
                float(
                    np.abs(
                        TargetPosition.at[idx, "flux_PSF"]
                    )  # Use absolute flux for SNR
                    / TargetPosition.at[idx, "flux_PSF_err"]
                )
                if not do_aperture_ONLY
                and "flux_PSF" in TargetPosition.columns
                and "flux_PSF_err" in TargetPosition.columns
                and TargetPosition.at[idx, "flux_PSF_err"] > 0
                and np.isfinite(TargetPosition.at[idx, "flux_PSF_err"])
                else np.nan
            ),
            "threshold": TargetPosition["threshold"].iloc[0],
            "target_fwhm": target_fwhm,
            "fwhm_psf": (
                float(TargetPosition["fwhm_psf"].iloc[0])
                if not do_aperture_ONLY and "fwhm_psf" in TargetPosition.columns
                else np.nan
            ),
            # Which PSF model was used: epsf / gridded-epsf-NxM (possibly
            # -understaffed) / analytic-moffat / none.
            "psf_model": psf_model_kind,
            # ePSF vetting cuts skipped/relaxed to keep the pool (the
            # PSFNCUTR card in the PSF FITS header).  These relaxations
            # never enter the quality_flags bitmask; the column makes the
            # largest degradation channel visible to CSV consumers.
            "psf_relaxed_cuts": (
                len(getattr(_psf_builder, "psf_relaxed_cuts", None) or [])
                if "_psf_builder" in locals()
                else 0
            ),
            "separation": separation if "separation" in locals() else np.nan,
            "beta": target_beta,
            # Limiting magnitude in the instrumental-magnitude system.
            # Downstream plotting/lightcurve code converts to apparent magnitude by adding
            # the selected band/method zeropoint (single zeropoint application).
            "limiting_inst_mag": (
                float(InjectedLimit) if np.isfinite(InjectedLimit) else np.nan
            ),
            "limiting_inst_mag_err": (
                float(InjectedLimitErr) if np.isfinite(InjectedLimitErr) else np.nan
            ),
            "PreformSubtractioned": bool(PreformSubtraction),
            "etime": time.time() - start,
            # Fraction of the target measurement region (and of the
            # background annulus) excluded by the delivered target mask or
            # non-finite data.  Near-unity values mean the fit ran on almost
            # no usable pixels and the photometry is unreliable.
            "target_mask_frac": _target_mask_frac,
            "target_annulus_mask_frac": _target_annulus_mask_frac,
            # Background-estimation provenance: sparse mesh retries and flat
            # fallbacks change the meaning of the delivered RMS and must not
            # be discoverable only by parsing the log.
            "background_method": background_method,
            "background_fallback": background_fallback,
            "background_sparse_nodes": background_sparse_nodes,
            "background_residual_sigma": background_residual_sigma,
            "background_residual_ratio": background_residual_ratio,
            # Semicolon-separated quality tokens (mask relaxations, aperture
            # fail reasons) so a compromised epoch is visible without
            # parsing the log.
            "photometry_flags": "; ".join(_target_phot_flags),
            # Subtraction provenance: which estimator produced the epoch,
            # its assessed quality, the flux-scale evidence and the
            # alignment verification source.  Empty strings for
            # non-subtraction epochs; the lightcurve assembler warns on
            # mixed or capped values.
            "sub_backend": str(input_yaml.get("_sub_backend", "") or ""),
            "diff_quality": str(input_yaml.get("_sub_diffqual", "") or ""),
            "flux_scale_src": str(input_yaml.get("_sub_fscalsrc", "") or ""),
            "align_verification": str(
                input_yaml.get("_sub_aligvsrc", "") or ""
            ),
        }
        output.update(
            {
                "mag_ap": np.nan,
                "mag_ap_err": np.nan,
                "mag_psf": np.nan,
                "mag_psf_err": np.nan,
                "inst_mag_ap": np.nan,
                "inst_mag_ap_err": np.nan,
                "inst_mag_psf": np.nan,
                "inst_mag_psf_err": np.nan,
                "zp_ap": np.nan,
                "zp_ap_err": np.nan,
                "zp_ap_neff": np.nan,
                "zp_psf": np.nan,
                "zp_psf_err": np.nan,
                "zp_psf_neff": np.nan,
                "zp_ap_psf_offset": np.nan,
                "zp_ap_psf_offset_err": np.nan,
                "zp_ref": "",
                "magsys": "",
            }
        )

        # Zeropoint matching the injection recovery method, used by the
        # multi-SNR limit columns below and the CALIB-file comments further
        # down.  result['limiting_mag'] is instrumental; downstream consumers
        # (lightcurve.py) treat limiting_mag_*s2n columns as APPARENT
        # magnitudes, so they must carry the method-matched zeropoint or NaN --
        # never the raw instrumental value.
        try:
            _lm_rec = (
                str(
                    (input_yaml.get("limiting_magnitude") or {}).get(
                        "recovery_method", "PSF"
                    )
                )
                .strip()
                .upper()
            )
        except Exception as _e:
            logging.debug(
                "Could not parse limiting_magnitude.recovery_method; "
                "using PSF: %s",
                _e,
            )
            _lm_rec = "PSF"
        if _lm_rec in {"AUTO", "DEFAULT", "MATCH_TRANSIENT", "MATCH_TARGET"}:
            _lm_rec = "AP" if do_aperture_ONLY else "PSF"
        _lm_prim = "PSF" if _lm_rec in {"PSF", "EMCEE", "MCMC"} else "AP"
        _lm_alt = "AP" if _lm_prim == "PSF" else "PSF"
        _lm_zp = np.nan
        # AP-recovery limits are measured through the rescaled diff aperture;
        # the residual puts the recovered inst flux on the ZP_AP aperture
        # scale.  PSF recovery is total-flux and needs nothing.
        _lm_resid = _ap_resid_terms(input_yaml)[0] if _lm_prim == "AP" else 0.0
        if isinstance(image_zeropoint, dict):
            for _mi, _mkey in enumerate((_lm_prim, _lm_alt)):
                _zpv = (image_zeropoint.get(_mkey) or {}).get("zeropoint")
                try:
                    _zpv = float(_zpv)
                except (TypeError, ValueError):
                    _zpv = np.nan
                if np.isfinite(_zpv):
                    _lm_zp = _zpv
                    if _mi == 1:
                        # Cross-method fallback: convert between the
                        # aperture (ZP_AP) and total (ZP_PSF) scales -
                        # they differ by ~ap_corr.  Same convention as
                        # the limiting_mag conversion below.
                        _lm_apc = float(
                            input_yaml.get("aperture_correction", 0.0) or 0.0
                        )
                        if not np.isfinite(_lm_apc):
                            _lm_apc = 0.0
                        _lm_zp = _zpv - _lm_apc if _mkey == "AP" else _zpv + _lm_apc
                    break

        # Store multi-SNR limiting magnitude results (deferred from earlier computation)
        if _multi_snr_results is not None:
            output["multi_snr_limits"] = _multi_snr_results

            for key, result in _multi_snr_results.items():
                if key.startswith("snr_") and result.get("valid", False):
                    snr = result.get("snr_threshold", np.nan)
                    lim_mag = result.get("limiting_mag", np.nan)
                    if np.isfinite(snr) and np.isfinite(lim_mag):
                        apparent_mag = (
                            lim_mag + _lm_zp + _lm_resid
                            if np.isfinite(_lm_zp)
                            else np.nan
                        )
                        column_name = f"limiting_mag_{snr:.0f}s2n"
                        output[column_name] = apparent_mag

        # Provide lowercase aliases for downstream tools (e.g. lightcurve.py) that
        # expect snake_case columns.
        try:
            output["snr_ap"] = float(output.get("SNR_AP", np.nan))
        except Exception as _e:
            logging.debug("Could not alias SNR_AP to snr_ap: %s", _e)
            output["snr_ap"] = np.nan
        try:
            output["snr_psf"] = float(output.get("SNR_PSF", np.nan))
        except Exception as _e:
            logging.debug("Could not alias SNR_PSF to snr_psf: %s", _e)
            output["snr_psf"] = np.nan

        # Update generic snr column to use the SNR from the primary photometry
        # method (PSF when available, AP otherwise).  Using max(PSF, AP) creates
        # a positive bias: the max of two noisy estimates is systematically high,
        # pushing marginal non-detections above the detection threshold.  This
        # causes noisy magnitude measurements to be classified as detections
        # instead of upper limits, producing scatter in low-S/N lightcurves.
        # IMPORTANT: This must happen BEFORE the detection flag computation below
        try:
            snr_ap = output.get("snr_ap", np.nan)
            snr_psf = output.get("snr_psf", np.nan)
            if not do_aperture_ONLY and np.isfinite(snr_psf):
                output["snr"] = snr_psf
            else:
                output["snr"] = snr_ap
        except Exception as _e:
            logging.debug(
                "Could not select the primary S/N column: %s", _e
            )

        # --- Extract flux values BEFORE detection flag computation ---
        # The detection flag below needs flux_psf, flux_ap, and reduced_chi2;
        # pull them out of TargetPosition first.
        try:
            if "flux_AP" in TargetPosition.columns:
                output["flux_ap"] = float(TargetPosition.at[idx, "flux_AP"])
            if "flux_AP_err" in TargetPosition.columns:
                output["flux_ap_err"] = float(TargetPosition.at[idx, "flux_AP_err"])
            if "flux_PSF" in TargetPosition.columns:
                output["flux_psf"] = float(TargetPosition.at[idx, "flux_PSF"])
            if "flux_PSF_err" in TargetPosition.columns:
                output["flux_psf_err"] = float(TargetPosition.at[idx, "flux_PSF_err"])
            # Matched-filter amplitude cross-check (subtraction epochs):
            # same V_D-weighted flux estimator the detection map uses.
            if "flux_MF" in TargetPosition.columns:
                output["flux_mf"] = float(TargetPosition.at[idx, "flux_MF"])
            if "flux_MF_err" in TargetPosition.columns:
                output["flux_mf_err"] = float(
                    TargetPosition.at[idx, "flux_MF_err"]
                )
            # Pre-systematic statistical ledgers the calibration scales:
            # flux_*_err = hypot(flux_*_err_stat, unexercised systematics).
            if "flux_AP_err_stat" in TargetPosition.columns:
                output["flux_ap_err_stat"] = float(
                    TargetPosition.at[idx, "flux_AP_err_stat"]
                )
            if "flux_PSF_err_stat" in TargetPosition.columns:
                output["flux_psf_err_stat"] = float(
                    TargetPosition.at[idx, "flux_PSF_err_stat"]
                )
            if "reduced_chi2" in TargetPosition.columns:
                output["reduced_chi2"] = float(TargetPosition.at[idx, "reduced_chi2"])
            # Matched-filter detection diagnostics (PSF-shape-aware LRT;
            # prob_detect in (0,1): ~0.5 noise, ->1 real, ->0 negative dip).
            for _pcol in (
                "prob_detect",
                "mf_snr",
                "mf_z_eff",
                "mf_shape_w",
                "delta_chi2",
                "empirical_p_false",
                "empirical_n_sites",
                "mf_map_snr",
                "mf_map_pfalse",
                "mf_map_nvalid",
                "mf_map_neff",
                "mf_map_zcal",
                "mf_map_pfalse_lo",
                "mf_map_pfalse_hi",
            ):
                if _pcol in TargetPosition.columns:
                    output[_pcol] = float(TargetPosition.at[idx, _pcol])
        except Exception as _e:
            logging.debug(
                "Could not copy matched-filter map provenance columns: %s",
                _e,
            )

        # Empirical uncertainty-calibration diagnostics (NaN / False when the
        # injection sample was too small or the factor fell outside the clip).
        output["uncal_factor"] = _uncal_factor_applied
        output["uncal_applied"] = _uncal_applied
        output["uncal_n_sources"] = _uncal_nsrc
        output["uncal_z_std"] = float(getattr(_uncal_res, "z_std", np.nan)) if _uncal_res is not None else np.nan
        output["uncal_z_mad_std"] = _uncal_zstd
        output["uncal_invalid_fraction"] = (
            float(getattr(_uncal_res, "invalid_fraction", np.nan))
            if _uncal_res is not None
            else np.nan
        )
        output["uncal_subgroup_factor_ratio"] = (
            float(getattr(_uncal_res, "subgroup_factor_ratio", np.nan))
            if _uncal_res is not None
            else np.nan
        )
        output["uncal_subgroup_uniform"] = (
            bool(getattr(_uncal_res, "subgroup_uniform", True))
            if _uncal_res is not None
            else True
        )

        # -------------------------------------------------------------------------
        # Multi-criteria detection flag
        # -------------------------------------------------------------------------
        # Forced photometry is always performed at the target position.  This
        # decides whether the measurement constitutes a detection or a
        # non-detection (upper limit), following best practices from ZTF and
        # the image-subtraction literature (Zackay & Ofek 2016); the criteria
        # and their config keys live in _decide_detection.
        try:
            # The inverted-fit flag must be visible BEFORE the detection
            # decision: an inverted result reports a deliberately negative
            # primary flux, which the positive-flux criterion would
            # otherwise reject as oversubtraction.
            if "_inverted_fit" not in output:
                output["_inverted_fit"] = bool(
                    "_inverted_fit" in TargetPosition.columns
                    and TargetPosition.at[idx, "_inverted_fit"]
                )
            _det_cfg = input_yaml.get("photometry", {}) or {}
            _is_inverted = bool(output.get("_inverted_fit", False))
            _det_reason = {}
            is_det = _decide_detection(
                output,
                _det_cfg,
                detection_limit,
                do_aperture_ONLY,
                _is_inverted,
                _det_reason,
            )
            output["detection_reason"] = str(
                _det_reason.get("detection_reason", "unknown")
            )
            output["detection_unvalidated"] = bool(
                _det_reason.get("detection_unvalidated", False)
            )
            output["detection_gate_version"] = "mfscan1"
            output["detection_limit"] = float(detection_limit)
            best_snr = float(output.get("snr", np.nan))
            det_thresh = float(detection_limit)

            # --- Log detection decision with all metrics ---
            _det_status = "DETECTION" if is_det else "non-detection"
            log_result(
                "Detection decision: %s via %s (SNR %.2f vs threshold %.1f)",
                _det_status,
                output["detection_reason"],
                best_snr if np.isfinite(best_snr) else -1,
                det_thresh,
            )
            log_status(
                ascii_table(
                    "Detection metrics",
                    ["Metric", "Value"],
                    [
                        [
                            "prob_detect",
                            (
                                f"{float(output.get('prob_detect', np.nan)):.3f}"
                                if np.isfinite(output.get("prob_detect", np.nan))
                                else "N/A"
                            ),
                        ],
                        [
                            "mf_z_eff",
                            (
                                f"{float(output.get('mf_z_eff', np.nan)):.2f}"
                                if np.isfinite(output.get("mf_z_eff", np.nan))
                                else "N/A"
                            ),
                        ],
                        [
                            "FAP",
                            (
                                f"{float(output.get('empirical_p_false', np.nan)):.3f}"
                                if np.isfinite(output.get("empirical_p_false", np.nan))
                                else "N/A"
                            ),
                        ],
                        [
                            "mf_map_snr",
                            (
                                f"{float(output.get('mf_map_snr', np.nan)):.2f}"
                                if np.isfinite(output.get("mf_map_snr", np.nan))
                                else "N/A"
                            ),
                        ],
                        [
                            "mf_map_zcal",
                            (
                                f"{float(output.get('mf_map_zcal', np.nan)):.2f}"
                                if np.isfinite(output.get("mf_map_zcal", np.nan))
                                else "N/A"
                            ),
                        ],
                        [
                            "mf_map_pfalse",
                            (
                                f"{float(output.get('mf_map_pfalse', np.nan)):.4f}"
                                if np.isfinite(output.get("mf_map_pfalse", np.nan))
                                else "N/A"
                            ),
                        ],
                        ["flux_psf", f"{float(output.get('flux_psf', np.nan)):.4f}"],
                        ["flux_ap", f"{float(output.get('flux_ap', np.nan)):.4f}"],
                        [
                            "chi2",
                            (
                                f"{float(output.get('reduced_chi2', np.nan)):.2f}"
                                if np.isfinite(output.get("reduced_chi2", np.nan))
                                else "N/A"
                            ),
                        ],
                        ["inverted", str(bool(_is_inverted))],
                    ],
                )
            )

            output["is_detection"] = is_det
        except Exception as _det_exc:
            logging.warning("Detection flag computation failed: %s", _det_exc)
            output["is_detection"] = False
            output["detection_reason"] = "evaluation_failed"
            output["detection_unvalidated"] = False
            output["detection_gate_version"] = "mfscan1"
            output["detection_limit"] = float(detection_limit)

        try:
            # Add inverted fit parameters if inverted fit was used
            # (flux_ap/flux_psf already extracted above before detection flag)
            if (
                "_inverted_fit" in TargetPosition.columns
                and TargetPosition.at[idx, "_inverted_fit"]
            ):
                # Add the flag itself to output so lightcurve can detect it
                output["_inverted_fit"] = True
                # Difference-image (normal) PSF fit preserved before inverted overwrite
                if "flux_PSF_normal" in TargetPosition.columns:
                    output["flux_psf_normal"] = float(
                        TargetPosition.at[idx, "flux_PSF_normal"]
                    )
                if "flux_PSF_err_normal" in TargetPosition.columns:
                    output["flux_psf_err_normal"] = float(
                        TargetPosition.at[idx, "flux_PSF_err_normal"]
                    )
                if (
                    "flux_PSF_normal" in TargetPosition.columns
                    and "flux_PSF_err_normal" in TargetPosition.columns
                ):
                    fn = float(TargetPosition.at[idx, "flux_PSF_normal"])
                    fne = float(TargetPosition.at[idx, "flux_PSF_err_normal"])
                    if fne > 0 and np.isfinite(fne):
                        output["snr_psf_normal"] = float(np.abs(fn) / fne)
                for _nk, _tk in (
                    ("x_fit_normal", "x_fit_normal"),
                    ("y_fit_normal", "y_fit_normal"),
                    ("x_fit_err_normal", "x_fit_err_normal"),
                    ("y_fit_err_normal", "y_fit_err_normal"),
                    ("cfit_normal", "cfit_normal"),
                    ("qfit_normal", "qfit_normal"),
                    ("reduced_chi2_normal", "reduced_chi2_normal"),
                    ("flags_normal", "flags_normal"),
                ):
                    if _tk in TargetPosition.columns:
                        v = TargetPosition.at[idx, _tk]
                        output[_nk] = (
                            int(v)
                            if _nk == "flags_normal" and pd.notna(v)
                            else float(v)
                        )
                _flt = input_yaml["imageFilter"]
                _inst_n = f"inst_{_flt}_PSF_normal"
                _inst_ne = f"inst_{_flt}_PSF_normal_err"
                if _inst_n in TargetPosition.columns:
                    output[_inst_n.lower()] = float(TargetPosition.at[idx, _inst_n])
                if _inst_ne in TargetPosition.columns:
                    output[_inst_ne.lower()] = float(TargetPosition.at[idx, _inst_ne])
                if "flux_PSF_inverted" in TargetPosition.columns:
                    output["flux_psf_inverted"] = float(
                        TargetPosition.at[idx, "flux_PSF_inverted"]
                    )
                if "flux_PSF_err_inverted" in TargetPosition.columns:
                    output["flux_psf_err_inverted"] = float(
                        TargetPosition.at[idx, "flux_PSF_err_inverted"]
                    )
                if "inst_inverted" in TargetPosition.columns:
                    output["inst_inverted"] = float(
                        TargetPosition.at[idx, "inst_inverted"]
                    )
                if "inst_inverted_err" in TargetPosition.columns:
                    output["inst_inverted_err"] = float(
                        TargetPosition.at[idx, "inst_inverted_err"]
                    )
                # Inverted fit SNR for PSF
                if (
                    "flux_PSF_inverted" in TargetPosition.columns
                    and "flux_PSF_err_inverted" in TargetPosition.columns
                ):
                    inv_flux = float(TargetPosition.at[idx, "flux_PSF_inverted"])
                    inv_err = float(TargetPosition.at[idx, "flux_PSF_err_inverted"])
                    if inv_err > 0 and np.isfinite(inv_err):
                        output["snr_psf_inverted"] = np.abs(inv_flux) / inv_err
                # Inverted fit SNR for aperture (from absolute flux)
                if (
                    "flux_AP" in TargetPosition.columns
                    and "flux_AP_err" in TargetPosition.columns
                ):
                    ap_flux = float(TargetPosition.at[idx, "flux_AP"])
                    ap_err = float(TargetPosition.at[idx, "flux_AP_err"])
                    if ap_err > 0 and np.isfinite(ap_err):
                        output["snr_ap_inverted"] = np.abs(ap_flux) / ap_err
                # Inverted aperture photometry parameters (from Stage 2)
                if "flux_AP_inverted" in TargetPosition.columns:
                    output["flux_ap_inverted"] = float(
                        TargetPosition.at[idx, "flux_AP_inverted"]
                    )
                if "flux_AP_err_inverted" in TargetPosition.columns:
                    output["flux_ap_err_inverted"] = float(
                        TargetPosition.at[idx, "flux_AP_err_inverted"]
                    )
                if "SNR_AP_inverted" in TargetPosition.columns:
                    output["snr_ap_inverted_stage2"] = float(
                        TargetPosition.at[idx, "SNR_AP_inverted"]
                    )
                if "local_bkg_raw_inverted" in TargetPosition.columns:
                    output["local_bkg_raw_inverted"] = float(
                        TargetPosition.at[idx, "local_bkg_raw_inverted"]
                    )
                if "local_bkg_used_inverted" in TargetPosition.columns:
                    output["local_bkg_used_inverted"] = float(
                        TargetPosition.at[idx, "local_bkg_used_inverted"]
                    )
                # Inverted PSF fit parameters
                if "x_fit_inverted" in TargetPosition.columns:
                    output["x_fit_inverted"] = float(
                        TargetPosition.at[idx, "x_fit_inverted"]
                    )
                if "y_fit_inverted" in TargetPosition.columns:
                    output["y_fit_inverted"] = float(
                        TargetPosition.at[idx, "y_fit_inverted"]
                    )
                if "x_fit_err_inverted" in TargetPosition.columns:
                    output["x_fit_err_inverted"] = float(
                        TargetPosition.at[idx, "x_fit_err_inverted"]
                    )
                if "y_fit_err_inverted" in TargetPosition.columns:
                    output["y_fit_err_inverted"] = float(
                        TargetPosition.at[idx, "y_fit_err_inverted"]
                    )
                if "cfit_inverted" in TargetPosition.columns:
                    output["cfit_inverted"] = float(
                        TargetPosition.at[idx, "cfit_inverted"]
                    )
                if "qfit_inverted" in TargetPosition.columns:
                    output["qfit_inverted"] = float(
                        TargetPosition.at[idx, "qfit_inverted"]
                    )
                if "reduced_chi2_inverted" in TargetPosition.columns:
                    output["reduced_chi2_inverted"] = float(
                        TargetPosition.at[idx, "reduced_chi2_inverted"]
                    )
                if "flags_inverted" in TargetPosition.columns:
                    output["flags_inverted"] = int(
                        TargetPosition.at[idx, "flags_inverted"]
                    )
                if "fwhm_psf_inverted" in TargetPosition.columns:
                    output["fwhm_psf_inverted"] = float(
                        TargetPosition.at[idx, "fwhm_psf_inverted"]
                    )
        except Exception as _e:
            logging.debug(
                "Could not copy inverted-fit provenance columns: %s", _e
            )

        output.update(
            {
                "ra": fitted_ra_deg,
                "dec": fitted_dec_deg,
            }
        )
        output.update(
            {
                "ra_err_arcsec": ra_err,
                "dec_err_arcsec": dec_err,
            }
        )

        # Add FWHM metadata and sampling regime to output for provenance.
        output["image_fwhm"] = float(ImageFWHM) if np.isfinite(ImageFWHM) else np.nan
        output["image_fwhm_err"] = (
            float(input_yaml.get("fwhm_err", np.nan))
            if np.isfinite(input_yaml.get("fwhm_err", np.nan))
            else np.nan
        )
        output["sampling_regime"] = str(input_yaml.get("sampling_regime", "unknown"))

        # Flux scaling discrepancy from SFFT (FSCAL_DISC header keyword).
        if PreformSubtraction:
            try:
                _fscal_disc = float(header.get("FSCAL_DISC", np.nan))
                output["flux_scale_discrep_pct"] = (
                    _fscal_disc if np.isfinite(_fscal_disc) else np.nan
                )
            except Exception as _e:
                logging.debug(
                    "Could not read FSCAL_DISC header: %s", _e
                )
                output["flux_scale_discrep_pct"] = np.nan
        else:
            output["flux_scale_discrep_pct"] = np.nan

        # Compact-core artifacts masked after subtraction.  These pixels are
        # NaN in the delivered difference image; expose the count so summary
        # products retain the provenance.
        if PreformSubtraction:
            try:
                output["subtraction_artifact_regions"] = int(
                    header.get("NARTMSK", 0) or 0
                )
            except (TypeError, ValueError):
                output["subtraction_artifact_regions"] = 0
        else:
            output["subtraction_artifact_regions"] = 0

        # Target-local subtraction-quality measurements (stamped on the
        # diff header by the subtraction stage).  These are the observable
        # for "was the subtraction clean AT the target" - the annulus
        # residual statistics of the delivered product, the convolved-side
        # defect distance, and the Active-Mask ban verification.
        _tgt_sub_cards = (
            ("sub_tgt_ann_med", "TANNMED"),
            ("sub_tgt_ann_std", "TANNSTD"),
            ("sub_tgt_ann_max", "TANNMAX"),
            ("sub_tgt_ann_asym", "TANNASY"),
            ("sub_tgt_ann_std_ratio", "TANNRAT"),
            ("sub_tgt_core_sum", "TCORSUM"),
            ("sub_tgt_convd_defect_px", "TCTDIST"),
            ("sub_tgt_ban_active_px", "TGTACTPX"),
            ("sub_tgt_ban_miss", "BANMISS"),
        )
        if PreformSubtraction:
            for _col, _card in _tgt_sub_cards:
                try:
                    _v = header.get(_card, None)
                    output[_col] = float(_v) if _v is not None else np.nan
                except (TypeError, ValueError):
                    output[_col] = np.nan
            try:
                _tok = header.get("TGTBANOK", None)
                output["sub_tgt_ban_ok"] = (
                    bool(_tok) if _tok is not None else np.nan
                )
            except Exception as _e:
                logging.debug(
                    "Could not read TGTBANOK header: %s", _e
                )
                output["sub_tgt_ban_ok"] = np.nan
        else:
            for _col, _card in _tgt_sub_cards:
                output[_col] = np.nan
            output["sub_tgt_ban_ok"] = np.nan

        # Alignment quality provenance from the aligned template header.
        # The alignment RMS keywords (ALIGRMS, ALIGMED, etc.) are written
        # to the aligned template FITS header by templates.py, not to the
        # difference image header.  Read from the template if available.
        if PreformSubtraction:
            try:
                _alig_hdr = None
                # templateFpath points to the aligned template used for
                # subtraction; its header carries the alignment quality.
                if templateFpath and os.path.isfile(templateFpath):
                    _alig_hdr = get_header(templateFpath)
                if _alig_hdr is None:
                    # Fallback: try the difference image header (some
                    # pipelines may copy alignment keywords there).
                    _alig_hdr = header
                output["alignment_rms_px"] = (
                    float(_alig_hdr.get("ALIGRMS", np.nan))
                    if np.isfinite(_alig_hdr.get("ALIGRMS", np.nan))
                    else np.nan
                )
                output["alignment_med_offset_px"] = (
                    float(_alig_hdr.get("ALIGMED", np.nan))
                    if np.isfinite(_alig_hdr.get("ALIGMED", np.nan))
                    else np.nan
                )
                output["alignment_p90_px"] = (
                    float(_alig_hdr.get("ALIGP90", np.nan))
                    if np.isfinite(_alig_hdr.get("ALIGP90", np.nan))
                    else np.nan
                )
                output["alignment_max_quadrant_rms_px"] = (
                    float(_alig_hdr.get("ALIGQMAX", np.nan))
                    if np.isfinite(_alig_hdr.get("ALIGQMAX", np.nan))
                    else np.nan
                )
                output["alignment_method"] = str(_alig_hdr.get("ALIGMETH", "unknown"))
                output["alignment_quality"] = str(_alig_hdr.get("ALIGQUAL", "unknown"))
                _alig_cov = _alig_hdr.get("ALIGCOV", None)
                output["alignment_coverage_ok"] = (
                    bool(int(_alig_cov)) if _alig_cov is not None else None
                )
                _alig_nm = _alig_hdr.get("ALIGNM", None)
                output["alignment_n_matches"] = (
                    int(_alig_nm) if _alig_nm is not None else None
                )
            except Exception as _e:
                logging.debug(
                    "Could not read subtraction-alignment quality "
                    "headers: %s",
                    _e,
                )
                output["alignment_rms_px"] = np.nan
                output["alignment_med_offset_px"] = np.nan
                output["alignment_p90_px"] = np.nan
                output["alignment_max_quadrant_rms_px"] = np.nan
                output["alignment_method"] = "unknown"
                output["alignment_quality"] = "unknown"
                output["alignment_coverage_ok"] = None
                output["alignment_n_matches"] = None
        else:
            output["alignment_rms_px"] = np.nan
            output["alignment_med_offset_px"] = np.nan
            output["alignment_p90_px"] = np.nan
            output["alignment_max_quadrant_rms_px"] = np.nan
            output["alignment_method"] = "none"
            output["alignment_quality"] = "none"
            output["alignment_coverage_ok"] = None
            output["alignment_n_matches"] = None

        # SFFT kernel model uncertainty fraction (for PSF photometry).
        output["psf_kernel_model_err_frac"] = float(
            input_yaml.get("psf_kernel_model_err_frac", 0.0)
        )

        image_filter = input_yaml["imageFilter"]
        for method in image_zeropoint.keys():
            if method in image_zeropoint:
                try:
                    m_low = str(method).strip().lower()
                    if m_low in ("ap", "psf"):
                        output[f"zp_{m_low}"] = image_zeropoint[method]["zeropoint"]
                        output[f"zp_{m_low}_err"] = image_zeropoint[method][
                            "zeropoint_error"
                        ]
                        output[f"zp_{m_low}_nsrc"] = int(
                            image_zeropoint[method].get("n_sources", 0)
                        )
                        output[f"zp_{m_low}_neff"] = float(
                            image_zeropoint[method].get("n_eff", np.nan) or np.nan
                        )
                        output[f"color_term_{m_low}"] = image_zeropoint[method].get(
                            "color_term", np.nan
                        )
                        output[f"color_term_{m_low}_err"] = image_zeropoint[method].get(
                            "color_term_error", np.nan
                        )
                except Exception as _zp_col_exc:
                    logging.debug(
                        "Skipping ZP output columns for %s: %s",
                        method,
                        _zp_col_exc,
                    )

        # Measured AP-to-PSF flux-scale bridge (shared-inlier median of
        # inst_PSF - inst_AP).  flux_PSF is normalised on the ePSF cutout
        # and flux_AP at the science aperture, so this column is the only
        # image-consistent scale difference; it is identical for AP and
        # PSF entries and lets downstream consumers reconcile the two
        # magnitude scales without trusting the CoG correction.
        _off_entry = image_zeropoint.get("PSF") or image_zeropoint.get("AP") or {}
        output["zp_ap_psf_offset"] = float(_off_entry.get("ap_psf_offset", np.nan))
        output["zp_ap_psf_offset_err"] = float(
            _off_entry.get("ap_psf_offset_err", np.nan)
        )

        # Calibration provenance: band-qualified catalog backend that
        # supplied the zeropoint calibrators (e.g. "pan_starrs_r"), so
        # epochs that used different catalogs are identifiable in the
        # merged lightcurve. "combined" marks build_catalog merges.
        _zp_ref_cat = ""
        if input_yaml["catalog"].get("build_catalog", False):
            _zp_ref_cat = "combined"
        elif "selected_catalog_name" in locals() and selected_catalog_name:
            _zp_ref_cat = str(selected_catalog_name)
        output["zp_ref"] = f"{_zp_ref_cat}_{image_filter}" if _zp_ref_cat else ""
        output["magsys"] = (
            catalog_magsys(_zp_ref_cat, image_filter) if _zp_ref_cat else ""
        )

        # Color-term provenance for the post-processing transient
        # correction: the index the term applies to and the calibrator
        # median color the zeropoint is anchored to.
        try:
            _ct_info = image_zeropoint.get("PSF") or image_zeropoint.get("AP") or {}
            _c1, _c2 = _ct_info.get("color1"), _ct_info.get("color2")
            output["color_index"] = f"{_c1}-{_c2}" if _c1 and _c2 else ""
            output["color_ref"] = float(_ct_info.get("median_color", np.nan))
            output["has_color_term"] = bool(_ct_info.get("has_color_term", False))
        except Exception as _e:
            logging.debug(
                "Could not record color-term provenance columns: %s", _e
            )
            output["color_index"] = ""
            output["color_ref"] = np.nan
            output["has_color_term"] = False

        # -------------------------------------------------------------------------
        # Derived outputs: limiting magnitude in apparent system (limits.py-consistent)
        # -------------------------------------------------------------------------
        try:
            lim_inst = float(output.get("limiting_inst_mag", np.nan))
            if not np.isfinite(lim_inst):
                output["limiting_mag"] = np.nan
            else:
                lim_cfg = input_yaml.get("limiting_magnitude") or {}
                recovery_method = (
                    str(lim_cfg.get("recovery_method", "PSF")).strip().upper()
                )
                # Keep consistent with limits.py's selected_zeropoint rules.
                if recovery_method in {
                    "AUTO",
                    "DEFAULT",
                    "MATCH_TRANSIENT",
                    "MATCH_TARGET",
                }:
                    recovery_method = "AP" if do_aperture_ONLY else "PSF"
                elif recovery_method in {"MCMC", "EMCEE"}:
                    recovery_method = "EMCEE"

                if recovery_method in {"PSF", "EMCEE"}:
                    zp_sel = output.get("zp_psf", np.nan)
                    zp_fallback = output.get("zp_ap", np.nan)
                    _sel_err = output.get("zp_psf_err", np.nan)
                    _fb_err = output.get("zp_ap_err", np.nan)
                    _fb_is_ap = True
                    _lim_is_ap = False
                else:
                    zp_sel = output.get("zp_ap", np.nan)
                    zp_fallback = output.get("zp_psf", np.nan)
                    _sel_err = output.get("zp_ap_err", np.nan)
                    _fb_err = output.get("zp_psf_err", np.nan)
                    _fb_is_ap = False
                    _lim_is_ap = True

                zp_sel = float(zp_sel) if np.isfinite(zp_sel) else np.nan
                zp_err_sel = float(_sel_err) if np.isfinite(_sel_err) else np.nan
                if not np.isfinite(zp_sel):
                    zp_sel = float(zp_fallback) if np.isfinite(zp_fallback) else np.nan
                    zp_err_sel = float(_fb_err) if np.isfinite(_fb_err) else np.nan
                    if np.isfinite(zp_sel):
                        # Cross-method fallback: the AP zeropoint lives on
                        # the finite-aperture scale, PSF on the total-flux
                        # scale (they differ by ~ap_corr).  Convert the
                        # fallback to the recovery method's scale, and carry
                        # the aperture-correction uncertainty - without it a
                        # converted limit inherits ap_corr's scatter for free.
                        _lm_apc = float(
                            input_yaml.get("aperture_correction", 0.0) or 0.0
                        )
                        if not np.isfinite(_lm_apc):
                            _lm_apc = 0.0
                        _lm_apc_err = float(
                            input_yaml.get("aperture_correction_err", 0.0) or 0.0
                        )
                        if not np.isfinite(_lm_apc_err):
                            _lm_apc_err = 0.0
                        zp_sel = zp_sel - _lm_apc if _fb_is_ap else zp_sel + _lm_apc
                        if _lm_apc_err > 0 and np.isfinite(zp_err_sel):
                            zp_err_sel = float(np.hypot(zp_err_sel, _lm_apc_err))

                # AP-recovery limits are measured through the rescaled diff
                # aperture; the residual puts the recovered inst flux on the
                # ZP_AP aperture scale (PSF recovery is already total-flux).
                _lim_resid = 0.0
                _lim_resid_err = 0.0
                if _lim_is_ap:
                    _lim_resid, _lim_resid_err = _ap_resid_terms(input_yaml)

                output["limiting_mag"] = (
                    lim_inst + zp_sel + _lim_resid if np.isfinite(zp_sel) else np.nan
                )
                _lim_inst_err = float(
                    output.get("limiting_inst_mag_err", np.nan) or np.nan
                )
                output["limiting_mag_err"] = (
                    float(
                        np.hypot(
                            np.hypot(_lim_inst_err, zp_err_sel),
                            _lim_resid_err,
                        )
                    )
                    if np.isfinite(_lim_inst_err) and np.isfinite(zp_err_sel)
                    else np.nan
                )
        except Exception as _e:
            logging.debug(
                "Apparent limiting magnitude could not be derived; "
                "leaving NaN: %s",
                _e,
            )
            output["limiting_mag"] = np.nan
            output["limiting_mag_err"] = np.nan

        # Adds uniform flux/magnitude values (filter stored in `filter` column).
        #
        # We intentionally avoid writing wide per-filter columns like:
        #   {filter}_{method}, inst_{filter}_{method}, zp_{filter}_{method}
        # because they produce confusing/duplicated headers after concatenation.
        for method in image_zeropoint.keys():
            m_low = str(method).strip().lower()
            if m_low not in ("ap", "psf"):
                continue

            prefix = f"{image_filter}_{method}"
            inst_prefix = f"inst_{image_filter}_{method}"
            if prefix in TargetPosition.columns:
                output[f"mag_{m_low}"] = TargetPosition.at[idx, prefix]
                if f"{prefix}_err" in TargetPosition.columns:
                    output[f"mag_{m_low}_err"] = TargetPosition.at[idx, f"{prefix}_err"]
            if inst_prefix in TargetPosition.columns:
                output[f"inst_mag_{m_low}"] = TargetPosition.at[idx, inst_prefix]
                if f"{inst_prefix}_err" in TargetPosition.columns:
                    output[f"inst_mag_{m_low}_err"] = TargetPosition.at[
                        idx, f"{inst_prefix}_err"
                    ]

        # --- Limiting-magnitude consistency check -----------------------
        # A non-detection whose measured magnitude is brighter than the
        # reported limiting magnitude is contradictory: either the limit is
        # too deep (recovery trials miss the systematic error budget or the
        # detection vetoes) or the detection was vetoed for a non-SNR reason.
        # Flag it so downstream products do not present an optimistic limit
        # as the source's detection status.
        try:
            if not bool(output.get("is_detection", False)):
                _lim_app = float(output.get("limiting_mag", np.nan))
                _meas_mag = float(
                    output.get(
                        f"mag_{output.get('photometry_method', 'psf')}",
                        np.nan,
                    )
                )
                _lim_margin = float(
                    input_yaml.get("photometry", {}).get(
                        "limit_consistency_margin_mag", 0.0
                    )
                    or 0.0
                )
                if (
                    np.isfinite(_lim_app)
                    and np.isfinite(_meas_mag)
                    and _meas_mag < _lim_app - _lim_margin
                ):
                    output["limit_consistent"] = False
                    logging.warning(
                        "Limiting magnitude (%.2f) is fainter than the "
                        "measured source (%.2f) while is_detection=False -- "
                        "the reported limit is over-optimistic for this "
                        "epoch (snr=%.2f, thresh=%.1f). Check the detection "
                        "veto log lines above for the rejection reason.",
                        _lim_app,
                        _meas_mag,
                        float(output.get("snr", np.nan)),
                        detection_limit,
                    )
                else:
                    output["limit_consistent"] = True
            else:
                output["limit_consistent"] = True
        except Exception as _e:
            logging.debug(
                "Limiting-magnitude consistency check failed: %s", _e
            )
            output["limit_consistent"] = np.nan

        # Unified per-epoch quality bitmask (core/quality_flags.py): the
        # single integer light-curve consumers filter on, aggregating the
        # fitter flags, mask fractions, and ZP reliability already
        # recorded in dedicated columns.  Claimed-measurement gates (S/N,
        # chi2, flux sign) apply only to rows claimed as detections - a
        # correct upper limit must never read as fatal.  Best-effort: on
        # failure the column is NaN rather than absent, so its presence is
        # never mistaken for a clean epoch.
        try:
            output["quality_flags"] = int(
                aggregate_epoch_flags(
                    output,
                    fitter_flags=(
                        TargetPosition.at[idx, "flags"]
                        if "flags" in TargetPosition.columns
                        else None
                    ),
                    photometry_flags=_target_phot_flags,
                )
            )
        except Exception as _qf_exc:
            logging.debug("quality_flags aggregation failed: %s", _qf_exc)
            output["quality_flags"] = np.nan

        # Resolved dependency versions for provenance: the numerics-
        # bearing libraries float under the declared floors, and a
        # photometry change between environments is otherwise invisible
        # (photutils EPSFStar semantics have shifted across majors).
        _dep_vers = []
        for _dist in (
            "numpy",
            "astropy",
            "photutils",
            "scipy",
            "pandas",
            "emcee",
            "sfft",
            "sep",
        ):
            try:
                _dep_vers.append(f"{_dist}={_pkg_version(_dist)}")
            except Exception as _e:
                logging.debug(
                    "Could not resolve %s version for provenance: %s",
                    _dist,
                    _e,
                )
        output["versions"] = "; ".join([f"autophot={AUTOPHOT_VERSION}"] + _dep_vers)

        # Compound-degradation verdict: quality_flags counts the failure
        # modes that reach the bitmask; psf_relaxed_cuts counts ePSF
        # vetting relaxations, which never enter the bitmask.  Gates that
        # keep-floor relax are all triggered by the same covariate (field
        # difficulty), so the per-epoch load is the count of their sum -
        # past the configured trip wire the epoch is an explicit
        # no_result rather than a flagged measurement.
        try:
            _max_deg = int(
                input_yaml.get("photometry", {}).get(
                    "max_epoch_degradations", 8
                )
                or 8
            )
            _verdict, _deg_n = compute_epoch_verdict(
                output.get("quality_flags", np.nan),
                is_detection=output.get("is_detection"),
                psf_relaxed_cuts=int(output.get("psf_relaxed_cuts", 0) or 0),
                max_degradations=_max_deg,
            )
            output["epoch_verdict"] = _verdict
            output["degradation_count"] = _deg_n
        except Exception as _ev_exc:
            logging.debug("epoch_verdict computation failed: %s", _ev_exc)
            output["epoch_verdict"] = "unknown"
            output["degradation_count"] = np.nan

        # Advisory primary-target verification on subtraction products:
        # the calibrated MF map is re-sampled at the *requested* position
        # (not the fitted one) and the PSF/aperture magnitudes are
        # cross-checked.  Appends advisory columns plus an optional
        # diagnostic figure; never changes photometry, detection flags,
        # limits, quality_flags or epoch_verdict.  LUTRA's written diff is
        # a reconstruction render, not a pixel difference, so it is
        # excluded.  Failures are logged inside and degrade to
        # 'unavailable' columns only.
        if (
            PreformSubtraction
            and str(header.get("SUBALGO", "") or "").lower() != "lutra"
            and bool(
                (input_yaml.get("photometry") or {}).get(
                    "verify_subtraction_target", True
                )
            )
        ):
            output.update(
                run_target_verification(
                    {str(k).strip().lower(): v for k, v in output.items()},
                    diff_image_for_plot,
                    mf_snr_map,
                    (
                        float(target_x_pix_expected) - wcs_origin,
                        float(target_y_pix_expected) - wcs_origin,
                    ),
                    input_yaml,
                    header,
                    output_csv_path,
                    mask=mf_map_mask,
                )
            )

        # Normalise column headers to lowercase for consistent downstream use (lightcurve, etc.).
        output_normalised = {str(k).strip().lower(): v for k, v in output.items()}

        # Order columns for readability (long-form schema; keep any extras at the end).
        preferred = [
            # identity / timing
            "filename",
            "filename_path",
            "date",
            "mjd",
            "filter",
            # core photometry
            "mag_psf",
            "mag_psf_err",
            "mag_ap",
            "mag_ap_err",
            "limiting_inst_mag",
            "limiting_inst_mag_err",
            # quality
            "snr",
            "snr_psf",
            "snr_ap",
            "threshold",
            "beta",
            "is_detection",
            "limit_consistent",
            "prob_detect",
            "mf_snr",
            "mf_z_eff",
            "mf_shape_w",
            "delta_chi2",
            "empirical_p_false",
            "empirical_n_sites",
            "mf_map_snr",
            "mf_map_pfalse",
            "mf_map_nvalid",
            "mf_map_neff",
            "mf_map_zcal",
            # mf_map_pfalse_lo/hi are copied above as gate inputs.  The
            # preferred list only orders columns (extras are retained), so
            # they remain trailing internal diagnostics rather than schema columns.
            "detection_reason",
            "detection_unvalidated",
            "detection_gate_version",
            "detection_limit",
            "target_mask_frac",
            "target_annulus_mask_frac",
            "photometry_flags",
            "quality_flags",
            "psf_relaxed_cuts",
            "degradation_count",
            "epoch_verdict",
            # advisory target verification (subtraction epochs only)
            *_VERIFY_RESULT_FIELDS,
            # fluxes
            "flux_psf",
            "flux_psf_err",
            "flux_ap",
            "flux_ap_err",
            "flux_mf",
            "flux_mf_err",
            # calibration
            "zp_psf",
            "zp_psf_err",
            "zp_psf_nsrc",
            "zp_psf_neff",
            "zp_ap",
            "zp_ap_err",
            "zp_ap_nsrc",
            "zp_ap_neff",
            "zp_ref",
            "magsys",
            # PSF / seeing
            "target_fwhm",
            "fwhm_psf",
            "image_fwhm",
            # pointing
            "xpix",
            "ypix",
            "xpix_err",
            "ypix_err",
            "ra",
            "dec",
            "ra_err_arcsec",
            "dec_err_arcsec",
            # meta
            "telescope",
            "instrument",
            "airmass",
            "exposure_time",
            "preformsubtractioned",
            "etime",
            "versions",
        ]
        ordered = {}
        for k in preferred:
            if k in output_normalised:
                ordered[k] = output_normalised[k]
        for k in output_normalised.keys():
            if k not in ordered:
                ordered[k] = output_normalised[k]
        output_normalised = ordered
        output_df = pd.DataFrame(output_normalised, index=[0])
        # Saved transposed (field,value rows) so the wide schema stays
        # readable; read_output_csv reverses it for any consumer.  The
        # actual write happens at the very end of the success path:
        # Output_*.csv is the restart=False done-marker, so it must only
        # exist once every per-image artifact has been produced.

        # =====================================================================
        # Save additional-target outputs (one CSV per additional target)
        # =====================================================================
        # Each additional target gets its own per-image CSV with the same
        # long-form schema as the primary target output, so the lightcurve
        # plotting code can consume it without modification.
        if _has_additional_targets:
            from ..services.additional_targets import (
                sanitize_target_name_for_filename as _stfn,
            )

            _image_filter = input_yaml.get("imageFilter", "")

            # Map additional target name -> fit row (if it was in the image)
            _fit_by_name = {}
            if _additional_targets_fit_results is not None:
                for _r_i in range(len(_additional_targets_fit_results)):
                    _nm = _additional_targets_fit_results[
                        "_additional_target_name"
                    ].iloc[_r_i]
                    _fit_by_name[str(_nm)] = _additional_targets_fit_results.iloc[_r_i]

            for _at_entry in _additional_targets_in_image:
                _at_name = str(_at_entry["name"])
                _at_safe = _stfn(_at_name)
                _at_csv_path = os.path.join(
                    os.path.dirname(output_csv_path),
                    f"AdditionalTarget_{_at_safe}_{input_yaml['base']}.csv",
                )

                _at_row = _fit_by_name.get(_at_name)

                # --- Build the output dict mirroring the primary target schema ---
                _at_out = {
                    "filename": input_yaml["base"],
                    "filename_path": fpath,
                    # See the primary-target output: keep the ISO string, not
                    # the Time object (which serializes as the raw MJD).
                    "date": date.iso[0],
                    "mjd": date_mjd,
                    "telescope": telescope,
                    "instrument": instrument,
                    "image_fwhm": ImageFWHM,
                    "airmass": airmass,
                    "exposure_time": input_yaml["exposure_time"],
                    "filter": _image_filter,
                    "target_fwhm": np.nan,
                    "fwhm_psf": np.nan,
                    "separation": np.nan,
                    "beta": np.nan,
                    "limiting_inst_mag": (
                        float(InjectedLimit) if np.isfinite(InjectedLimit) else np.nan
                    ),
                    "limiting_inst_mag_err": (
                        float(InjectedLimitErr)
                        if np.isfinite(InjectedLimitErr)
                        else np.nan
                    ),
                    "PreformSubtractioned": bool(PreformSubtraction),
                    "etime": time.time() - start,
                    "mag_ap": np.nan,
                    "mag_ap_err": np.nan,
                    "mag_psf": np.nan,
                    "mag_psf_err": np.nan,
                    "inst_mag_ap": np.nan,
                    "inst_mag_ap_err": np.nan,
                    "inst_mag_psf": np.nan,
                    "inst_mag_psf_err": np.nan,
                    "zp_ap": np.nan,
                    "zp_ap_err": np.nan,
                    "zp_psf": np.nan,
                    "zp_psf_err": np.nan,
                    "zp_ref": output.get("zp_ref", ""),
                    "magsys": output.get("magsys", ""),
                }

                if _at_row is not None:
                    # Fitted position
                    _at_out["xpix"] = float(_at_row.get("x_fit", np.nan))
                    _at_out["ypix"] = float(_at_row.get("y_fit", np.nan))
                    _at_out["xpix_err"] = float(_at_row.get("x_fit_err", np.nan))
                    _at_out["ypix_err"] = float(_at_row.get("y_fit_err", np.nan))

                    # Fluxes
                    _at_out["flux_psf"] = float(_at_row.get("flux_PSF", np.nan))
                    _at_out["flux_psf_err"] = float(_at_row.get("flux_PSF_err", np.nan))
                    _at_out["flux_ap"] = float(_at_row.get("flux_AP", np.nan))
                    _at_out["flux_ap_err"] = float(_at_row.get("flux_AP_err", np.nan))

                    # SNR
                    _at_out["snr_ap"] = float(_at_row.get("SNR", np.nan))
                    _psf_flux = _at_out["flux_psf"]
                    _psf_flux_err = _at_out["flux_psf_err"]
                    if (
                        np.isfinite(_psf_flux)
                        and np.isfinite(_psf_flux_err)
                        and _psf_flux_err > 0
                    ):
                        _at_out["snr_psf"] = float(abs(_psf_flux) / _psf_flux_err)
                    else:
                        _at_out["snr_psf"] = np.nan
                    _at_out["snr"] = (
                        _at_out["snr_psf"]
                        if np.isfinite(_at_out["snr_psf"])
                        else _at_out["snr_ap"]
                    )

                    # Threshold
                    _at_out["threshold"] = float(_at_row.get("threshold", np.nan))

                    # Matched-filter and empirical-null diagnostics used by
                    # the detection gate and retained in the output schema.
                    for _det_col in (
                        "prob_detect",
                        "mf_snr",
                        "mf_z_eff",
                        "mf_shape_w",
                        "delta_chi2",
                        "empirical_p_false",
                        "empirical_n_sites",
                        "mf_map_snr",
                        "mf_map_pfalse",
                        "mf_map_nvalid",
                        "mf_map_neff",
                        "mf_map_zcal",
                        "mf_map_pfalse_lo",
                        "mf_map_pfalse_hi",
                    ):
                        _at_out[_det_col] = float(
                            _at_row.get(_det_col, np.nan)
                        )

                    # FWHM
                    if "fwhm_psf" in _at_row.index:
                        _at_out["fwhm_psf"] = float(_at_row.get("fwhm_psf", np.nan))
                    _at_out["target_fwhm"] = _at_out["fwhm_psf"]

                    # Fitted RA/Dec
                    _xf = _at_out["xpix"]
                    _yf = _at_out["ypix"]
                    if np.isfinite(_xf) and np.isfinite(_yf):
                        try:
                            _wp = imageWCS.all_pix2world(_xf, _yf, 0)
                            _at_out["ra"] = float(_wp[0])
                            _at_out["dec"] = float(_wp[1])
                            # Separation from expected position
                            _exp_sky = SkyCoord(
                                _at_entry["ra"] * u.deg,
                                _at_entry["dec"] * u.deg,
                            )
                            _fit_sky = SkyCoord(
                                _at_out["ra"] * u.deg,
                                _at_out["dec"] * u.deg,
                            )
                            _at_out["separation"] = float(
                                _fit_sky.separation(_exp_sky).arcsecond
                            )
                            # RA/Dec errors in arcsec
                            if np.isfinite(_at_out["xpix_err"]) and np.isfinite(
                                _at_out["ypix_err"]
                            ):
                                _sky_c = SkyCoord(
                                    _at_out["ra"] * u.deg,
                                    _at_out["dec"] * u.deg,
                                )
                                _sky_dx = imageWCS.pixel_to_world(
                                    _xf + _at_out["xpix_err"], _yf
                                )
                                _sky_dy = imageWCS.pixel_to_world(
                                    _xf, _yf + _at_out["ypix_err"]
                                )
                                _at_out["ra_err_arcsec"] = float(
                                    _sky_c.separation(_sky_dx).arcsecond
                                )
                                _at_out["dec_err_arcsec"] = float(
                                    _sky_c.separation(_sky_dy).arcsecond
                                )
                        except Exception as _e:
                            logging.debug(
                                "Additional target WCS conversion failed: %s", _e
                            )

                    # Instrumental magnitudes (already computed by PSF/aperture code)
                    _inst_psf = f"inst_{_image_filter}_PSF"
                    _inst_psf_err = f"inst_{_image_filter}_PSF_err"
                    _inst_ap = f"inst_{_image_filter}_AP"
                    _inst_ap_err = f"inst_{_image_filter}_AP_err"
                    if _inst_psf in _at_row.index:
                        _at_out["inst_mag_psf"] = float(_at_row.get(_inst_psf, np.nan))
                    if _inst_psf_err in _at_row.index:
                        _at_out["inst_mag_psf_err"] = float(
                            _at_row.get(_inst_psf_err, np.nan)
                        )
                    if _inst_ap in _at_row.index:
                        _at_out["inst_mag_ap"] = float(_at_row.get(_inst_ap, np.nan))
                    if _inst_ap_err in _at_row.index:
                        _at_out["inst_mag_ap_err"] = float(
                            _at_row.get(_inst_ap_err, np.nan)
                        )

                    # Calibrated magnitudes using the same zeropoints
                    for _method in ["AP", "PSF"]:
                        if (
                            _method not in image_zeropoint
                            or "zeropoint" not in image_zeropoint[_method]
                        ):
                            continue
                        _zp_info_at = image_zeropoint[_method]
                        _zp = float(_zp_info_at.get("zeropoint", np.nan))
                        _zp_err = float(_zp_info_at.get("zeropoint_error", np.nan))
                        _m_low = _method.lower()
                        _inst_val = _at_out.get(f"inst_mag_{_m_low}", np.nan)
                        _inst_err = _at_out.get(f"inst_mag_{_m_low}_err", np.nan)
                        _at_out[f"zp_{_m_low}"] = _zp
                        _at_out[f"zp_{_m_low}_err"] = _zp_err
                        if np.isfinite(_inst_val) and np.isfinite(_zp):
                            # ZP_AP already embeds the aperture loss (it is
                            # fitted on raw flux_AP); adding ap_corr again
                            # would double-count the correction.  See the
                            # primary-target calibration for the convention.
                            _cal = _inst_val + _zp
                            _err_terms = [_inst_err, _zp_err]
                            # Rescaled-diff-aperture residual, same as the
                            # primary target path.
                            if _method == "AP":
                                _ap_res, _at_re = _ap_resid_terms(input_yaml)
                                if _ap_res != 0.0:
                                    _cal += _ap_res
                                    if _at_re > 0:
                                        _err_terms.append(_at_re)
                            # Color term: the additional target's color is
                            # unknown, so - as for the primary unknown-color
                            # branch - pivot the correction to the median
                            # calibrator color and carry its systematic.
                            _c_slope = _finite_or(_zp_info_at.get("color_term"), 0.0)
                            _c_slope_err = _finite_or(
                                _zp_info_at.get("color_term_error"), 0.0
                            )
                            _c_med = _finite_or(_zp_info_at.get("median_color"), 0.0)
                            _c_scat = _finite_or(_zp_info_at.get("color_scatter"), 0.0)
                            if (
                                _zp_info_at.get("color1") is not None
                                and _zp_info_at.get("color2") is not None
                                and abs(_c_slope) > 1e-8
                            ):
                                _cal += _c_slope * _c_med
                                _c_sys = float(
                                    np.hypot(
                                        abs(_c_slope) * _c_scat,
                                        abs(_c_slope_err) * abs(_c_med),
                                    )
                                )
                                if _c_sys > 0:
                                    _err_terms.append(_c_sys)
                            _at_out[f"mag_{_m_low}"] = _cal
                            # Image-level systematics that also apply to the
                            # primary's error budget.
                            _sys_floor_at = float(
                                (input_yaml.get("photometry") or {}).get(
                                    "systematic_error_floor_mag", 0.0
                                )
                            )
                            if _sys_floor_at > 0:
                                _err_terms.append(_sys_floor_at)
                            _at_out[f"mag_{_m_low}_err"] = (
                                quadrature_add(
                                    [e for e in _err_terms if np.isfinite(e)]
                                )
                                if any(np.isfinite(e) for e in _err_terms)
                                else np.nan
                            )
                        # ZP nsrc
                        _at_out[f"zp_{_m_low}_nsrc"] = int(
                            image_zeropoint[_method].get("n_sources", 0) or 0
                        )
                        _at_out[f"zp_{_m_low}_neff"] = float(
                            image_zeropoint[_method].get("n_eff", np.nan) or np.nan
                        )

                    # Detection flag.  snr_psf is unsigned (|flux|/err), so
                    # a negative dip would otherwise pass the threshold -
                    # require positive flux on the same method whose S/N
                    # satisfied the cut, matching the primary's gate.
                    _det_snr = _at_out["snr"]
                    _det_threshold = _at_out.get("threshold", np.nan)
                    _is_det = False
                    if np.isfinite(_det_snr) and _det_snr >= float(detection_limit):
                        if np.isfinite(_at_out["snr_psf"]):
                            _is_det = _at_out["flux_psf"] > 0
                        else:
                            _is_det = _at_out["flux_ap"] > 0
                    # Matched-filter rescue, mirroring the primary-target
                    # gate: a strong mf_snr + prob_detect outweighs a
                    # photometric SNR suppressed by systematic error terms.
                    # _at_row carries the mf diagnostics; the fluxes come
                    # from the normalized output dict.
                    _at_reason = (
                        "primary_snr" if _is_det else "non_detection"
                    )
                    if not _is_det:
                        _det_cfg_at = input_yaml.get("photometry", {}) or {}
                        _at_mf_in = dict(_at_row)
                        _at_mf_in["flux_psf"] = _at_out["flux_psf"]
                        _at_mf_in["flux_ap"] = _at_out["flux_ap"]
                        if _matched_filter_rescue(_at_mf_in, _det_cfg_at):
                            _is_det = True
                            _at_reason = "matched_filter_rescue"
                    _at_out["is_detection"] = _is_det
                    _at_out["detection_reason"] = _at_reason
                    _at_out["detection_limit"] = float(detection_limit)
                    _at_out["detection_unvalidated"] = bool(
                        _is_det
                        and _at_reason == "matched_filter_rescue"
                        and not np.isfinite(
                            float(_at_row.get("empirical_p_false", np.nan))
                        )
                        and not np.isfinite(
                            float(_at_row.get("mf_map_pfalse", np.nan))
                        )
                    )
                    _at_out["diff_quality"] = str(
                        input_yaml.get("_sub_diffqual", "") or ""
                    )
                    # Same per-epoch verdict contract as the primary row.
                    try:
                        _at_out["quality_flags"] = int(
                            aggregate_epoch_flags(
                                _at_out,
                                fitter_flags=_at_row.get("flags", None),
                                photometry_flags=(),
                            )
                        )
                    except Exception as _at_qf_exc:
                        logging.debug(
                            "quality_flags aggregation failed for %s: %s",
                            _at_name,
                            _at_qf_exc,
                        )
                        _at_out["quality_flags"] = np.nan
                    # The ePSF build pool is shared with the primary
                    # target; its relaxations are.
                    _at_out["psf_relaxed_cuts"] = int(
                        output.get("psf_relaxed_cuts", 0) or 0
                    )
                    try:
                        _at_verdict, _at_deg = compute_epoch_verdict(
                            _at_out.get("quality_flags", np.nan),
                            is_detection=_at_out.get("is_detection"),
                            psf_relaxed_cuts=int(
                                output.get("psf_relaxed_cuts", 0) or 0
                            ),
                            max_degradations=int(
                                input_yaml.get("photometry", {}).get(
                                    "max_epoch_degradations", 8
                                )
                                or 8
                            ),
                        )
                        _at_out["epoch_verdict"] = _at_verdict
                        _at_out["degradation_count"] = _at_deg
                    except Exception as _e:
                        logging.debug(
                            "epoch_verdict computation failed for "
                            "additional target %s: %s",
                            _at_name,
                            _e,
                        )
                        _at_out["epoch_verdict"] = "unknown"
                        _at_out["degradation_count"] = np.nan
                else:
                    # Target outside image: write NaN row with expected position
                    _at_out["xpix"] = _at_entry["x_pix"]
                    _at_out["ypix"] = _at_entry["y_pix"]
                    _at_out["ra"] = _at_entry["ra"]
                    _at_out["dec"] = _at_entry["dec"]
                    _at_out["snr"] = np.nan
                    _at_out["snr_psf"] = np.nan
                    _at_out["snr_ap"] = np.nan
                    _at_out["is_detection"] = False
                    _at_out["quality_flags"] = np.nan
                    _at_out["epoch_verdict"] = "unknown"
                    _at_out["degradation_count"] = np.nan

                # Normalise and order columns (same schema as primary output)
                _at_norm = {str(k).strip().lower(): v for k, v in _at_out.items()}
                _at_ordered = {}
                for k in preferred:
                    if k in _at_norm:
                        _at_ordered[k] = _at_norm[k]
                for k in _at_norm.keys():
                    if k not in _at_ordered:
                        _at_ordered[k] = _at_norm[k]
                _at_df = pd.DataFrame(_at_ordered, index=[0])
                write_output_csv(_at_df, _at_csv_path)
                logging.info(
                    "Saved additional-target output: %s (%s, mag_psf=%.3f)",
                    os.path.basename(_at_csv_path),
                    _at_name,
                    (
                        float(_at_out.get("mag_psf", np.nan))
                        if np.isfinite(_at_out.get("mag_psf", np.nan))
                        else float("nan")
                    ),
                )

        # Remove verbose multi_snr_limits dict from CALIB output (individual columns remain)
        output.pop("multi_snr_limits", None)

        output_str = dict_to_string_with_hashtag(output)

        # Write calibration file with zeropoint and sequence star information
        target_lines = ["# Target information"]
        if "target_name" in input_yaml and input_yaml["target_name"]:
            target_lines.append(f"# target_name: {input_yaml['target_name']}")
        if "target_ra" in input_yaml and input_yaml["target_ra"] is not None:
            target_lines.append(f"# target_ra: {input_yaml['target_ra']:.6f} deg")
        if "target_dec" in input_yaml and input_yaml["target_dec"] is not None:
            target_lines.append(f"# target_dec: {input_yaml['target_dec']:.6f} deg")
        if "target_x_pix" in input_yaml and input_yaml["target_x_pix"] is not None:
            target_lines.append(f"# target_x_pix: {input_yaml['target_x_pix']:.6f} px")
        if "target_y_pix" in input_yaml and input_yaml["target_y_pix"] is not None:
            target_lines.append(f"# target_y_pix: {input_yaml['target_y_pix']:.6f} px")

        # Observatory location (telescope.yml ``location`` block) and the
        # MJD keyword used, so post-processing can build mid-exposure or
        # barycentric timestamps without re-reading the FITS headers.
        site_lines = []
        try:
            _site_loc = (telescope_data.get(telescope) or {}).get("location") or {}
            _sl_lon = float(_site_loc.get("lon"))
            _sl_lat = float(_site_loc.get("lat"))
            _sl_alt_raw = _site_loc.get("alt")
            _sl_alt = float(_sl_alt_raw) if _sl_alt_raw is not None else 0.0
            if np.isfinite(_sl_lon) and np.isfinite(_sl_lat):
                site_lines.append("# Site information")
                site_lines.append(f"# site_lon: {_sl_lon:.6f} deg")
                site_lines.append(f"# site_lat: {_sl_lat:.6f} deg")
                site_lines.append(f"# site_alt: {_sl_alt:.1f} m")
        except (TypeError, ValueError):
            pass
        site_lines.append(f"# mjd_keyword: {mjd_key_used or mjd_key or ''}")

        zp_lines = ["# Zeropoint and calibration information"]
        for method in image_zeropoint.keys():
            if method in image_zeropoint:
                zp = image_zeropoint[method].get("zeropoint", np.nan)
                zp_err = image_zeropoint[method].get("zeropoint_error", np.nan)
                zp_lines.append(f"# {method}_zeropoint: {_fmt6(zp)}")
                zp_lines.append(f"# {method}_zeropoint_error: {_fmt6(zp_err)}")
                if "color_term" in image_zeropoint[method]:
                    ct = image_zeropoint[method].get("color_term")
                    ct_err = image_zeropoint[method].get("color_term_error")
                    zp_lines.append(f"# {method}_color_term: {_fmt6(ct)}")
                    zp_lines.append(f"# {method}_color_term_error: {_fmt6(ct_err)}")

        if _multi_snr_results is not None:
            lim_lines = ["# Multi-S/N detection limits"]
            multi_snr_results = _multi_snr_results

            for key, result in multi_snr_results.items():
                if key.startswith("snr_") and result.get("valid", False):
                    snr = result.get("snr_threshold", np.nan)
                    lim_mag = result.get("limiting_mag", np.nan)
                    if np.isfinite(snr) and np.isfinite(lim_mag):
                        apparent_mag = (
                            lim_mag + _lm_zp + _lm_resid
                            if np.isfinite(_lm_zp)
                            else np.nan
                        )
                        _mag_str = (
                            f"{apparent_mag:.3f}"
                            if np.isfinite(apparent_mag)
                            else "n/a"
                        )
                        lim_lines.append(f"# limiting_mag_{snr:.0f}S2N: {_mag_str}")

            if "comparisons" in multi_snr_results:
                lim_lines.append("# S/N threshold comparisons:")
                for comp_key, comp_data in multi_snr_results["comparisons"].items():
                    snr_high = comp_data.get("snr_high", np.nan)
                    snr_low = comp_data.get("snr_low", np.nan)
                    delta_mag = comp_data.get("delta_mag", np.nan)
                    if (
                        np.isfinite(snr_high)
                        and np.isfinite(snr_low)
                        and np.isfinite(delta_mag)
                    ):
                        lim_lines.append(
                            f"# delta_mag_{snr_high:.0f}S2N_vs_{snr_low:.0f}S2N: {delta_mag:+.3f}"
                        )

            if "adaptive_threshold" in multi_snr_results:
                adaptive_snr = multi_snr_results["adaptive_threshold"]
                lim_lines.append(f"# adaptive_snr_threshold: {adaptive_snr:.0f}S2N")

            zp_lines.extend(lim_lines)
        elif np.isfinite(InjectedLimit):
            # Fallback for single S/N limiting magnitude (backward compatibility)
            lim_lines = ["# Detection limits"]
            apparent_mag = (
                InjectedLimit + _lm_zp + _lm_resid if np.isfinite(_lm_zp) else np.nan
            )
            _mag_str = f"{apparent_mag:.3f}" if np.isfinite(apparent_mag) else "n/a"
            lim_lines.append(f"# limiting_mag_3S2N: {_mag_str}")
            zp_lines.extend(lim_lines)

        with open(calibration_file, "w") as file:
            file.write("# Output dictionary\n")
            file.write(output_str)
            file.write("\n" + "\n".join(target_lines))
            if site_lines:
                file.write("\n" + "\n".join(site_lines))
            file.write("\n" + "\n".join(zp_lines))

        # Append sequence star catalog to CALIB file.
        # Use CatalogSources_for_calib (full measured catalog, saved before
        # GetZeropoint.clean() trimmed it for ZP fitting) so that all measured
        # sequence stars are recorded, not just the strict ZP-fitting subset.
        _calib_df = CatalogSources_for_calib
        if _calib_df is not None and not _calib_df.empty:
            _calib_df = _calib_df.copy()

            # Ensure PSF columns exist (NaN if PSF fitting was skipped)
            for col in [
                "x_fit",
                "y_fit",
                "x_fit_err",
                "y_fit_err",
                "flux_PSF",
                "flux_PSF_err",
                "fwhm",
                "fwhm_psf",
            ]:
                if col not in _calib_df.columns:
                    _calib_df[col] = np.nan

            # Prefer per-source SExtractor fwhm over constant fwhm_psf for CALIB output
            if "fwhm" in _calib_df.columns and "fwhm_psf" in _calib_df.columns:
                _calib_df["fwhm"] = _calib_df["fwhm"].fillna(_calib_df["fwhm_psf"])
                _calib_df = _calib_df.drop(columns=["fwhm_psf"])

            # Disambiguate duplicate SNR columns:
            #   SNR  = aperture photometry SNR (aperture_sum / sqrt_var)
            #   snr  = maxPixel / noiseSky (from functions.snr)
            #   SNR_err is never populated - drop it
            if "SNR" in _calib_df.columns:
                _calib_df = _calib_df.rename(columns={"SNR": "snr_ap"})
            if "snr" in _calib_df.columns:
                _calib_df = _calib_df.rename(columns={"snr": "snr_peak"})
            if "SNR_err" in _calib_df.columns:
                _calib_df = _calib_df.drop(columns=["SNR_err"])

            # Drop columns that are entirely NaN / empty to keep CALIB tidy
            _all_nan = _calib_df.columns[
                _calib_df.isna().all() | (_calib_df.astype(str) == "").all()
            ].tolist()
            if _all_nan:
                logging.debug(
                    "Dropping %s all-NaN columns from CALIB: %s",
                    len(_all_nan),
                    _all_nan,
                )
                _calib_df = _calib_df.drop(columns=_all_nan)

            # Safety check: ensure catalog still has rows and columns after cleanup
            if _calib_df.empty or len(_calib_df.columns) == 0:
                logging.warning(
                    "CatalogSources became empty after column cleanup; skipping catalog write"
                )
            else:
                _calib_df_dedup = _remove_catalog_duplicates(
                    _calib_df,
                    method="astropy",
                    sep_threshold=0.1,
                )
                if _calib_df_dedup is not None and not _calib_df_dedup.empty:
                    logging.info(
                        "Writing %s catalog sources to CALIB file", len(_calib_df_dedup)
                    )
                    with open(calibration_file, "a", newline="") as file:
                        file.write("\n# Sequence star catalog used for calibration\n")
                        _calib_df_dedup.to_csv(file, index=False, float_format="%.6f")
                        file.flush()
                else:
                    logging.warning(
                        "CatalogSources_dedup is empty after deduplication; skipping catalog write"
                    )
        elif _calib_df is not None:
            logging.warning(
                "CatalogSources is empty - no catalog sources will be written"
            )
        else:
            logging.debug("No catalog sources available to write to CALIB file")

        if input_yaml["photometry"].get("redo_sources", False):
            image, header = get_image_and_header(scienceFpath_cutout)
            imageWCS = get_wcs(header)
            x_pix_IsolatedSources, y_pix_IsolatedSources = imageWCS.all_world2pix(
                IsolatedSources["RA"].values,
                IsolatedSources["DEC"].values,
                wcs_origin,
            )
            IsolatedSources["x_pix"] = x_pix_IsolatedSources
            IsolatedSources["y_pix"] = y_pix_IsolatedSources
            border = 2 * scale
            width = image.shape[1]
            height = image.shape[0]
            mask_x = (IsolatedSources["x_pix"] >= border) & (
                IsolatedSources["x_pix"] < width - border
            )
            mask_y = (IsolatedSources["y_pix"] >= border) & (
                IsolatedSources["y_pix"] < height - border
            )
            IsolatedSources = IsolatedSources[mask_x & mask_y]
            # This refit runs on the reloaded SCIENCE image, so it needs the
            # unconvolved science model and science gain - not epsf_model,
            # which by this point may be the SFFT-convolved ePSF or the ZOGY
            # diff PSF.  None -> fit() returns the table unchanged (no valid
            # science PSF).
            _redo_gain = input_yaml["gain"]
            _redo_rms = background_rms
            _redo_mask = hardware_defects_mask
            if (
                np.isfinite(_sfft_science_gain)
                and _sfft_science_gain > 0
                and _forceconv_diff == "SCI"
            ):
                input_yaml["gain"] = _sfft_science_gain
            if (
                background_rms_cached is not None
                and background_rms_cached.shape == image.shape
            ):
                _redo_rms = background_rms_cached
            if (
                hardware_defects_mask_cached is not None
                and hardware_defects_mask_cached.shape == image.shape
            ):
                _redo_mask = hardware_defects_mask_cached
            try:
                IsolatedSources = PSF(
                    image=image,
                    input_yaml=input_yaml,
                ).fit(
                    epsf_model=_epsf_science,
                    sources=IsolatedSources,
                    plotTarget=False,
                    background_rms=_redo_rms,
                    mask=_redo_mask,
                )
            finally:
                input_yaml["gain"] = _redo_gain
            # Use origin=0 for consistent 0-based indexing (matching numpy arrays)
            ra_IsolatedSources, dec_IsolatedSources = imageWCS.all_pix2world(
                IsolatedSources["x_pix"].values,
                IsolatedSources["y_pix"].values,
                0,
            )
            IsolatedSources["RA"] = ra_IsolatedSources
            IsolatedSources["DEC"] = dec_IsolatedSources
            isolated_sources_legacy = os.path.join(
                write_dir, "SOURCES_" + input_yaml["base"] + ".csv"
            )
            isolated_sources_std = os.path.join(
                write_dir, f"ISOLATED_SOURCES_{input_yaml['base']}.csv"
            )

            for path in (isolated_sources_std, isolated_sources_legacy):
                # Write header comment and catalog data in a single open.
                with open(path, "w") as file:
                    file.write("# Output dictionary\n")
                    file.write(output_str)
                    IsolatedSources.to_csv(file, index=False, float_format="%.6f")

        #  Global Photometry
        if (
            image_sources is not None
            and input_yaml["photometry"].get("perform_global_photometry_sigma", None)
            is not None
        ):
            sigma_val = float(
                input_yaml["photometry"]["perform_global_photometry_sigma"]
            )
            fname = f"sources_{sigma_val:.0f}sigma_{base}.csv"
            fname_std = f"GLOBAL_PHOT_{sigma_val:.0f}SIGMA_{base}.csv"
            with open(os.path.join(write_dir, fname), "w") as file:
                file.write(output_str)
                image_sources.to_csv(file, index=False, float_format="%.6f")
            with open(os.path.join(write_dir, fname_std), "w") as file:
                file.write(output_str)
                image_sources.to_csv(file, index=False, float_format="%.6f")

        # The done-marker is written LAST: Output_*.csv existing asserts
        # that every per-image artifact above (additional targets, Calib
        # catalog, source lists) completed.  write_output_csv is atomic
        # (tmp + rename), so a crash leaves a reprocessable partial run
        # rather than a truncated file the resume gate would accept.
        write_output_csv(output_df, output_csv_path)

        end = time.time()

        _res_pairs = [
            ("Target", str(input_yaml.get("target_name") or "-")),
            ("Filter", str(input_yaml.get("imageFilter") or "-")),
            (
                "Detection",
                "detection" if output.get("is_detection") else "non-detection",
            ),
            ("S/N", _fnum(output.get("snr"), 2)),
            ("PSF mag", _pm(output.get("mag_psf"), output.get("mag_psf_err"))),
            ("AP mag", _pm(output.get("mag_ap"), output.get("mag_ap_err"))),
            ("ZP (PSF)", _pm(output.get("zp_psf"), output.get("zp_psf_err"))),
            ("ZP (AP)", _pm(output.get("zp_ap"), output.get("zp_ap_err"))),
            ("PSF flux", _fnum(output.get("flux_psf"))),
            ("AP flux", _fnum(output.get("flux_ap"))),
            ("Reduced chi2", _fnum(output.get("reduced_chi2"), 2)),
            ("Limiting mag", _fnum(output.get("limiting_mag"))),
            ("Limit consistent", str(output.get("limit_consistent", "-"))),
            ("PSF model", str(output.get("psf_model") or "none")),
            ("Image FWHM", f"{_fnum(output.get('image_fwhm'), 2)} px"),
        ]

        _flag_txt = "; ".join(
            s
            for s in (
                str(output.get("photometry_flags") or ""),
                "; ".join(
                    QualityFlag(int(output["quality_flags"])).flag_names()
                )
                if np.isfinite(output.get("quality_flags", np.nan))
                else "",
            )
            if s
        )
        _res_pairs += [
            ("Flags", _flag_txt or "none"),
        ]
        log_status(ascii_kv("PHOTOMETRY", _res_pairs, framed=True), ui=True)

        end_mem = _process_memory_gb()
        if end_mem is not None and start_mem is not None:
            _usage = (
                f"{end_mem[1]:.2f} GB peak RAM "
                f"({end_mem[0] - start_mem[0]:+.2f} GB during image)"
            )
        elif end_mem is not None:
            _usage = f"{end_mem[1]:.2f} GB peak RAM"
        else:
            _usage = ""
        log_status(
            final_summary(
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)),
                end - start,
                _usage,
            ),
            ui=True,
        )

    except Exception as e:
        log_exception(e)
        end = time.time()
        end_mem = _process_memory_gb()
        _mem_str = f", {end_mem[1]:.2f} GB peak RAM" if end_mem else ""
        logging.info(
            "Aborted: %s  (%.1f s%s)",
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)),
            end - start,
            _mem_str,
        )
        # Non-zero status so batch mode (_run_main_subprocess) counts this
        # image as failed rather than OK: returning None would exit 0.
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(run_photometry())
