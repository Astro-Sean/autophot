#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SFFT image subtraction. Limits BLAS/OpenMP threads at startup to avoid
'Thread creation failed: Resource temporarily unavailable' when run as a
subprocess or on HPC with strict process/thread limits.

Note: The resource_tracker "leaked semaphore" warning at shutdown can come from
the SFFT/numpy/NumExpr stack (internal use of multiprocessing primitives). This
script does not use multiprocessing; run with OMP_NUM_THREADS=1 and the caller
should use nCPU=1 when SFFT is enabled to minimise leaks and thread exhaustion.
"""

import argparse
import ast
import importlib.util
import logging
import os
import shutil
import sys
import time
import warnings

if __package__ in (None, ""):
    # Spawned as a standalone script (python run_sfft.py): expose the
    # repo root and anchor the package so relative imports resolve.
    sys.path.insert(
        0,
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    )
    __package__ = "autophot.subtraction"

# Limit BLAS/OpenMP threads before any scientific imports (avoids libgomp
# "Resource temporarily unavailable" when this script is run as a subprocess
# or alongside other parallel jobs).  This must happen before the package
# import below, which pulls in numpy and initialises the BLAS backend.
for _env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"
# Thread-count limits are applied via env vars above; affinity pinning is left
# to the scheduler / HPC job manager.

from ..core.functions import (
    ColoredLevelFormatter,
    set_size,
    safe_fits_write,
    border_msg,
    contiguous_zero_mask,
)

import numpy as np
import pandas as pd
from astropy.io import fits
import sfft  # Import the sfft package to check its version
from sfft.EasySparsePacket import Easy_SparsePacket
from sfft.EasyCrowdedPacket import Easy_CrowdedPacket
from sfft.utils.SkyLevelEstimator import SkyLevel_Estimator
from typing import Optional, Tuple

from ._kernel_size import (
    auto_kernel_half_width,
    kernel_edge_metrics,
    resolve_forceconv,
)

_SFFT_VERSION = str(getattr(sfft, "__version__", "unknown"))


# Simple logging function for early use (before main logger setup)
def _early_log(msg: str) -> None:
    """Print *msg* before the main logger is configured."""
    print(msg)


# ---------------------------------------------------------------------------
# Temp-file lifecycle.  Temp FITS are created before the main try block; any
# config error raised in between would otherwise leak full-frame files.  A
# module-level registry + atexit hook guarantees cleanup at process exit (the
# common subprocess mode) even if an exception bypasses the function-level
# finally.
# ---------------------------------------------------------------------------
_TEMP_FILES = set()


def _register_temp_file(path: str) -> None:
    _TEMP_FILES.add(path)
    if not getattr(_register_temp_file, "_registered", False):
        import atexit

        atexit.register(_cleanup_temp_files)
        _register_temp_file._registered = True


def _cleanup_temp_files() -> None:
    for _p in tuple(_TEMP_FILES):
        try:
            if os.path.isfile(_p):
                os.remove(_p)
        except Exception:
            pass
        _TEMP_FILES.discard(_p)


def _sidecar_path(path: str, suffix: str) -> str:
    """Return *path* with *suffix* inserted before the extension.

    ``"x.fits".replace(\".fits\", ...)`` is a no-op for inputs without a
    ``.fits`` extension (e.g. ``x.fit``) and can silently overwrite the input.
    """
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


# NumPy 2.0 compatibility: handle removed functions
# numpy.in1d was removed in NumPy 2.0, but SFFT still uses it
if not hasattr(np, "in1d"):
    # Add compatibility shim for numpy.in1d (removed in NumPy 2.0)
    def in1d(ar1, ar2, assume_unique=False, invert=False):
        """Compatibility shim for numpy.in1d (removed in NumPy 2.0)."""
        ar1 = np.asarray(ar1)
        ar2 = np.asarray(ar2)
        if assume_unique:
            ar2 = np.unique(ar2)
        mask = np.isin(ar1, ar2, assume_unique=assume_unique, invert=invert)
        return mask

    np.in1d = in1d
    _early_log("Added numpy.in1d compatibility shim for NumPy 2.x")

# SFFT <= 1.7.3 crowded-mode bug: AutoCrowdedPrep.GenSatMask hardcodes a
# SExParam without 'FLAGS' but still forwards ONLY_FLAGS, so every ECP call
# with a flag restriction dies in PY_SEx.PS on "FLAGS is required in
# SExParam".  Patch PY_SEx.PS to append 'FLAGS' whenever a flag restriction
# is requested but missing - the extra catalog column is harmless to
# callers that index by name (sparse mode already lists FLAGS).
def _ensure_flags_in_sexparam(sex_param, only_flags):
    """Append 'FLAGS' to SExParam when a FLAGS restriction is requested."""
    if only_flags is not None and sex_param is not None and "FLAGS" not in sex_param:
        return list(sex_param) + ["FLAGS"]
    return sex_param


try:
    import inspect as _inspect
    import functools as _functools

    from sfft.utils.pyAstroMatic.PYSEx import PY_SEx as _PY_SEx

    _orig_ps = _PY_SEx.PS
    if not getattr(_orig_ps, "_autophot_flags_patch", False):
        _ps_sig = _inspect.signature(_orig_ps)

        @_functools.wraps(_orig_ps)
        def _flags_safe_ps(*args, **kwargs):
            bound = _ps_sig.bind(*args, **kwargs)
            bound.apply_defaults()
            _p = bound.arguments
            _p["SExParam"] = _ensure_flags_in_sexparam(
                _p.get("SExParam"), _p.get("ONLY_FLAGS")
            )
            return _orig_ps(*bound.args, **bound.kwargs)

        _flags_safe_ps._autophot_flags_patch = True
        _PY_SEx.PS = staticmethod(_flags_safe_ps)
        _early_log(
            "Added PY_SEx FLAGS-in-SExParam shim for SFFT crowded-mode ONLY_FLAGS"
        )
except Exception as _shim_exc:
    _early_log(f"PY_SEx FLAGS shim not applied: {_shim_exc}")

# NumPy 2.0 compatibility: handle numpy.char removal
# Most modern code doesn't use numpy.char, but we provide fallback if needed
try:
    import numpy.char as np_char
except (ImportError, AttributeError):
    np_char = None

# Import new SFFT features (v1.5.0+)
try:
    from sfft.BSplineSFFT import (
        BSpline_Packet,
        BSpline_MatchingKernel,
        BSpline_DeCorrelation,
    )

    _HAS_BSPLINE = True
except ImportError:
    _HAS_BSPLINE = False

try:
    from sfft.utils.DeCorrelationCalculator import (
        DeCorrelation_Calculator as DeCorrelationCalculator,
    )

    _HAS_DECORRELATION = True
except ImportError:
    _HAS_DECORRELATION = False


def _odd(n: int) -> int:
    """Return n unchanged (as int).

    Historical note: this function used to round up to the next odd integer,
    based on the incorrect assumption that KerHW must be odd.  SFFT constructs
    the kernel as (2*KerHW + 1) x (2*KerHW + 1), so the *full kernel* is
    always odd-sized regardless of whether KerHW is even or odd.  Forcing KerHW
    to be odd (e.g. 4 -> 5) inflates the kernel from 9x9 to 11x11 for no reason.
    The function is kept for call-site compatibility but now just casts to int.
    """
    return int(n)


def _combine_output_masks(
    combined_invalid_mask: np.ndarray,
    prior_ban_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Union the no-data input mask with the universal source mask.

    A finite pixel inside the universal mask can carry raw input flux into
    the difference image - e.g. a saturated star whose template footprint
    was blanked leaves DIFF ~= SCI - Conv(~0) ~= SCI - and reads as a
    bright transient to downstream measurement.  Both mask layers must
    therefore be re-imposed on the output products, not just the NaN/zero
    input pixels.
    """
    out = np.asarray(combined_invalid_mask, dtype=bool).copy()
    if prior_ban_mask is not None and prior_ban_mask.shape == out.shape:
        out |= np.asarray(prior_ban_mask, dtype=bool)
    return out


def _remask_diff_fits(fits_path: str, invalid_mask: np.ndarray) -> Tuple[int, int]:
    """NaN out ``invalid_mask`` pixels in a FITS image, in place.

    Returns ``(n_newly_masked, n_invalid_total)``: how many previously
    finite pixels the mask invalidated and the total non-finite count
    afterwards, both wanted in the log to detect masked-pixel leakage.
    """
    with fits.open(fits_path, mode="update", memmap=False) as hdul:
        data = np.asarray(hdul[0].data)
        if data.shape != invalid_mask.shape:
            raise ValueError(
                f"invalid mask shape {invalid_mask.shape} != data shape {data.shape}"
            )
        out_dtype = data.dtype
        work = data.astype(float, copy=False)
        n_new = int(np.count_nonzero(np.isfinite(work) & invalid_mask))
        work[invalid_mask] = np.nan
        hdul[0].data = work.astype(out_dtype, copy=False)
        hdul.flush()
    return n_new, int(np.count_nonzero(~np.isfinite(work)))


def _achievable_finite_floor(frac_invalid_input: float) -> float:
    """Lowest finite fraction a healthy difference image may reach.

    A diff can be finite on at most ``1 - frac_invalid_input`` of the
    frame.  The tolerance below that bound scales with coverage: a fixed
    5-percentage-point margin would tolerate ~20% relative loss at 23%
    achievable coverage but only ~5% near full coverage.  The 5% absolute
    floor remains as a sanity bound for near-empty diffs.
    """
    achievable = 1.0 - float(frac_invalid_input)
    return max(0.05, achievable - min(0.05, 0.2 * achievable))


def _validate_diff_product(
    path: Optional[str],
    expected_shape: Tuple[int, int],
    frac_invalid_input: float,
) -> float:
    """Raise when a produced difference image is absent or degenerate.

    The difference may legitimately be NaN where the inputs were invalid,
    so the finite-fraction floor is derived from the input invalid
    fraction rather than a hard 100%.  ``frac_invalid_input`` should be
    the union of the invalid fractions over all inputs (no-data pixels
    plus any mask the diff will be blanked by), since a diff can be
    finite on at most ``1 - frac_invalid_input`` of the frame.

    The floor must stay below that achievable coverage with a small
    margin for pixels SFFT itself leaves NaN - a fixed minimum such as
    25% is unreachable once the inputs are more than ~70% invalid and
    would reject a perfect subtraction.
    """
    if not path or not os.path.isfile(path):
        raise RuntimeError("SFFT returned without writing the difference image.")
    with fits.open(path, memmap=False) as _hdl:
        _d = np.asarray(_hdl[0].data, dtype=float)
    if _d.shape != expected_shape:
        raise RuntimeError(
            f"Difference image shape {_d.shape} does not match the input "
            f"grid {expected_shape}."
        )
    _fin = np.isfinite(_d)
    _n_fin = int(_fin.sum())
    if _n_fin < 100:
        raise RuntimeError(
            "Difference image has fewer than 100 finite pixels; subtraction failed."
        )
    _fin_frac = float(_n_fin) / float(_d.size)
    _floor = _achievable_finite_floor(frac_invalid_input)
    if _fin_frac < _floor:
        raise RuntimeError(
            f"Difference image is only {_fin_frac * 100:.1f}% finite "
            f"(floor {_floor * 100:.1f}%); subtraction failed."
        )
    _std = float(np.std(_d[_fin]))
    if not (np.isfinite(_std) and _std > 0.0):
        raise RuntimeError(
            "Difference image is constant or all-NaN; subtraction failed."
        )
    return _fin_frac


def _resolve_kernel_regularization(
    mode: str,
    n_matched: int,
    sparse_threshold: int,
    lam: float,
    xy: Optional[np.ndarray],
) -> Optional[dict]:
    """Return BSP kernel-regularization kwargs, or None when disabled/unusable.

    ``mode`` is "auto" (enable only when ``n_matched`` < ``sparse_threshold``),
    "true", or "false".  ``xy`` are the (x, y) positions at which the Laplacian
    penalty is sampled (SFFT ``XY_REGULARIZE``) - the matched kernel-fit
    sources in FITS 1-based pixel coordinates.
    """
    mode = str(mode).strip().lower()
    enable = n_matched < int(sparse_threshold) if mode == "auto" else mode == "true"
    if not enable or xy is None:
        return None
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        return None
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) == 0:
        return None
    return {
        "REGULARIZE_KERNEL": True,
        "IGNORE_LAPLACIAN_KERCENT": True,
        "XY_REGULARIZE": xy,
        "WEIGHT_REGULARIZE": None,
        "LAMBDA_REGULARIZE": float(lam),
    }


def _to_dataframe(obj) -> pd.DataFrame:
    """Best-effort conversion of an SFFT table-like object to DataFrame."""
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    if hasattr(obj, "to_pandas"):
        try:
            return obj.to_pandas()
        except Exception:
            pass
    try:
        return pd.DataFrame(obj)
    except Exception:
        return pd.DataFrame()


def _pick_xy_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Find plausible x/y coordinate columns in an SFFT source catalog."""
    candidates = [
        ("X_IMAGE_REF_SCI_MEAN", "Y_IMAGE_REF_SCI_MEAN"),
        ("x_center", "y_center"),
        ("x", "y"),
        ("x_pix", "y_pix"),
        ("X_IMAGE", "Y_IMAGE"),
        ("X_IMAGE_SCI", "Y_IMAGE_SCI"),
        ("X_IMAGE_REF", "Y_IMAGE_REF"),
    ]
    for xcol, ycol in candidates:
        if xcol in df.columns and ycol in df.columns:
            return xcol, ycol
    return None, None


def _xy_from_sfft_catalog(df: pd.DataFrame) -> np.ndarray:
    """Return finite source positions as 0-based ``(x, y)`` pixels."""
    if df is None or df.empty:
        return np.empty((0, 2), dtype=float)
    xcol, ycol = _pick_xy_columns(df)
    if xcol is None:
        return np.empty((0, 2), dtype=float)
    x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[ycol], errors="coerce").to_numpy(dtype=float)
    xy = np.column_stack((x - 1.0, y - 1.0))
    return xy[np.isfinite(xy).all(axis=1)]


def _diff_source_residual_scale(
    diff_image: np.ndarray,
    xy: np.ndarray,
    radius: int = 4,
) -> Optional[float]:
    """Median absolute residual summed in small source apertures.

    This compares retry candidates on the source positions where kernel
    mismatch is visible.  Aperture sums are used instead of pixel medians so
    correlated positive and negative residual rings both count.
    """
    diff = np.asarray(diff_image, dtype=float)
    xy = np.asarray(xy, dtype=float)
    if diff.ndim != 2 or xy.size == 0:
        return None
    resids = []
    rad = max(1, int(round(radius)))
    ny, nx = diff.shape
    for x0, y0 in xy:
        if not np.isfinite((x0, y0)).all():
            continue
        xi, yi = int(round(x0)), int(round(y0))
        xlo, xhi = max(0, xi - rad), min(nx, xi + rad + 1)
        ylo, yhi = max(0, yi - rad), min(ny, yi + rad + 1)
        patch = diff[ylo:yhi, xlo:xhi]
        patch = patch[np.isfinite(patch)]
        if patch.size:
            resids.append(float(np.sum(np.abs(patch))))
    if not resids:
        return None
    return float(np.median(resids))


def _adopt_prior_free_retry(
    n_second: int,
    n_first: int,
    min_sources: int,
    resid_first: Optional[float],
    resid_second: Optional[float],
) -> bool:
    """Return True when a prior-free retry has enough evidence to adopt it."""
    if int(n_second) >= int(min_sources):
        # Without a residual metric the retry is not evidence of a *better*
        # fit, only of more sources.  Require a strict source-count gain so a
        # larger-but-worse prior-free match cannot silently replace a valid
        # vetted fit.
        if resid_first is None or resid_second is None:
            return int(n_second) > int(n_first)
        return resid_second <= 1.10 * resid_first
    if int(n_second) > int(n_first):
        return (
            resid_first is not None
            and resid_second is not None
            and resid_second <= 0.80 * resid_first
        )
    return False


def _cgroup_mem_available_gb() -> Optional[float]:
    """Free RAM inside the current cgroup (v2 or v1), in GB.

    Host ``/proc/meminfo`` overstates what a Slurm/Docker allocation may use;
    a budget based on it can trigger the OOM killer instead of shrinking the
    kernel.  Returns ``None`` when no cgroup limit is readable.
    """
    for max_path, cur_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(max_path, "r") as fh:
                _max = fh.read().strip()
            if not _max or _max == "max":
                continue
            _limit = float(_max)
            if _limit <= 0 or _limit >= 1e18:
                continue
            _used = 0.0
            try:
                with open(cur_path, "r") as fh:
                    _used = float(fh.read().strip())
            except (OSError, ValueError):
                pass
            return max(0.0, (_limit - _used) / (1024.0**3))
        except (OSError, ValueError):
            continue
    return None


def _host_mem_available_gb() -> Optional[float]:
    """Free host RAM in GB, or None when it cannot be read."""
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0**2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _resolve_max_mem_gb(raw: object) -> float:
    """SFFT RAM budget in GB. 0/invalid means auto: 80% of the smallest of
    the cgroup and host available memory, capped at 24 GB (6 GB when neither
    can be read)."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = 0.0
    if val > 0:
        return val
    candidates = [
        v
        for v in (_cgroup_mem_available_gb(), _host_mem_available_gb())
        if v is not None and v > 0
    ]
    if not candidates:
        return 6.0
    avail = min(candidates)
    return max(2.0, min(0.8 * avail, 24.0))


def _sfft_peak_mem_gb(
    npix: float,
    ker_hw: int,
    ker_order: int,
    bg_order: int,
    const_phot: bool,
) -> Tuple[float, int]:
    """Peak-RAM estimate (GB, NEQ) for one SFFT subtraction.

    Mirrors the dominant allocations in sfft.sfftcore.SFFTSubtract.ESS:
    the NEQ x NEQ float64 least-squares matrix (a second copy exists
    alongside it under ConstPhotRatio), the (1+Fij+Fpq) complex128
    Fourier stack held across both passes, the largest Hadamard 3D
    workspace, the (L0+L1) complex128 kernel-component planes used to
    apply the solved kernel, and a dozen image-sized buffers held by
    the prep/masked-image path.
    """
    hw = max(int(ker_hw), 1)
    fab = (2 * hw + 1) ** 2
    fij = (int(ker_order) + 1) * (int(ker_order) + 2) // 2
    fpq = (int(bg_order) + 1) * (int(bg_order) + 2) // 2
    neq = fij * fab + fpq
    gb = 1.0e9
    # LHMAT plus the Fortran-order copy LAPACK factorises in place; under
    # ConstPhotRatio a second NEQ-sized LHMAT_FSfree matrix coexists.
    lsmat = neq * neq * 8.0 * (3.0 if const_phot else 2.0) / gb
    fft_stack = (1 + fij + fpq) * npix * 16.0 / gb
    had = max(fij * fij, fij * fpq, fpq * fpq) * npix * 24.0 / gb
    kab = 2.0 * (2 * hw + 1) * npix * 16.0 / gb
    images = 12.0 * npix * 8.0 / gb
    solve = lsmat + fft_stack + had + images
    subtract = kab + fft_stack + 3.0 * npix * 16.0 / gb + images
    return max(solve, subtract), neq


def _sfft_fit_memory(
    npix: float,
    ker_hw: int,
    ker_order: int,
    bg_order: int,
    const_phot: bool,
    max_mem_gb: float,
    hw_floor: int,
) -> Tuple[int, int, float, int]:
    """Shrink (ker_order, ker_hw) until the SFFT estimate fits the budget.

    Kernel order drops first (it multiplies every kernel pixel in NEQ),
    then the largest half-width in [hw_floor, ker_hw] that fits is found
    by bisection.  Returns the possibly reduced parameters plus the final
    estimate and NEQ.
    """

    def _est(hw: int, ko: int) -> Tuple[float, int]:
        return _sfft_peak_mem_gb(npix, hw, ko, bg_order, const_phot)

    est, neq = _est(ker_hw, ker_order)
    while est > max_mem_gb and ker_order > 0:
        ker_order -= 1
        est, neq = _est(ker_hw, ker_order)
    if est > max_mem_gb:
        lo, hi = max(int(hw_floor), 1), int(ker_hw)
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            e_mid, _ = _est(mid, ker_order)
            if e_mid <= max_mem_gb:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            ker_hw = best
            est, neq = _est(ker_hw, ker_order)
    return int(ker_hw), int(ker_order), float(est), int(neq)


def _sfft_n_threads(raw: object) -> int:
    """CPU threads for SFFT subtraction. 0 means auto (min(4, cpus))."""
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = 0
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpu = os.cpu_count() or 1
    if n <= 0:
        n = min(4, n_cpu)
    return max(1, min(n, n_cpu, 16))


def _flag_mask_from_columns(
    df: pd.DataFrame,
    include_tokens: Tuple[str, ...],
    exclude_tokens: Tuple[str, ...] = (),
) -> np.ndarray:
    """
    Build a boolean mask from likely flag columns.

    Picks the matching flag-like column with the largest positive count.
    """
    if df.empty:
        return np.zeros(0, dtype=bool)
    best_mask = np.zeros(len(df), dtype=bool)
    best_count = 0
    for col in df.columns:
        c_low = str(col).strip().lower()
        if not all(tok in c_low for tok in include_tokens):
            continue
        if any(tok in c_low for tok in exclude_tokens):
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() == 0:
            continue
        vals = series.dropna().values
        uniq = np.unique(vals)
        # Keep to genuine 0/1 mask columns only.  Continuous PAC
        # columns (RATIO/DFSUM/ExpDVAR_PostAnomaly) can have just a
        # handful of unique values on sparse fields and were being
        # misread as anomaly flags.
        if len(uniq) == 0 or not np.isin(uniq, [0.0, 1.0]).all():
            continue
        col_mask = np.asarray(series.fillna(0).values > 0, bool)
        count = int(np.count_nonzero(col_mask))
        if count > best_count:
            best_count = count
            best_mask = col_mask
    return best_mask


def _coords_from_prep_data(prep_data_obj) -> np.ndarray:
    """Extract post-anomaly coordinates directly from prep_data keys when available."""
    if not isinstance(prep_data_obj, dict):
        return np.empty((0, 2), float)
    for key, value in prep_data_obj.items():
        key_l = str(key).lower()
        if "post" not in key_l or "anom" not in key_l:
            continue
        try:
            arr = np.asarray(value, dtype=float)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] >= 2 and arr.size > 0:
            return arr[:, :2]
    return np.empty((0, 2), float)


def _extract_anomaly_xy(prep_data_obj, matched_df: Optional[pd.DataFrame]) -> np.ndarray:
    """Extract post-anomaly coordinates from one SFFT prep result.

    Tries the prep-dict anomaly array first, then the SubSource catalog
    flag columns.  Returns an (N, 2) array (possibly empty).
    """
    anomaly_xy = _coords_from_prep_data(prep_data_obj)
    if anomaly_xy.size:
        return anomaly_xy

    cat_df = pd.DataFrame()
    if isinstance(prep_data_obj, dict) and "SExCatalog-SubSource" in prep_data_obj:
        cat_df = _to_dataframe(prep_data_obj.get("SExCatalog-SubSource"))
    if cat_df.empty and isinstance(matched_df, pd.DataFrame):
        cat_df = matched_df.copy()
    if cat_df.empty:
        return np.empty((0, 2), float)
    xcol, ycol = _pick_xy_columns(cat_df)
    if not (xcol and ycol):
        return np.empty((0, 2), float)
    pac_mask = _flag_mask_from_columns(
        cat_df,
        include_tokens=("post", "anom"),
        exclude_tokens=("prior",),
    )
    if pac_mask.size == len(cat_df) and np.any(pac_mask):
        # Prior-banned subsources were already excluded from
        # the kernel fit; flagging them would needlessly drop
        # nearby candidates during the retry feedback.
        ban_mask = _flag_mask_from_columns(
            cat_df,
            include_tokens=("prior", "ban"),
        )
        if ban_mask.size == len(cat_df):
            pac_mask = pac_mask & ~ban_mask
    if pac_mask.size != len(cat_df) or not np.any(pac_mask):
        return np.empty((0, 2), float)
    xy = cat_df.loc[pac_mask, [xcol, ycol]].copy()
    xy = xy.apply(pd.to_numeric, errors="coerce").dropna()
    return xy.to_numpy(float)


def _ban_disk_mask(
    xy_1based: np.ndarray, shape: Tuple[int, int], radius_px: float
) -> np.ndarray:
    """Rasterise a disk of ``radius_px`` around each banned position.

    ``xy_1based`` uses the SExtractor/FITS 1-based pixel convention (the
    same convention SFFT's XY_PriorBan list arrives in), so pixel (x, y)
    of the mask corresponds to coordinate (x + 1, y + 1).
    """
    ny, nx = int(shape[0]), int(shape[1])
    mask = np.zeros((ny, nx), dtype=bool)
    arr = np.asarray(xy_1based, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0 or radius_px <= 0:
        return mask
    yy, xx = np.ogrid[:ny, :nx]
    r2 = float(radius_px) ** 2
    for bx, by in arr:
        if not (np.isfinite(bx) and np.isfinite(by)):
            continue
        mask |= (xx - (bx - 1.0)) ** 2 + (yy - (by - 1.0)) ** 2 <= r2
    return mask


def _prior_ban_solve_xy(
    xy_1based: Optional[np.ndarray], ban_disk_mask: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """Expand a prior-ban list into every pixel inside the ban disks.

    SFFT's sparse-mode XY_PriorBan applies a single-pixel label lookup
    (SFFTLmap[int(x-0.5), int(y-0.5)]): a ban point that misses the
    island containing the banned flux silently does nothing.  Spraying
    the whole disk means any SubSource island overlapping the disk is
    banned, so a centroid offset between the catalogue position and the
    island carrying the transient's flux can no longer evade the ban.
    """
    if ban_disk_mask is None:
        return xy_1based
    dy, dx = np.nonzero(ban_disk_mask)
    if dy.size == 0:
        return xy_1based
    disk_xy = np.column_stack([dx + 1.0, dy + 1.0])
    if xy_1based is None or len(xy_1based) == 0:
        return disk_xy
    merged = np.vstack([np.asarray(xy_1based, dtype=float), disk_xy])
    return np.unique(np.round(merged, 3), axis=0)


def _ban_coverage_stats(
    active_mask: np.ndarray,
    xy_1based: np.ndarray,
    radius_px: float,
) -> dict:
    """Verify banned positions are actually excluded from the solve.

    ``active_mask`` is SFFT's ``Active-Mask`` (True = the pixel fed the
    kernel/flux-scale solve).  For each banned position we count the
    active pixels inside a ``radius_px`` disk; a position with active
    pixels left inside the disk is a verifiable ban failure.
    """
    ny, nx = active_mask.shape
    arr = np.asarray(xy_1based, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return {"n_total": 0, "n_covered": 0, "n_missed": 0, "active_px": 0}
    yy, xx = np.ogrid[:ny, :nx]
    r = max(float(radius_px), 1.5)
    r2 = r * r
    n_covered = 0
    active_px = 0
    for bx, by in arr:
        if not (np.isfinite(bx) and np.isfinite(by)):
            n_covered += 1
            continue
        disk = (xx - (bx - 1.0)) ** 2 + (yy - (by - 1.0)) ** 2 <= r2
        n_act = int(np.count_nonzero(active_mask & disk))
        active_px += n_act
        if n_act == 0:
            n_covered += 1
    n_total = int(arr.shape[0])
    return {
        "n_total": n_total,
        "n_covered": n_covered,
        "n_missed": n_total - n_covered,
        "active_px": int(active_px),
    }


def _write_post_anomaly_sources_csv(
    prep_data_obj,
    matched_df: Optional[pd.DataFrame],
    out_dir_path: str,
    out_base_name: str,
    extra_xy: Optional[np.ndarray] = None,
) -> int:
    """
    Export post-anomaly source coordinates for optional retry feedback.

    Output: SFFT_PostAnomaly_Sources_<base>.csv with x/y columns in SCI/REF mean frame.
    ``extra_xy`` unions in anomalies collected from other ESP attempts
    (e.g. a rejected prior-free exploratory pass whose prep_data is
    discarded with the unadopted result).
    """
    out_csv = os.path.join(
        out_dir_path, f"SFFT_PostAnomaly_Sources_{out_base_name}.csv"
    )
    anomaly_xy = _extract_anomaly_xy(prep_data_obj, matched_df)

    if extra_xy is not None:
        _extra = np.asarray(extra_xy, dtype=float).reshape(-1, 2)
        _extra = _extra[np.isfinite(_extra).all(axis=1)]
        if _extra.size:
            anomaly_xy = (
                _extra
                if anomaly_xy.size == 0
                else np.vstack([anomaly_xy, _extra])
            )

    if anomaly_xy.size == 0:
        # Keep state explicit: remove stale file from prior runs.
        try:
            if os.path.exists(out_csv):
                os.remove(out_csv)
        except Exception:
            pass
        return 0

    # Deduplicate and write standardized columns.
    df_anom = pd.DataFrame(
        anomaly_xy, columns=["X_IMAGE_REF_SCI_MEAN", "Y_IMAGE_REF_SCI_MEAN"]
    )
    df_anom = df_anom.replace([np.inf, -np.inf], np.nan).dropna()
    if df_anom.empty:
        return 0
    df_anom = df_anom.drop_duplicates().reset_index(drop=True)
    df_anom.to_csv(out_csv, index=False, float_format="%.6f")
    logging.getLogger(__name__.rsplit(".", 1)[-1]).info(
        f"Exported {len(df_anom)} post-anomaly sources for feedback: {out_csv}"
    )
    return int(len(df_anom))


def run_sfft() -> Optional[int]:
    """
    SFFT (Sparse Field Flux Transport) image subtraction pipeline.
    Performs image subtraction between a science image and a reference image using
    the sfft backends. Supports crowded-field mode, masking, and diagnostic plotting.
    Returns 1 on success, None on fatal error.
    """

    # --- Setup Logging ---
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
        )
        # Add ANSI highlighting for WARN/ERROR/DEBUG in the console.
        # ColoredLevelFormatter wraps lines itself (max_width=90).
        root_logger = logging.getLogger()
        for h in root_logger.handlers:
            h.setFormatter(ColoredLevelFormatter(use_color=True))
    logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
    warnings.filterwarnings("ignore")
    t0_total = time.time()

    def _interp(msg: str, args: tuple) -> str:
        if args:
            try:
                msg = msg % args
            except (TypeError, ValueError, KeyError):
                pass
        return msg

    def log_info(msg: str, *args) -> None:
        msg = _interp(msg, args)
        try:
            logger.info(msg)
        except Exception:
            print(msg)  # Fallback if logging not configured

    def log_warning(msg: str, *args) -> None:
        msg = _interp(msg, args)
        try:
            logger.warning(msg)
        except Exception:
            print(msg)  # Fallback if logging not configured

    # --- Print SFFT Version ---
    log_info(f"Using SFFT version: {sfft.__version__}")

    # --- CLI Argument Parsing ---
    parser = argparse.ArgumentParser(description="SFFT image subtraction.")
    parser.add_argument("-sci", type=str, required=True, help="Science FITS file path.")
    parser.add_argument(
        "-ref", type=str, required=True, help="Reference FITS file path."
    )
    parser.add_argument(
        "-diff", type=str, default=None, help="Output difference FITS path."
    )
    parser.add_argument(
        "-out_base",
        type=str,
        default=None,
        help="Base name for output files (overrides derivation from science filename).",
    )
    parser.add_argument("-mask", type=str, default=None, help="Boolean mask FITS path.")
    parser.add_argument(
        "-crowded", action="store_true", help="Use crowded-field solver."
    )

    # Match HOTPANTS: default 0 (constant kernel). Pipeline passes this from config.
    parser.add_argument(
        "-kernel_order",
        type=int,
        default=0,
        help="Kernel polynomial order (0 = constant, like HOTPANTS -ko).",
    )
    parser.add_argument(
        "-bg_order",
        type=int,
        default=0,
        help="Background spatial polynomial order (0=constant). Science and reference are assumed background-subtracted (pipeline subtracts both).",
    )

    parser.add_argument(
        "-kernel_half_width", type=float, default=0, help="Kernel half width."
    )
    parser.add_argument(
        "-kernel_hw_fwhm_multiplier",
        type=float,
        default=2.5,
        help="Multiplier applied to the PSF-difference FWHM in kernel sizing: "
        "kernel_hw = max(ceil(mult * FWHM_conv), ceil(1.5 * FWHM_broad)) where "
        "FWHM_conv = sqrt(FWHM_broad^2 - FWHM_narrow^2). "
        "Higher values give larger kernels (more fitting freedom, slower). Default 2.5.",
    )
    parser.add_argument(
        "-masked_sources",
        type=str,
        default="[]",
        help='List of [x, y] pairs to ban, e.g., "[[12.3, 45.6], [78.9, 10.2]]".',
    )
    parser.add_argument(
        "-masked_source_disk_px",
        type=float,
        default=0.0,
        help="If >0, rasterise each banned position into a disk of this "
        "radius (px) for solve-side exclusion: in sparse mode the disk "
        "pixels are added to XY_PriorBan so an island overlapping the "
        "disk is banned even when the listed position misses the segment; "
        "in crowded mode the disks are OR'ed into PriorBanMask (the only "
        "ban channel ECP honours).  The disks are never imposed on the "
        "output mask - banning a position from the solve must not erase "
        "it from the difference image. 0 disables.",
    )
    parser.add_argument(
        "-target_xy",
        type=str,
        default="[]",
        help="Optional [x, y] of the photometry target (1-based FITS "
        "coordinates).  Used only to verify and report how many pixels "
        "around the target were still active in the kernel solve "
        "(TGTACTPX/TGTBANOK header cards); has no effect on the fit.",
    )
    parser.add_argument(
        "-matching_sources",
        type=str,
        default="[]",
        help="List of [x, y] pairs to preselect, same format as above.",
    )
    parser.add_argument(
        "-detect_thresh",
        type=float,
        default=None,
        help="SExtractor DETECT_THRESH (sigma). If None, uses 1.5 for sparse, 3.0 for crowded.",
    )
    parser.add_argument("-plot", action="store_true", help="Generate diagnostic plots.")
    parser.add_argument(
        "-plot_format",
        type=str,
        default="png",
        help="Diagnostic plot file format: png (default) or svg.",
    )
    parser.add_argument(
        "-forceconv",
        type=str,
        default="REF",
        help="Which image to convolve: REF (convolve reference, DIFF=SCI-conv(REF)), "
        "SCI (convolve science, DIFF=conv(SCI)-REF), or AUTO (SFFT chooses by FWHM). "
        "REF is correct when science PSF is broader; SCI when reference is broader.",
    )

    # Pass gain/saturate values so SFFT does not depend on headers (avoids KeyError when SATURATE missing).
    parser.add_argument(
        "-gain_sci",
        type=float,
        default=None,
        help="Science image gain (e/ADU). If set, written to FITS before SFFT.",
    )
    parser.add_argument(
        "-gain_ref", type=float, default=None, help="Reference image gain (e/ADU)."
    )
    parser.add_argument(
        "-saturate_sci",
        type=float,
        default=None,
        help="Science saturation (ADU). Use a large value (e.g. 1e30) for no limit.",
    )
    parser.add_argument(
        "-saturate_ref", type=float, default=None, help="Reference saturation (ADU)."
    )

    # SExtractor background mesh: smaller BACK_SIZE => finer mesh (better for gradients/hosts),
    # but can overfit noise if too small. Typical values: 32, 64, 128.
    parser.add_argument(
        "-back_size",
        type=int,
        default=64,
        help="SExtractor BACK_SIZE (mesh cell size, px).",
    )
    parser.add_argument(
        "-back_filtersize",
        type=int,
        default=3,
        help="SExtractor BACK_FILTERSIZE (median filter size, mesh cells).",
    )
    parser.add_argument(
        "-backphototype",
        type=str,
        default="LOCAL",
        help="SExtractor BACKPHOTO_TYPE for source photometry background: LOCAL or GLOBAL.",
    )
    parser.add_argument(
        "-constphotratio",
        type=str,
        default="false",
        help="SFFT ConstPhotRatio: 'true' uses a spatially-constant solved flux "
        "scaling (SFFT default); 'false' fits a spatially-varying scaling "
        "polynomial (like HOTPANTS). The kernel scale comes from the "
        "least-squares fit in both modes -- it is NOT pinned to the "
        "SExtractor photometric ratio.",
    )
    parser.add_argument(
        "-only_flags",
        type=str,
        default="0,1,16,17",
        help="Comma-separated SExtractor FLAGS values to keep (e.g. '0,1'); use 'none' to disable. "
        "Default excludes blended sources (FLAGS & 2) which bias flux scaling. "
        "FLAGS=1 (near edge) and FLAGS=16 (near NaN) kept for masked/resampled images. "
        "Fallback to permissive '0,1,2,3,16,17,18,19' is handled by templates.py on failure.",
    )
    parser.add_argument(
        "-cvrej_magd_thresh",
        type=float,
        default=0.12,
        help="SFFT coarse variable-rejection magnitude-difference threshold.",
    )
    parser.add_argument(
        "-evrej_ratio_thresh",
        type=float,
        default=6.0,
        help="SFFT elaborate variable-rejection ratio threshold.",
    )
    parser.add_argument(
        "-evrej_safe_magdev",
        type=float,
        default=0.04,
        help="SFFT elaborate variable-rejection safe magnitude-deviation threshold.",
    )
    parser.add_argument(
        "-pac_ratio_thresh",
        type=float,
        default=4.0,
        help="SFFT post-anomaly-check ratio threshold.",
    )
    parser.add_argument(
        "-allow_crowded_bg_order_override",
        type=str,
        default="false",
        help="If true and crowded mode with bg_order=0, override to bg_order=2.",
    )
    parser.add_argument(
        "-star_ext_iter",
        type=int,
        default=1,
        help="SFFT StarExt_iter (source extension iterations). If None, uses defaults (4 for sparse, 2 for crowded). Higher values (6-8) improve deblending but are slower.",
    )
    parser.add_argument(
        "-use_bspline_kernel",
        type=str,
        default="false",
        help="Use B-Spline kernel matching (SFFT v1.5.0+). Requires CUDA/Cupy backend. 'true' enables B-Spline kernel for complex PSF variations.",
    )
    parser.add_argument(
        "-regularize_kernel",
        type=str,
        default="auto",
        help=(
            "B-Spline kernel regularization (Hu et al. 2024; Cupy backend only). "
            "Applies a Laplacian penalty on the matching kernel's second "
            "derivatives to suppress delta-basis overfitting. "
            "'auto' enables it when matched sources < -regularize_sparse_threshold; "
            "'true'/'false' force on/off."
        ),
    )
    parser.add_argument(
        "-regularize_lambda",
        type=float,
        default=1e-6,
        help="Regularization strength lambda for -regularize_kernel (SFFT LAMBDA_REGULARIZE).",
    )
    parser.add_argument(
        "-regularize_sparse_threshold",
        type=int,
        default=30,
        help="With -regularize_kernel=auto, enable regularization only when matched sources fall below this count.",
    )
    parser.add_argument(
        "-kernel_noise_thresh",
        type=float,
        default=0.12,
        help="Warn when the realized kernel's wing noise (outer-annulus MAD / peak) exceeds this level; marks an under-constrained solve.",
    )
    parser.add_argument(
        "-decorrelate_noise",
        type=str,
        default="false",
        help="Apply noise decorrelation to difference image (SFFT v1.5.0+). 'true' whitens correlated noise. Disabled by default.",
    )
    parser.add_argument(
        "-save_decorrelated",
        type=str,
        default="false",
        help="Save decorrelated difference image separately as *_decorr.fits. 'true' saves both versions. Disabled by default.",
    )
    parser.add_argument(
        "-kernel_hw_min",
        type=int,
        default=3,
        help="Minimum kernel half-width in pixels.",
    )
    parser.add_argument(
        "-kernel_hw_max",
        type=int,
        default=50,
        help="Maximum kernel half-width in pixels.",
    )
    parser.add_argument(
        "-min_prior_sources",
        type=int,
        default=3,
        help="Minimum number of vetted prior point sources required for kernel fitting.",
    )
    parser.add_argument(
        "-allow_unvetted_source_retry",
        type=str,
        default="true",
        help="If true, keep vetted prior sources even when < min_prior_sources; SFFT uses them as preferred sources.",
    )
    parser.add_argument(
        "-self_match_min_sources",
        type=int,
        default=20,
        help=(
            "If SFFT keeps fewer matches than this after a prior run, "
            "try one self-match run."
        ),
    )
    parser.add_argument(
        "-coarse_var_rejection",
        type=str,
        default="false",
        help="Enable SFFT coarse variable-star rejection (true/false).",
    )
    parser.add_argument(
        "-elabo_var_rejection",
        type=str,
        default="false",
        help="Enable SFFT elaborate variable-star rejection (true/false).",
    )
    parser.add_argument(
        "-match_tol_factor",
        type=float,
        default=3.0,
        help=(
            "Divisor on SFFT's auto-computed cross-match tolerance: "
            "UMatchTol = sqrt((FWHM_REF/mtf)^2 + (FWHM_SCI/mtf)^2). "
            "LARGER values give a TIGHTER tolerance (SFFT default 3.0 "
            "-> ~0.47*FWHM).  Smaller values relax it (2.0 -> ~0.7*FWHM), "
            "which admits more positional mismatches into the kernel fit."
        ),
    )
    parser.add_argument(
        "-point_source_min_ellip",
        type=float,
        default=0.3,
        help=(
            "SFFT PointSource_MINELLIP: minimum ellipticity for a source to "
            "be classified as a point source. Sources with ellipticity below "
            "this are considered extended and excluded from kernel fitting. "
            "Default 0.3 (SFFT default). Lower = more permissive."
        ),
    )
    parser.add_argument(
        "-backend",
        type=str,
        default="numpy",
        help=(
            "SFFT compute backend: 'numpy' (CPU, default) or 'cupy' (NVIDIA "
            "GPU; requires cupy installed and SFFT's Cupy path). Falls back "
            "to Numpy when cupy is unavailable."
        ),
    )
    parser.add_argument(
        "-cuda_device",
        type=str,
        default="0",
        help="CUDA device index used when -backend cupy (default 0).",
    )
    parser.add_argument(
        "-num_threads",
        type=int,
        default=0,
        help=(
            "CPU threads for SFFT subtraction internals (pyFFTW plans and "
            "numba kernels in the Numpy backend). 0 = auto (min(4, cpus))."
        ),
    )
    parser.add_argument(
        "-max_memory_gb",
        type=float,
        default=0.0,
        help=(
            "Peak-RAM budget (GB) for the SFFT linear-solve/subtraction "
            "allocations. 0 = auto (80%% of MemAvailable, capped 24 GB). "
            "Behaviour when the estimate exceeds it is set by "
            "-memory_policy."
        ),
    )
    parser.add_argument(
        "-memory_policy",
        type=str,
        default="shrink",
        choices=("shrink", "fallback", "ignore"),
        help=(
            "Over-budget policy: 'shrink' reduces kernel order then "
            "half-width to fit (default); 'fallback' refuses so the "
            "caller falls back without degrading the kernel; 'ignore' "
            "logs the estimate and runs the full kernel anyway."
        ),
    )
    args = parser.parse_args()

    # --- Parse Coordinate Lists ---
    def parse_xy_list(s: str) -> Optional[np.ndarray]:
        """
        Parse a string representing a list of [x, y] pairs.

        Accepted formats:
          - "[[x1, y1], [x2, y2]]"
          - "[x1, y1]" (single pair)
          - "[x1, y1, x2, y2]" (flat list, reshaped to Nx2)
        """
        s = (s or "").strip()
        if s in ("", "[]", "None"):
            return None
        try:
            obj = ast.literal_eval(s)
            coords_array = np.array(obj, dtype=float)
            if coords_array.ndim == 1:
                if coords_array.size == 2:
                    coords_array = coords_array.reshape(1, 2)
                elif coords_array.size % 2 == 0:
                    coords_array = coords_array.reshape(-1, 2)
                else:
                    raise ValueError(
                        "Must contain an even number of values to form [x, y] pairs."
                    )
            if coords_array.ndim != 2 or coords_array.shape[1] != 2:
                raise ValueError("Must be a list of [x, y] pairs.")
            if not np.all(np.isfinite(coords_array)):
                n_bad = int(np.sum(~np.isfinite(coords_array).all(axis=1)))
                log_warning(
                    f"{n_bad} coordinate pairs contain non-finite values in '{s}'; "
                    "they will be removed during validation."
                )
                # Don't reject here; _sanitize_xy_sources will clean them
            return coords_array
        except Exception as e:
            log_warning(f"Could not parse list '{s}': {e}. Ignoring.")
            return None

    masked_sources = parse_xy_list(args.masked_sources)
    matching_sources = parse_xy_list(args.matching_sources)
    if masked_sources is not None:
        log_info(f"Masked sources: {masked_sources.shape[0]}")
    else:
        log_info("No masked sources provided.")

    if matching_sources is not None and matching_sources.shape[0] > 0:
        log_info(f"Matching sources (prior): {matching_sources.shape[0]}")
    else:
        matching_sources = None
        log_info("No prior matching sources; SFFT will perform source matching.")

    # --- Validate Inputs ---
    FITS_SCI = args.sci
    FITS_REF = args.ref

    for path, name in [(FITS_SCI, "Science"), (FITS_REF, "Reference")]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} FITS not found: {path}")
        try:
            with fits.open(path) as hdul:
                if len(hdul) == 0 or hdul[0].data is None:
                    raise ValueError(f"{name} FITS has no primary image data.")
                _d = np.asarray(hdul[0].data)
                if _d.ndim != 2 or _d.size == 0:
                    raise ValueError(
                        f"{name} FITS primary data is not a non-empty 2-D image "
                        f"(shape={_d.shape})."
                    )
        except Exception as e:
            raise ValueError(f"Invalid {name} FITS: {e}")

    # --- Output Paths ---
    out_dir = os.path.dirname(os.path.abspath(FITS_SCI)) or "."
    # Standardize to the same "base" used by main.py (remove suffixes, normalize
    # punctuation), so output file names include the FITS filename stem.
    if args.out_base:
        out_base = args.out_base
    else:
        fits_sci_stem = os.path.splitext(os.path.basename(FITS_SCI))[0]
        out_base = fits_sci_stem.replace(" ", "_").replace(".", "_")
    FITS_DIFF = args.diff or os.path.join(out_dir, f"diff_{os.path.basename(FITS_SCI)}")

    # --- Load Headers (Once) ---
    # Keep the on-disk float dtype (promoting integer data to float32) rather
    # than forcing float64: these copies feed statistics, the NaN sync below,
    # and the temp FITS write - all safe at source precision - while float64
    # would double this wrapper's share of peak memory and also double the
    # size of the synced FITS that SFFT then loads.
    def get_fits_info(fits_path: str) -> Tuple[fits.Header, np.ndarray]:
        """Load header and image data from a FITS file."""
        with fits.open(fits_path, memmap=False) as hdul:
            header = hdul[0].header.copy()
            data = np.asarray(hdul[0].data)
            if data.dtype.kind == "f":
                data = np.array(data)
            else:
                data = data.astype(np.float32)
            return header, data

    hdr_sci, data_sci = get_fits_info(FITS_SCI)
    hdr_ref, data_ref = get_fits_info(FITS_REF)

    # --- Astrometric validation ---
    # SFFT assumes the two inputs already share a pixel grid.  A WCS offset
    # or scale error produces a "successful" subtraction with a garbage
    # difference image, so reject it here rather than downstream.
    try:
        from ..pipeline.wcs import _pixel_scales_deg
        from astropy.wcs import WCS

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _w_sci = WCS(hdr_sci, relax=True)
            _w_ref = WCS(hdr_ref, relax=True)
        if _w_sci.has_celestial and _w_ref.has_celestial:
            _sc_sci = np.asarray(_pixel_scales_deg(_w_sci))[:2]
            _sc_ref = np.asarray(_pixel_scales_deg(_w_ref))[:2]
            _ratio = _sc_sci / np.where(_sc_ref == 0, np.nan, _sc_ref)
            if not np.all(np.isfinite(_ratio)) or np.any(
                (_ratio < 0.99) | (_ratio > 1.01)
            ):
                raise RuntimeError(
                    "Science and reference pixel scales differ "
                    f"(ratios={_ratio}); SFFT requires a common grid."
                )
            # Map the reference CRPIX through the science WCS.  On a common
            # grid this is an identity to well below a pixel.
            _rc = _w_ref.wcs.crpix
            _ra, _dec = _w_ref.all_pix2world(_rc[0] - 1.0, _rc[1] - 1.0, 0)
            _xs, _ys = _w_sci.all_world2pix(_ra, _dec, 0)
            _off_px = float(np.hypot(_xs - (_rc[0] - 1.0), _ys - (_rc[1] - 1.0)))
            if not np.isfinite(_off_px) or _off_px > 0.5:
                raise RuntimeError(
                    "Science and reference WCS are not on a common grid "
                    f"(CRPIX maps {_off_px:.2f} px away); align them before SFFT."
                )
            log_info(
                f"WCS grid check passed: scale ratios={_ratio[0]:.5f}/"
                f"{_ratio[1]:.5f}, CRPIX offset={_off_px:.3f} px."
            )
        else:
            log_warning(
                "One or both inputs lack a celestial WCS; assuming the caller "
                "already placed them on a common pixel grid."
            )
    except RuntimeError:
        raise
    except Exception as _wcs_e:
        log_warning(f"WCS grid validation could not run ({_wcs_e}); continuing.")

    # --- Per-image shape validation ---
    if data_sci.shape != data_ref.shape:
        raise ValueError(
            f"Science and reference image shapes do not match: "
            f"sci={data_sci.shape} vs ref={data_ref.shape}. "
            f"Ensure both images are resampled to a common grid (SWarp) before SFFT."
        )

    # Build a combined invalid-pixel mask from both inputs so that no-data regions
    # (NaN or contiguous exact-zero blocks, e.g. from SWarp padding) in either
    # image are masked in BOTH images before passing to SFFT.  This prevents
    # SFFT from fitting the convolution kernel across image-boundary padding or
    # chip gaps where only one image has valid data.  Isolated exact-zero pixels
    # are kept: on integer-quantized data they are legitimate measurements, not
    # padding.
    invalid_sci = ~np.isfinite(data_sci) | contiguous_zero_mask(data_sci)
    invalid_ref = ~np.isfinite(data_ref) | contiguous_zero_mask(data_ref)
    combined_invalid_mask = invalid_sci | invalid_ref

    # --- Per-image NaN/invalid fraction warning ---
    _n_pixels = float(data_sci.size)
    _frac_invalid_sci = float(np.count_nonzero(invalid_sci)) / _n_pixels
    _frac_invalid_ref = float(np.count_nonzero(invalid_ref)) / _n_pixels
    _frac_invalid_max = max(_frac_invalid_sci, _frac_invalid_ref)
    if _frac_invalid_max > 0.50:
        log_warning(
            f"High invalid-pixel fraction: sci={_frac_invalid_sci * 100:.1f}%, "
            f"ref={_frac_invalid_ref * 100:.1f}%. SFFT kernel fitting may fail or "
            f"produce poor results with >50% invalid pixels."
        )
    elif _frac_invalid_max > 0.25:
        log_info(
            f"Moderate invalid-pixel fraction: sci={_frac_invalid_sci * 100:.1f}%, "
            f"ref={_frac_invalid_ref * 100:.1f}%."
        )
    if np.any(combined_invalid_mask):
        log_info(
            f"Combined invalid mask: {int(np.count_nonzero(combined_invalid_mask))} pixels "
            f"({float(np.count_nonzero(combined_invalid_mask)) / _n_pixels * 100:.1f}%) "
            "will be forced to NaN in both images before SFFT."
        )

    # --- Load Mask (Optional) ---
    # Loaded before the input NaN-sync so the union mask can reach the fit:
    # ESP has no pixel-mask argument, so NaN-ing the union into the synced
    # inputs is the only way to keep these pixels out of the kernel solve
    # (SFFT's NaNmask -> ProZone removes them from ActiveMask).
    prior_ban_mask = None
    if args.mask:
        try:
            mask_raw = fits.getdata(args.mask)
            if mask_raw.dtype != bool:
                mask_raw = mask_raw.astype(bool)

            # FITS and numpy both use row-major (row=y, col=x) storage, so the
            # mask written by the pipeline should already be in the correct
            # orientation and no transposition is needed.  The previous heuristic
            # (pick the orientation whose unmasked science median is closest to 0)
            # was unreliable on background-subtracted images because both
            # orientations give median ~ 0, making the choice effectively random.
            if mask_raw.shape == data_sci.shape:
                prior_ban_mask = mask_raw
                log_info(
                    f"Loaded mask: shape {mask_raw.shape}, "
                    f"{int(np.count_nonzero(mask_raw))} masked pixels."
                )
                _mask_frac = float(np.mean(prior_ban_mask))
                if _mask_frac > 0.90:
                    log_warning(
                        f"Supplied mask flags {_mask_frac * 100:.1f}% of the "
                        "frame; check the mask convention (expected 1 = masked)."
                    )
            else:
                raise ValueError(
                    f"Mask shape {mask_raw.shape} does not match science shape {data_sci.shape}. "
                    "Ensure the universal_mask.fits was written with the same spatial grid as "
                    "the science image (no transposition is applied)."
                )
        except Exception as e:
            # The universal mask is the only saturation/defect defence when
            # MaskSatContam is disabled.  Silently dropping an explicitly
            # supplied mask reintroduces false transients, so make it fatal.
            raise RuntimeError(
                f"Could not load mask '{args.mask}': {e}.  Refusing to run "
                "without an explicitly supplied mask."
            ) from e

    # Output invalid mask: no-data inputs plus the universal source mask
    # (saturated footprints, defects).  SFFT only masks pixels it detects
    # as unusable; a finite pixel inside our mask can keep raw science
    # flux in the diff and read as a transient, so the full mask is
    # re-imposed on every output product below.
    output_invalid_mask = _combine_output_masks(combined_invalid_mask, prior_ban_mask)
    # Union invalid fraction: the diff can be finite on at most
    # 1 - _frac_output_invalid of the frame, so this - not the per-input
    # maximum - sets the achievable coverage for the validation floors.
    _frac_output_invalid = float(np.mean(output_invalid_mask))
    n_src_only = int(np.count_nonzero(output_invalid_mask & ~combined_invalid_mask))
    if n_src_only:
        log_info(
            f"Output invalid mask: {int(np.count_nonzero(output_invalid_mask))} pixels "
            f"({_frac_output_invalid * 100:.1f}%) = invalid inputs "
            f"({int(np.count_nonzero(combined_invalid_mask))}) + source-mask-only "
            f"({n_src_only})."
        )

    # Create temporary FITS files for SFFT input.  We do NOT mutate the
    # original science / template files (they may be reused on retry paths such
    # as post-anomaly feedback); the temps also receive the GAIN/SATURATE
    # header injection from _ensure_gain_saturate below.
    _temp_sci_path = os.path.join(out_dir, f"._sfft_sci_sync_{os.getpid()}.fits")
    _temp_ref_path = os.path.join(out_dir, f"._sfft_ref_sync_{os.getpid()}.fits")
    _temp_paths_created = []
    try:
        if np.any(output_invalid_mask):
            # Fill in place on our private copies: the pixels being forced to
            # NaN are exactly the ones SFFT must not see (no-data inputs and
            # the saturated/defect source mask), and reusing the same arrays
            # avoids a second pair of full-frame copies.
            data_sci[output_invalid_mask] = np.nan
            data_ref[output_invalid_mask] = np.nan
        safe_fits_write(_temp_sci_path, data_sci, hdr_sci, overwrite=True)
        safe_fits_write(_temp_ref_path, data_ref, hdr_ref, overwrite=True)
        _temp_paths_created = [_temp_sci_path, _temp_ref_path]
        for _t in _temp_paths_created:
            _register_temp_file(_t)
        FITS_SCI = _temp_sci_path
        FITS_REF = _temp_ref_path
        log_info(
            "Synchronized FITS written to temporary files for SFFT input "
            "(originals are never modified)."
        )
    except Exception as e:
        log_warning(
            f"Failed to write temp FITS: {e}. Using original files (may mutate "
            "GAIN/SATURATE headers)."
        )
        # If temp write fails, fall back to original paths (FITS_SCI/FITS_REF unchanged)

    def _sanitize_xy_sources(
        xy: Optional[np.ndarray],
        label: str,
        width: int,
        height: int,
        invalid_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        Keep source lists permissive but valid:
        - remove non-finite coordinates
        - remove out-of-image coordinates
        - remove sources on NaN/masked pixels (if invalid_mask provided)
        - de-duplicate nearly identical points
        """
        if xy is None:
            return None
        arr = np.asarray(xy, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
            return None

        n_in = int(arr.shape[0])
        finite_mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
        arr = arr[finite_mask]

        if arr.shape[0] > 0:
            in_bounds = (
                (arr[:, 0] >= 0.0)
                & (arr[:, 0] < float(width))
                & (arr[:, 1] >= 0.0)
                & (arr[:, 1] < float(height))
            )
            arr = arr[in_bounds]

        if arr.shape[0] > 0 and invalid_mask is not None:
            ix = np.clip(arr[:, 0].astype(int), 0, width - 1)
            iy = np.clip(arr[:, 1].astype(int), 0, height - 1)
            on_valid = ~invalid_mask[iy, ix]
            n_before_nan = int(arr.shape[0])
            arr = arr[on_valid]
            n_nan_dropped = n_before_nan - int(arr.shape[0])
            if n_nan_dropped > 0:
                log_info(
                    f"{label}: dropped {n_nan_dropped} sources on NaN/masked pixels."
                )

        if arr.shape[0] > 0:
            rounded = np.round(arr, decimals=3)
            _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
            arr = arr[np.sort(uniq_idx)]

        n_out = int(arr.shape[0])
        n_drop = n_in - n_out
        if n_drop > 0:
            log_info(
                f"{label}: kept {n_out}/{n_in} sources after basic validity checks "
                f"(dropped {n_drop} unusable entries)."
            )
        else:
            log_info(f"{label}: kept all {n_out} sources.")
        return arr if n_out > 0 else None

    ny, nx = data_sci.shape
    matching_sources = _sanitize_xy_sources(
        matching_sources, "Matching sources", nx, ny, invalid_mask=output_invalid_mask
    )
    # masked_sources arrive as 1-based FITS coordinates (SExtractor convention
    # from main.py). Convert to 0-based for sanitization (bounds check uses
    # 0-based limits), then convert back to 1-based for SFFT's XY_PriorBan.
    # Banned positions are deliberately NOT dropped on invalid_mask: masking
    # is exactly why they are banned (e.g. a transient inside a masked
    # region), and a dropped ban position silently lets its flux feed the
    # solve - a no-op ban on fully-masked pixels is the harmless direction.
    if masked_sources is not None:
        masked_sources = masked_sources - 1.0
    masked_sources = _sanitize_xy_sources(
        masked_sources, "Masked sources", nx, ny, invalid_mask=None
    )
    if masked_sources is not None:
        masked_sources = masked_sources + 1.0

    # --- Banned-position disk exclusion (solve side only) ---
    # The list alone cannot guarantee exclusion: sparse mode bans the
    # SubSource *island* found at a single lookup pixel (a miss silently
    # keeps the transient's pixels in the solve), and crowded mode has no
    # XY_PriorBan channel at all.  Rasterising each banned position into
    # a small disk fixes both: sparse mode receives the disk as extra
    # ban points (any island overlapping the disk is inactivated), and
    # crowded mode gets the disk pixels OR'ed into PriorBanMask (ECP's
    # ProZone excludes them from the stamps).  The disks are deliberately
    # NOT part of output_invalid_mask - the target must keep its flux in
    # the difference image while being invisible to the solve.
    _ban_disk_r = float(getattr(args, "masked_source_disk_px", 0.0) or 0.0)
    ban_disk_mask = None
    if masked_sources is not None and len(masked_sources) > 0 and _ban_disk_r > 0.0:
        ban_disk_mask = _ban_disk_mask(masked_sources, (ny, nx), _ban_disk_r)
        log_info(
            f"Banned-position disks: {len(masked_sources)} position(s), "
            f"r={_ban_disk_r:.1f}px -> {int(np.count_nonzero(ban_disk_mask))} px "
            "excluded from the kernel solve only (diff output unaffected)."
        )
    # For sparse mode XY_PriorBan: the listed positions plus every pixel
    # inside their disks.  For crowded mode: the disk mask OR'ed into
    # PriorBanMask below.
    _prior_ban_xy = _prior_ban_solve_xy(masked_sources, ban_disk_mask)
    if (
        _prior_ban_xy is not None
        and masked_sources is not None
        and len(_prior_ban_xy) != len(masked_sources)
    ):
        log_info(
            f"Prior-ban list expanded {len(masked_sources)} -> "
            f"{len(_prior_ban_xy)} positions (disk spray for island ban)."
        )
    _ecp_ban_mask = prior_ban_mask
    if ban_disk_mask is not None:
        _ecp_ban_mask = (
            ban_disk_mask
            if prior_ban_mask is None
            else (prior_ban_mask | ban_disk_mask)
        )
    if args.crowded and masked_sources is not None:
        if ban_disk_mask is not None:
            log_info(
                f"Crowded mode: {len(masked_sources)} banned position(s) "
                "enforced as pixel disks via PriorBanMask (ECP has no "
                "XY_PriorBan channel)."
            )
        else:
            log_warning(
                f"Crowded mode: {len(masked_sources)} banned position(s) "
                "CANNOT be enforced - XY_PriorBan is sparse-mode only and "
                "-masked_source_disk_px is disabled; transient pixels may "
                "feed the kernel solve."
            )
        log_info(
            "Crowded mode: SFFT PostAnomalyCheck is sparse-mode only - "
            "post-anomaly feedback is unavailable for this run."
        )

    # Optional target position (1-based): used for the post-run
    # Active-Mask verification report only.
    _target_xy = parse_xy_list(getattr(args, "target_xy", "[]"))
    if _target_xy is not None:
        _target_xy = _target_xy.reshape(-1, 2)[:1]
        _tgt_fin = np.isfinite(_target_xy).all(axis=1)
        if not _tgt_fin.all():
            log_warning(
                "-target_xy contained non-finite coordinate(s); dropped - "
                "target-exclusion verification is unavailable for this run."
            )
            _target_xy = _target_xy[_tgt_fin]
        if _target_xy.size == 0:
            _target_xy = None

    # SFFT's XY_PriorSelect and XY_PriorBan expect 1-based FITS pixel coordinates
    # (SExtractor convention).  masked_sources are already converted to 1-based in
    # main.py, but matching_sources arrive as 0-based numpy pixel coordinates.
    # Convert matching_sources to 1-based after sanitization so the bounds check
    # (which uses 0-based limits) remains correct.
    if matching_sources is not None:
        matching_sources = matching_sources + 1.0
        log_info(
            f"Converted {len(matching_sources)} matching sources from 0-based to 1-based FITS coordinates."
        )

    # Prior source validation: if fewer than MIN_PRIOR_SOURCES are available,
    # we still keep the priors (SFFT's XY_PriorSelect prefers these sources
    # over its own detections).  Our pipeline-vetted sources have been filtered
    # for point-like morphology, isolation, and absence of defects -- they are
    # higher quality than SFFT's own SExtractor matching, which allows blended
    # sources (ONLY_FLAGS includes 16,17) and uses a looser ellipticity cut.
    #
    # Previously, sparse prior lists were discarded entirely, causing SFFT to
    # do its own matching with looser quality cuts.  This led to elongated and
    # blended sources being used for kernel fitting, producing poor kernels
    # with dipole residuals and flux scaling discrepancies.
    MIN_PRIOR_SOURCES = int(getattr(args, "min_prior_sources", 3) or 3)
    ALLOW_UNVETTED_SOURCE_RETRY = str(
        getattr(args, "allow_unvetted_source_retry", "true")
    ).strip().lower() in {"1", "true", "yes", "y", "on"}
    if matching_sources is not None and len(matching_sources) < MIN_PRIOR_SOURCES:
        n_priors = len(matching_sources)
        log_warning(
            f"Only {n_priors} vetted prior sources (minimum {MIN_PRIOR_SOURCES}); "
            "keeping them anyway -- pipeline-vetted priors are higher quality "
            "than SFFT's loose SExtractor matching, and SFFT will supplement "
            "with its own detections if needed."
        )
    elif matching_sources is not None and len(matching_sources) < 10:
        log_info(
            f"Using {len(matching_sources)} vetted prior sources (< 10; sparse field). "
            "SFFT will use these as preferred sources; it may supplement with its own detections."
        )
    elif matching_sources is None:
        log_info(
            "No prior matching sources provided; SFFT will perform its own "
            "source matching (SExtractor + cross-correlation)."
        )

    # --- Ensure GAIN and SATURATE in FITS (pass values, not keywords) ---
    # Write values into headers so SFFT/MeLOn find the keywords (avoids KeyError when SATURATE missing).
    # Use consistent fallback values with main.py
    try:
        from ..pipeline.main import SATURATE_INTERNAL_FALLBACK, SATURATE_FITS_FALLBACK
        from ..core.functions import SATURATE_SENTINEL_MIN
    except ImportError:
        # Fallback if main module not available
        SATURATE_INTERNAL_FALLBACK = np.inf
        SATURATE_FITS_FALLBACK = 1e30
        SATURATE_SENTINEL_MIN = 1e8

    def _ensure_gain_saturate(
        fits_path: str, gain: Optional[float], saturate: Optional[float], label: str
    ) -> None:
        """Write GAIN and SATURATE keywords into the FITS header if provided."""
        if gain is None and saturate is None:
            return
        try:
            with fits.open(fits_path, mode="update") as hdul:
                h = hdul[0].header
                if gain is not None:
                    gval = float(gain)
                    h["GAIN"] = gval
                    h.comments["GAIN"] = "Gain (e/ADU) provided by autophot for SFFT"
                    log_info(f"{label}: set GAIN = {gval}")
                if saturate is not None:
                    # Use FITS-compatible fallback for infinite values
                    sval = (
                        float(saturate)
                        if np.isfinite(saturate)
                        else SATURATE_FITS_FALLBACK
                    )
                    h["SATURATE"] = sval
                    h.comments["SATURATE"] = (
                        "Effective saturation (ADU) after autophot background handling for SFFT"
                    )
                    log_info(f"{label}: set SATURATE = {sval}")
        except Exception as e:
            log_warning(
                f"Could not write GAIN/SATURATE to {label} FITS header: {e}. "
                "SFFT will rely on header values already present."
            )

    def _float_or_default(input_value, default: float) -> float:
        """Convert *input_value* to float, returning *default* on failure."""
        if input_value is None:
            return default
        try:
            v = float(input_value)
            return v if np.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    gain_sci = (
        args.gain_sci
        if args.gain_sci is not None
        else _float_or_default(hdr_sci.get("GAIN", hdr_sci.get("gain")), 1.0)
    )
    gain_ref = (
        args.gain_ref
        if args.gain_ref is not None
        else _float_or_default(hdr_ref.get("GAIN", hdr_ref.get("gain")), 1.0)
    )
    sat_sci_raw = (
        args.saturate_sci
        if args.saturate_sci is not None
        else hdr_sci.get("SATURATE", hdr_sci.get("saturate"))
    )
    sat_ref_raw = (
        args.saturate_ref
        if args.saturate_ref is not None
        else hdr_ref.get("SATURATE", hdr_ref.get("saturate"))
    )
    # Sentinel-scale values (>= SATURATE_SENTINEL_MIN) are stored "no limit"
    # markers, not detector levels; pass the sentinel convention through so
    # SFFT does not treat them as a physical ceiling.
    sat_sci = _float_or_default(sat_sci_raw, SATURATE_FITS_FALLBACK)
    if np.isfinite(sat_sci) and sat_sci >= SATURATE_SENTINEL_MIN:
        sat_sci = SATURATE_FITS_FALLBACK
    sat_ref = _float_or_default(sat_ref_raw, SATURATE_FITS_FALLBACK)
    if np.isfinite(sat_ref) and sat_ref >= SATURATE_SENTINEL_MIN:
        sat_ref = SATURATE_FITS_FALLBACK

    _ensure_gain_saturate(FITS_SCI, gain_sci, sat_sci, "Science")
    _ensure_gain_saturate(FITS_REF, gain_ref, sat_ref, "Reference")

    # --- FWHM (per-image, validated) ---
    # FWHM is read from headers.  Guard against missing/zero/NaN/negative
    # values which would break kernel sizing and detect_minarea.
    _FWHM_FALLBACK = 3.0
    _fwhm_missing = []
    for _label, _hdr in (("science", hdr_sci), ("template", hdr_ref)):
        if _hdr.get("FWHM") is None:
            _fwhm_missing.append(_label)
    if _fwhm_missing:
        log_warning(
            "Missing FWHM header keyword for "
            + ", ".join(_fwhm_missing)
            + f"; using fallback {_FWHM_FALLBACK:.1f} px.  Kernel sizing and "
            "detection area may be wrong."
        )
    template_fwhm = float(hdr_ref.get("FWHM", _FWHM_FALLBACK))
    science_fwhm = float(hdr_sci.get("FWHM", _FWHM_FALLBACK))
    _fwhm_corrected = False
    for _fwhm_label, _fwhm_val in [
        ("science", science_fwhm),
        ("template", template_fwhm),
    ]:
        if not np.isfinite(_fwhm_val) or _fwhm_val <= 0:
            log_warning(
                f"{_fwhm_label} FWHM from header is invalid ({_fwhm_val}); "
                f"using fallback {_FWHM_FALLBACK:.1f} px."
            )
            _fwhm_corrected = True
    if not np.isfinite(science_fwhm) or science_fwhm <= 0:
        science_fwhm = _FWHM_FALLBACK
    if not np.isfinite(template_fwhm) or template_fwhm <= 0:
        template_fwhm = _FWHM_FALLBACK
    # Sanity: FWHM should be in a reasonable range (0.5-50 px)
    if science_fwhm > 50.0:
        log_warning(
            f"Science FWHM={science_fwhm:.1f} px is unusually large; "
            f"clamping to 50.0 px for kernel/detection sizing."
        )
        science_fwhm = 50.0
    if template_fwhm > 50.0:
        log_warning(
            f"Template FWHM={template_fwhm:.1f} px is unusually large; "
            f"clamping to 50.0 px for kernel/detection sizing."
        )
        template_fwhm = 50.0
    log_info(
        f"Science FWHM: {science_fwhm:.1f} pixels | Template FWHM: {template_fwhm:.1f} pixels"
        + (" (corrected from invalid header values)" if _fwhm_corrected else "")
    )

    # --- Kernel and Detection Parameters ---
    fwhm_min = min(template_fwhm, science_fwhm)
    fwhm_max = max(template_fwhm, science_fwhm)
    FWHM = max(np.ceil(template_fwhm), np.ceil(science_fwhm))

    psf_area_min = np.pi * (fwhm_min) ** 2
    # DETECT_MINAREA ~ the area inside the half-max isophote of the
    # narrower PSF (pi * (FWHM/2)^2 = 0.25 * pi * FWHM^2) keeps real
    # point sources while rejecting single-pixel noise; the SFFT default
    # (5) is kept as the floor.  Larger coefficients (the former 0.5)
    # demand a >~4-sigma peak above the 2-sigma threshold and starve the
    # matched-source pool the kernel budget depends on.
    detect_minarea = max(5, int(np.ceil(psf_area_min * 0.25)))
    detect_minarea = min(detect_minarea, 200)  # cap for very large FWHM
    detect_maxarea = 0

    # ---------------------------------------------------------------------------
    # Kernel half-width sizing (shared with templates.py via _kernel_size.py)
    # ---------------------------------------------------------------------------
    # The matching kernel maps the narrower PSF onto the broader one, so its
    # support is the PSF-difference width fwhm_conv =
    # sqrt(fwhm_broad^2 - fwhm_narrow^2) (Miller et al. 2008; Israel et al.
    # 2007: >= 3 sigma_conv to enclose 99.7% of a Gaussian transform), plus
    # margin for non-Gaussian PSF wings and residual misregistration lobes.
    # The unified rule shared with the pipeline is:
    #   hw = max(ceil(mult * fwhm_conv), ceil(1.5 * fwhm_broad))
    # The second term is an empirical wing/shape floor, NOT a claim that the
    # kernel must contain the whole broad PSF (the transform is only that
    # wide in the fwhm_narrow -> 0 limit).  SFFT's own default (KerHWRatio
    # 2.0 on max FWHM, KerHWLimit 2-20) is broader still; the delta-basis is
    # prone to overfitting (Hu et al. 2022), so the constraint-budget cap
    # applied in the pipeline matters more than extra wing margin.
    # ---------------------------------------------------------------------------
    KER_HW_LIMIT_MIN = int(getattr(args, "kernel_hw_min", 3) or 3)
    KER_HW_LIMIT_MAX = int(getattr(args, "kernel_hw_max", 50) or 50)
    KerHWLimit = (KER_HW_LIMIT_MIN, KER_HW_LIMIT_MAX)

    if float(args.kernel_half_width) == 0:
        fwhm_broad = max(template_fwhm, science_fwhm)
        fwhm_narrow = min(template_fwhm, science_fwhm)
        fwhm_conv = np.sqrt(max(fwhm_broad**2 - fwhm_narrow**2, 0.0))

        _mult = float(getattr(args, "kernel_hw_fwhm_multiplier", 2.5) or 2.5)
        _us_thr = float(getattr(args, "undersampled_fwhm_threshold", 2.5) or 2.5)
        kernel_half_width, _khw_info = auto_kernel_half_width(
            science_fwhm,
            template_fwhm,
            multiplier=_mult,
            undersampled_fwhm_threshold=_us_thr,
            n_constraints=None,
            align_rms=float(hdr_ref.get("ALIGRMS", 0.0) or 0.0),
            align_rms_qmax=float(hdr_ref.get("ALIGQMAX", 0.0) or 0.0),
            hw_min=KER_HW_LIMIT_MIN,
            hw_max=KER_HW_LIMIT_MAX,
        )
        if _khw_info.get("undersampled_boost"):
            log_info(
                f"Undersampled PSF (FWHM_broad={fwhm_broad:.2f}px): "
                f"boosting multiplier {_mult:.2f} -> "
                f"{_khw_info['multiplier_eff']:.2f}"
            )
        if fwhm_conv > 10.0:
            log_info(
                f"WARNING: large PSF mismatch (FWHM_conv={fwhm_conv:.1f}px). "
                "Subtraction quality may be degraded; consider reselecting the template."
            )
        elif fwhm_conv > 5.0:
            log_info(
                f"INFO: moderate PSF mismatch (FWHM_conv={fwhm_conv:.1f}px). "
                "Kernel sizing will be adjusted accordingly."
            )
        log_info(
            f"Auto kernel half-width: mult={_khw_info['multiplier']:.2f} "
            f"(eff={_khw_info['multiplier_eff']:.2f}) "
            f"FWHM_broad={fwhm_broad:.2f}px FWHM_conv={fwhm_conv:.2f}px "
            f"hw_primary={_khw_info['hw_primary']} "
            f"hw_floor={_khw_info['hw_floor']} "
            f"align_boost={_khw_info['align_boost']} -> {kernel_half_width} px "
            f"(limits: {KER_HW_LIMIT_MIN}-{KER_HW_LIMIT_MAX})"
        )
    else:
        kernel_half_width = float(args.kernel_half_width)

    # Clamp auto/manual width to SFFT limits before any downstream use.
    k_lo, k_hi = KerHWLimit
    if kernel_half_width < k_lo:
        log_info(
            f"Kernel half width {kernel_half_width:.1f} px below minimum {k_lo}; clamping."
        )
        kernel_half_width = k_lo
    if kernel_half_width > k_hi:
        log_info(
            f"Kernel half width {kernel_half_width:.1f} px above maximum {k_hi}; clamping to prevent excessive computation."
        )
        kernel_half_width = k_hi

    # Ensure integer type throughout (SFFT expects int for GKerHW);
    # round up - a truncated width discards kernel support.
    kernel_half_width = int(np.ceil(kernel_half_width))
    log_info(f"Using kernel half width: {kernel_half_width} px")
    # BoundarySIZE drops catalog sources within this many pixels of the edge
    # (kernel stamps need full support).  Cap it so a large kernel on a small
    # image cannot exclude every source.
    boundary = kernel_half_width
    _ny_img, _nx_img = data_sci.shape
    _boundary_cap = max(10, int(0.2 * min(_ny_img, _nx_img)))
    if boundary > _boundary_cap:
        log_info(
            f"BoundarySIZE {boundary} px exceeds 20% of the smaller image axis "
            f"({_boundary_cap} px); capping to avoid excluding all sources."
        )
        log_warning(
            f"Kernel half-width {kernel_half_width} px exceeds BoundarySIZE "
            f"{_boundary_cap} px; some source stamps will be truncated at the "
            "edge.  Consider reducing kernel_hw_fwhm_multiplier."
        )
        boundary = _boundary_cap

    # --- SFFT Parameters ---
    # (From SFFT source: thomasvrussell/sfft, EasySparsePacket.ESP / EasyCrowdedPacket.ECP)
    # - GKerHW: given kernel half-width (px). If None, SFFT uses KerHWRatio * Max(FWHM_REF,FWHM_SCI) then clip to KerHWLimit.
    # - KerHWRatio: default 2.0 in SFFT; KerHW = int(clip(KerHWRatio * FWHM_La, KerHWLimit[0], KerHWLimit[1])).
    # - KerHWLimit: (min, max) kernel half-width; SFFT default (2, 20). We use (3, 50) for large FWHM differences.
    # - ForceConv: 'REF'|'SCI'|'AUTO'. REF => DIFF=SCI-conv(REF) (transient keeps science PSF). AUTO picks by seeing.
    # ECP (crowded) expects 'Cupy' (capital C, lowercase py); ESP accepts same.
    _backend_arg = str(getattr(args, "backend", "numpy")).strip().lower()
    BACKEND_4SUBTRACT = "Numpy"
    if _backend_arg in ("cupy", "gpu", "cuda"):
        _cupy_ok = importlib.util.find_spec("cupy") is not None
        if _cupy_ok:
            # find_spec only proves the package exists - probe the runtime
            # so a GPU-less host (driver missing, ROCM_HOME unset, no device
            # allocated) still falls back to Numpy instead of crashing SFFT.
            try:
                import cupy as _cp

                _cupy_ok = _cp.cuda.runtime.getDeviceCount() > 0
            except Exception as _e:
                _cupy_ok = False
                log_info(
                    "WARNING: -backend cupy requested but cupy found no "
                    f"usable GPU ({_e}); using the Numpy backend."
                )
        if _cupy_ok:
            BACKEND_4SUBTRACT = "Cupy"
        else:
            log_info(
                "WARNING: -backend cupy requested but cupy is not installed "
                "or has no usable device; using the Numpy backend."
            )
    elif _backend_arg != "numpy":
        log_info(
            f"WARNING: unrecognised -backend {_backend_arg!r}; using the Numpy backend."
        )

    CUDA_DEVICE_4SUBTRACT = str(getattr(args, "cuda_device", "0") or "0")
    _dev_note = (
        f" (CUDA device {CUDA_DEVICE_4SUBTRACT})" if BACKEND_4SUBTRACT == "Cupy" else ""
    )
    log_info(f"SFFT compute backend: {BACKEND_4SUBTRACT}{_dev_note}")
    # The memory preflight model mirrors SFFT internals (ESS allocation
    # layout) calibrated against sfft 1.7.x; flag drift so an estimate
    # from a different upstream version is not silently trusted.
    if not _SFFT_VERSION.startswith("1.7"):
        log_warning(
            f"sfft version {_SFFT_VERSION} detected; the memory-budget "
            "estimate and source-selection defaults were calibrated for "
            "sfft 1.7.x - verify before trusting them."
        )
    else:
        log_info(f"sfft version: {_SFFT_VERSION}")

    # Threads for SFFT internals (pyFFTW plans + numba kernels in the Numpy
    # backend).  0/auto -> min(4, cpus); the caller passes the pipeline's
    # resolved value via -num_threads.  BLAS threads are set through the
    # process environment by the caller (sfft_env) because they must be in
    # place before numpy loads its backend libraries.
    NUM_CPU_THREADS_4SUBTRACT = _sfft_n_threads(getattr(args, "num_threads", 0))

    # ForceConv: which image to convolve.
    # REF  => DIFF = SCI - conv(REF): transients keep the science PSF.
    # SCI  => DIFF = conv(SCI) - REF: difference has reference PSF.
    # AUTO => resolved from measured FWHMs here; the pipeline resolves it
    #         upstream (BUG 122: SWarp resampling can flip header ordering).
    # Default is REF (standard convention, Bramich 2008, Hu et al. 2022).
    # The convolved side must be the narrower PSF - convolving the broader
    # one is a deconvolution kernel with negative sidelobes.
    ForceConv, _fc_note = resolve_forceconv(
        getattr(args, "forceconv", "REF"), science_fwhm, template_fwhm
    )
    if _fc_note:
        if "would sharpen" in _fc_note:
            log_warning(_fc_note)
        else:
            log_info(_fc_note)
    log_info(f"ForceConv={ForceConv}.")
    GAIN_KEY = "GAIN"
    SATUR_KEY = "SATURATE"

    def _parse_bool_str(name: str, value: str) -> bool:
        """Parse a true/false string, raising ValueError on invalid input."""
        text = str(value).strip().lower()
        if text in ("true", "1", "yes", "y", "on"):
            return True
        if text in ("false", "0", "no", "n", "off"):
            return False
        raise ValueError(f"Invalid -{name}='{value}'; expected true/false.")

    try:
        kernel_poly_order = int(args.kernel_order)
    except (TypeError, ValueError) as _kpo_e:
        raise ValueError(
            f"Invalid kernel_order={args.kernel_order!r}; expected an integer."
        ) from _kpo_e
    if kernel_poly_order < 0:
        raise ValueError(
            f"kernel_order={kernel_poly_order} is negative; use 0 for a "
            "constant kernel."
        )
    if kernel_poly_order > 3:
        log_warning(
            f"kernel_order={kernel_poly_order} is unusually high; clamping to 3 "
            "to avoid an under-constrained kernel fit (templates.py uses the "
            "same cap; SFFT's own default is 2)."
        )
        kernel_poly_order = 3
    bg_poly_order = max(0, int(args.bg_order))
    allow_crowded_bg_order_override = _parse_bool_str(
        "allow_crowded_bg_order_override",
        getattr(args, "allow_crowded_bg_order_override", "false"),
    )
    if args.crowded and bg_poly_order == 0 and allow_crowded_bg_order_override:
        # MultiEasyCrowdedPacket default favours a non-trivial BGPolyOrder.
        # However, the pipeline always subtracts a constant median from both
        # images before SFFT (templates.py sfft_sky_subtract=True), so the
        # background is already ~0.  BGPolyOrder=0 (constant offset) is
        # sufficient to absorb any residual constant difference.  Higher
        # orders can overfit and introduce spatial structure in crowded
        # fields.  Only override if the user explicitly requests it.
        log_info("Crowded SFFT: bg_order=0 kept (images are background-subtracted).")
    elif bg_poly_order == 0 and not args.crowded:
        # Sparse field: the pipeline always subtracts a constant median from
        # both images before SFFT (templates.py sfft_sky_subtract=True), so
        # the background is already ~0.  BGPolyOrder=0 (constant offset) is
        # sufficient to absorb any residual constant difference between the
        # two images.  Higher orders can overfit sparse fields and introduce
        # spatial structure that mimics point-source residuals.
        log_info("Sparse SFFT: bg_order=0 kept (images are background-subtracted).")
    log_info(f"Background polynomial order: {bg_poly_order}")

    # --- SExtractor parameters (both sparse and crowded) ---
    # BACKPHOTO_TYPE controls the background model used for source-level photometry.
    # LOCAL uses a background evaluated around each source; GLOBAL uses the global background.
    is_crowded = args.crowded

    # SExtractor detection threshold for SFFT source selection.
    # 2.0 sigma for sparse fields: images are background-subtracted (constant
    # median removed), so the noise floor is well-defined.  2.0 provides a
    # safer margin while still detecting faint sources.  3.0 sigma for crowded
    # fields (avoids noise peaks in dense regions).
    # User can override via -detect_thresh argument.
    if args.detect_thresh is not None and args.detect_thresh > 0:
        DETECT_THRESH = float(args.detect_thresh)
        log_info(f"Using user-specified DETECT_THRESH: {DETECT_THRESH:.1f}")
    else:
        DETECT_THRESH = 2.0 if not is_crowded else 3.0
    DEBLEND_MINCON = 0.005

    constant_phot_ratio = _parse_bool_str(
        "constphotratio", getattr(args, "constphotratio", "false")
    )

    # sfft defaults: StarExt_iter=2 for crowded; 4 for sparse.
    # Override with user-provided value if given (0 is sentinel for "use defaults").
    if args.star_ext_iter is not None and args.star_ext_iter > 0:
        StarExt_iter = int(args.star_ext_iter)
        log_info(f"Using user-specified StarExt_iter: {StarExt_iter}")
    else:
        StarExt_iter = 2 if is_crowded else 4

    BACKPHOTO_TYPE = str(getattr(args, "backphototype", "LOCAL")).upper().strip()
    if BACKPHOTO_TYPE not in ("LOCAL", "GLOBAL"):
        raise ValueError(
            f"Invalid -backphototype='{BACKPHOTO_TYPE}'; expected 'LOCAL' or 'GLOBAL'."
        )
    mode_label = "Crowded-field" if is_crowded else "Sparse-field"
    log_info(
        f"{mode_label} SFFT: BACKPHOTO_TYPE={BACKPHOTO_TYPE}, ConstPhotRatio={constant_phot_ratio}, "
        f"StarExt_iter={StarExt_iter}, DETECT_THRESH={DETECT_THRESH:.1f}, DEBLEND_MINCONT={DEBLEND_MINCON:.4f}"
    )

    _bs = args.back_size if args.back_size is not None else 128
    _bf = args.back_filtersize if args.back_filtersize is not None else 6
    BACK_SIZE = int(max(16, _bs))
    BACK_FILTERSIZE = int(max(1, _bf))
    log_info(
        f"SExtractor background mesh:\n"
        f"  BACK_SIZE: {BACK_SIZE} px\n"
        f"  BACK_FILTERSIZE: {BACK_FILTERSIZE}"
    )

    def parse_only_flags(s: str):
        """Parse a comma-separated list of flag integers, or None for empty."""
        text = str(s or "").strip().lower()
        if text in ("", "none", "null", "false"):
            return None
        vals = []
        for tok in text.split(","):
            tok = tok.strip()
            if not tok:
                continue
            vals.append(int(tok))
        return vals if len(vals) > 0 else None

    ONLY_FLAGS = parse_only_flags(args.only_flags)

    COARSE_VAR_REJECTION = _parse_bool_str(
        "coarse_var_rejection",
        getattr(args, "coarse_var_rejection", "false"),
    )
    CVREJ_MAGD_THRESH = float(args.cvrej_magd_thresh)
    ELABO_VAR_REJECTION = _parse_bool_str(
        "elabo_var_rejection",
        getattr(args, "elabo_var_rejection", "false"),
    )
    EVREJ_RATIO_THREH = float(args.evrej_ratio_thresh)
    EVREJ_SAFE_MAGDEV = float(args.evrej_safe_magdev)
    PAC_RATIO_THRESH = float(args.pac_ratio_thresh)
    log_info(
        "SFFT rejection params: "
        f"ONLY_FLAGS={ONLY_FLAGS} "
        f"CVREJ_MAGD_THRESH={CVREJ_MAGD_THRESH:.3f} "
        f"EVREJ_RATIO_THRESH={EVREJ_RATIO_THREH:.3f} "
        f"EVREJ_SAFE_MAGDEV={EVREJ_SAFE_MAGDEV:.3f} "
        f"PAC_RATIO_THRESH={PAC_RATIO_THRESH:.3f}"
    )

    # --- Memory preflight ---
    # SFFT allocates an NEQ x NEQ float64 least-squares matrix (twice under
    # ConstPhotRatio) and (2*hw+1) complex128 image planes when applying the
    # solved kernel.  Both grow fast with kernel half-width and can push the
    # host into swap/OOM well before any timeout fires.  Shrink the spatial
    # kernel order, then the half-width down to its PSF-difference floor;
    # abort so the caller can fall back when even the floor cannot fit.
    _npix = float(ny) * float(nx)
    _max_mem_gb = _resolve_max_mem_gb(getattr(args, "max_memory_gb", 0.0))
    _fwhm_broad_g = max(float(template_fwhm), float(science_fwhm))
    _fwhm_narrow_g = min(float(template_fwhm), float(science_fwhm))
    _fwhm_conv_g = float(np.sqrt(max(_fwhm_broad_g**2 - _fwhm_narrow_g**2, 0.0)))
    _hw_floor = max(
        int(KER_HW_LIMIT_MIN),
        int(np.ceil(3.0 * _fwhm_conv_g / 2.3548200450309493)),
    )
    _est_gb, _neq = _sfft_peak_mem_gb(
        _npix,
        kernel_half_width,
        kernel_poly_order,
        bg_poly_order,
        bool(constant_phot_ratio),
    )
    if BACKEND_4SUBTRACT != "Numpy":
        # The allocations live on the GPU under Cupy; a CUDA OOM fails fast
        # rather than swapping the host, so the estimate is informational.
        log_info(
            f"SFFT memory preflight: ~{_est_gb:.2f} GB estimated device "
            f"footprint (NEQ={_neq}, hw={kernel_half_width}, "
            f"order={kernel_poly_order})."
        )
    elif _est_gb > _max_mem_gb:
        _mem_policy = (
            str(getattr(args, "memory_policy", "shrink") or "shrink").strip().lower()
        )
        if _mem_policy == "ignore":
            # User accepted the memory risk: the estimate is a
            # conservative upper bound, and the full kernel is what the
            # science needs.
            log_warning(
                f"SFFT memory preflight: ~{_est_gb:.2f} GB estimated "
                f"peak exceeds the {_max_mem_gb:.2f} GB budget - running "
                f"the full kernel anyway (memory_policy='ignore', "
                f"hw={kernel_half_width}, order={kernel_poly_order}, "
                f"NEQ={_neq})."
            )
        elif _mem_policy == "fallback":
            raise RuntimeError(
                f"SFFT estimated peak {_est_gb:.2f} GB exceeds the memory "
                f"budget {_max_mem_gb:.2f} GB at the requested kernel "
                f"(hw={kernel_half_width}, order={kernel_poly_order}, "
                f"image={int(_npix)} px, NEQ={_neq}).  Refusing to run "
                "rather than degrading the kernel "
                "(memory_policy='fallback'): use a better-matched "
                "template or the HOTPANTS/ZOGY fallback."
            )
        else:
            _hw0, _ko0 = int(kernel_half_width), int(kernel_poly_order)
            (
                kernel_half_width,
                kernel_poly_order,
                _est_gb,
                _neq,
            ) = _sfft_fit_memory(
                _npix,
                kernel_half_width,
                kernel_poly_order,
                bg_poly_order,
                bool(constant_phot_ratio),
                _max_mem_gb,
                _hw_floor,
            )
            if _est_gb > _max_mem_gb:
                raise RuntimeError(
                    f"SFFT estimated peak {_est_gb:.2f} GB exceeds the "
                    f"memory budget {_max_mem_gb:.2f} GB even at the "
                    f"minimum kernel (hw={_hw_floor}, order=0, "
                    f"image={int(_npix)} px, NEQ={_neq}).  Refusing to "
                    "run: use a better-matched template or the "
                    "HOTPANTS/ZOGY fallback."
                )
            log_warning(
                f"SFFT memory preflight: estimate {_est_gb:.2f} GB of a "
                f"{_max_mem_gb:.2f} GB budget forced kernel hw {_hw0} -> "
                f"{kernel_half_width}, kernel_poly_order {_ko0} -> "
                f"{kernel_poly_order} (NEQ={_neq})."
            )
            boundary = min(boundary, kernel_half_width)
    else:
        log_info(
            f"SFFT memory preflight: ~{_est_gb:.2f} GB estimated peak "
            f"(budget {_max_mem_gb:.2f} GB, NEQ={_neq}, "
            f"hw={kernel_half_width}, order={kernel_poly_order})."
        )

    # KerHWRatio: ratio between FWHM and kernel half-width when GKerHW is None.
    # SFFT source (EasySparsePacket.ESP): KerHW = int(clip(KerHWRatio * Max(FWHM_REF, FWHM_SCI), limit[0], limit[1])).
    # We pass GKerHW explicitly so this is only used as fallback; keep SFFT default 2.0.
    KerHWRatio = 2.0

    # --- New SFFT Features (v1.5.0+) ---
    use_bspline_kernel = _parse_bool_str("use_bspline_kernel", args.use_bspline_kernel)
    decorrelate_noise = _parse_bool_str("decorrelate_noise", args.decorrelate_noise)
    save_decorrelated = _parse_bool_str("save_decorrelated", args.save_decorrelated)

    # Tri-state: "auto" resolves to True/False at the BSP call once the matched
    # source count is known; explicit true/false force it.
    regularize_kernel_mode = str(args.regularize_kernel).strip().lower()
    if regularize_kernel_mode not in ("auto", "true", "false"):
        log_warning(
            f"Unrecognized -regularize_kernel '{args.regularize_kernel}'; using 'auto'."
        )
        regularize_kernel_mode = "auto"
    regularize_lambda = float(args.regularize_lambda)
    regularize_sparse_threshold = int(args.regularize_sparse_threshold)

    if use_bspline_kernel and not _HAS_BSPLINE:
        log_warning(
            "B-Spline kernel requested but not available (SFFT v1.5.0+ required). Using standard kernel."
        )
        use_bspline_kernel = False

    if decorrelate_noise and not _HAS_DECORRELATION:
        log_warning(
            "Noise decorrelation requested but not available (SFFT v1.5.0+ required). Skipping decorrelation."
        )
        decorrelate_noise = False

    if use_bspline_kernel:
        log_info("Using B-Spline kernel matching for complex PSF variations")
    if decorrelate_noise:
        log_info("Noise decorrelation enabled for difference image")

    # Release the full-frame working buffers before the SFFT call: SFFT's own
    # FFT/convolution phase is the memory peak of this script, and these arrays
    # are needed again only for the post-run variance estimate, which reloads
    # the files actually fed to SFFT from disk.
    del data_sci, data_ref, invalid_sci, invalid_ref, combined_invalid_mask

    # Images ARE background-subtracted before reaching SFFT: the pipeline
    # subtracts a sigma-clipped median from both science and template
    # (templates.py sfft_sky_subtract=True, default).  BACK_TYPE=MANUAL with
    # BACK_VALUE=0.0 tells SFFT's internal SExtractor not to subtract any
    # additional background.  SFFT's BGPolyOrder=0 models any residual constant
    # offset between the two background-subtracted images.  Higher orders are
    # unnecessary and can overfit, introducing spatial structure that mimics
    # point-source subtraction residuals.
    BACK_TYPE = "MANUAL"
    BACK_VALUE = 0.0
    log_info(f"SFFT BACK_TYPE={BACK_TYPE}, BACK_VALUE={BACK_VALUE}.")

    # --- Run SFFT ---
    t0_sfft = time.time()
    try:
        matched_sources = pd.DataFrame()
        # Anomaly positions are collected from EVERY ESP attempt (including
        # a rejected prior-free exploratory pass whose prep_data is later
        # discarded) so the feedback CSV records every position that
        # subtracted anomalously under any tried kernel.
        _anom_union = []
        fits_solution = (
            os.path.join(out_dir, "SFFT_Solution.fits") if FITS_DIFF else None
        )
        _used_unvetted = None
        if args.crowded:
            # Crowded-field subtraction (ECP): no prior source list; uses SExtractor + masking.
            log_info("Running crowded-field subtraction (ECP).")
            # GAIN and SATURATE have been written to both FITS headers above.
            result = Easy_CrowdedPacket.ECP(
                FITS_REF=FITS_REF,
                FITS_SCI=FITS_SCI,
                FITS_DIFF=FITS_DIFF,
                FITS_Solution=fits_solution,
                ForceConv=ForceConv,
                GKerHW=int(kernel_half_width),
                KerHWRatio=KerHWRatio,
                KerHWLimit=KerHWLimit,
                KerPolyOrder=kernel_poly_order,
                BGPolyOrder=bg_poly_order,
                ConstPhotRatio=constant_phot_ratio,
                MaskSatContam=True,
                GAIN_KEY=GAIN_KEY,
                SATUR_KEY=SATUR_KEY,
                BACK_TYPE=BACK_TYPE,
                BACK_VALUE=BACK_VALUE,
                BACK_SIZE=BACK_SIZE,
                BACK_FILTERSIZE=BACK_FILTERSIZE,
                DETECT_THRESH=DETECT_THRESH,
                ANALYSIS_THRESH=DETECT_THRESH,
                DETECT_MINAREA=detect_minarea,
                DETECT_MAXAREA=detect_maxarea,
                DEBLEND_MINCONT=DEBLEND_MINCON,
                BACKPHOTO_TYPE=BACKPHOTO_TYPE,
                ONLY_FLAGS=ONLY_FLAGS,
                BoundarySIZE=boundary,
                BACK_SIZE_SUPER=128,
                StarExt_iter=StarExt_iter,
                # Banned positions are enforced here as pixel disks: ECP
                # has no XY_PriorBan channel, so the disks are OR'ed into
                # ProZone via PriorBanMask.  Unlike the output mask, this
                # only removes the pixels from the SOLVE - the transient
                # keeps its flux in the delivered diff.  SFFT works on
                # transposed arrays (PixA = fits.getdata(...).T), so the
                # FITS-convention ban mask must be transposed first.
                PriorBanMask=(
                    _ecp_ban_mask.T if _ecp_ban_mask is not None else None
                ),
                BACKEND_4SUBTRACT=BACKEND_4SUBTRACT,
                CUDA_DEVICE_4SUBTRACT=CUDA_DEVICE_4SUBTRACT,
                NUM_CPU_THREADS_4SUBTRACT=NUM_CPU_THREADS_4SUBTRACT,
                VERBOSE_LEVEL=2,
            )
            # ECP returns (PixA_DIFF, SFFTPrepDict, Solution, SFFT_FSCAL_MEAN, SFFT_FSCAL_SIG)
            if not result:
                raise RuntimeError(
                    "Easy_CrowdedPacket.ECP returned None or empty result."
                )
            diff_image = result[0]
            prep_data = result[1] if len(result) > 1 else {}
            # ECP may write FITS_DIFF itself; if we have diff_image and file missing, write it
            if diff_image is not None and FITS_DIFF and not os.path.isfile(FITS_DIFF):
                try:
                    with fits.open(FITS_SCI, mode="readonly") as hdl:
                        hdu = hdl[0].copy()
                        # SFFT internally uses (ny, nx); FITS data is also (ny, nx) row-major.
                        # Only transpose if diff_image is in (nx, ny) order.
                        sci_ny, sci_nx = hdu.data.shape
                        if diff_image.shape == (sci_nx, sci_ny):
                            hdu.data = diff_image.T
                        elif diff_image.shape == (sci_ny, sci_nx):
                            hdu.data = diff_image
                        else:
                            log_warning(
                                f"diff_image shape {diff_image.shape} does not match "
                                f"science shape {(sci_ny, sci_nx)}; writing as-is."
                            )
                            hdu.data = diff_image
                        # Use safe_fits_write to preserve NaNs
                        safe_fits_write(FITS_DIFF, hdu.data, hdu.header)
                except Exception as e:
                    log_warning(f"Could not write ECP diff to {FITS_DIFF}: {e}")
            # A missing/constant/NaN diff must not be reported as success.
            _validate_diff_product(FITS_DIFF, (ny, nx), _frac_output_invalid)
            # ECP catalogs expose the matched list under "SExCatalog-SubSource".
            cat_key = "SExCatalog-SubSource"
            if isinstance(prep_data, dict) and cat_key in prep_data:
                catalog = prep_data[cat_key]
                matched_sources = _to_dataframe(catalog)
                log_info(
                    f"Number of sources used in crowded-field matching: {len(matched_sources)}"
                )
                # Same under-constrained-kernel gate as the sparse path: too
                # few matched sources cannot determine the kernel + scaling.
                _min_matched_ecp = 3
                if len(matched_sources) < _min_matched_ecp:
                    raise RuntimeError(
                        f"SFFT kernel fitting failed: only {len(matched_sources)} "
                        f"matched sources (minimum {_min_matched_ecp} required for a "
                        "constrained kernel solution). Field is too sparse for "
                        "reliable SFFT subtraction."
                    )
                xcol, ycol = _pick_xy_columns(matched_sources)
                out_csv = os.path.join(out_dir, f"SFFT_Matching_Sources_{out_base}.csv")
                if xcol and ycol:
                    if (
                        xcol == "X_IMAGE_REF"
                        and "X_IMAGE_SCI" in matched_sources.columns
                        and "Y_IMAGE_SCI" in matched_sources.columns
                    ):
                        _xr = pd.to_numeric(
                            matched_sources["X_IMAGE_REF"], errors="coerce"
                        )
                        _yr = pd.to_numeric(
                            matched_sources["Y_IMAGE_REF"], errors="coerce"
                        )
                        _xs = pd.to_numeric(
                            matched_sources["X_IMAGE_SCI"], errors="coerce"
                        )
                        _ys = pd.to_numeric(
                            matched_sources["Y_IMAGE_SCI"], errors="coerce"
                        )
                        df_out = pd.DataFrame(
                            {
                                "X_IMAGE_REF_SCI_MEAN": (_xr + _xs) / 2.0,
                                "Y_IMAGE_REF_SCI_MEAN": (_yr + _ys) / 2.0,
                            }
                        )
                    else:
                        df_out = matched_sources[[xcol, ycol]].rename(
                            columns={
                                xcol: "X_IMAGE_REF_SCI_MEAN",
                                ycol: "Y_IMAGE_REF_SCI_MEAN",
                            }
                        )
                    df_out["PRIOR_ORIGIN"] = "ecp_matched"
                    df_out.to_csv(out_csv, index=False, float_format="%.6f")
                else:
                    matched_sources.to_csv(out_csv, index=False, float_format="%.6f")
        else:
            log_info("Running sparse-field subtraction (ESP).")

            # Adaptive Hough matching parameters: with few prior sources,
            # strict Hough thresholds (MINFR=0.3, PeakClip=0.4) can reject
            # all matches because a single missed source drops the match
            # fraction below 30%.  Relax toward SFFT defaults (0.1, 0.7)
            # when the prior pool is small.
            _n_priors = len(matching_sources) if matching_sources is not None else 0
            if _n_priors >= 30:
                _hough_minfr = 0.3
                _hough_peakclip = 0.4
            elif _n_priors >= 15:
                _hough_minfr = 0.2
                _hough_peakclip = 0.5
            else:
                _hough_minfr = 0.1
                _hough_peakclip = 0.7
            if _n_priors > 0:
                log_info(
                    f"Hough matching: MINFR={_hough_minfr:.2f} PeakClip={_hough_peakclip:.2f} "
                    f"(adapted for {_n_priors} prior sources)"
                )

            # Shared ESP kwargs; prior/unvetted attempts differ only in the
            # source lists and Hough thresholds.
            _esp_common = dict(
                FITS_REF=FITS_REF,
                FITS_SCI=FITS_SCI,
                FITS_DIFF=FITS_DIFF,
                FITS_Solution=fits_solution,
                GKerHW=int(kernel_half_width),
                KerHWRatio=KerHWRatio,
                KerHWLimit=KerHWLimit,
                KerPolyOrder=kernel_poly_order,
                ForceConv=ForceConv,
                BACK_TYPE=BACK_TYPE,
                BACK_VALUE=BACK_VALUE,
                BACK_SIZE=BACK_SIZE,
                BACK_FILTERSIZE=BACK_FILTERSIZE,
                BACKPHOTO_TYPE=BACKPHOTO_TYPE,
                BGPolyOrder=bg_poly_order,
                DETECT_THRESH=DETECT_THRESH,
                DETECT_MINAREA=detect_minarea,
                DETECT_MAXAREA=detect_maxarea,
                DEBLEND_MINCONT=DEBLEND_MINCON,
                MaskSatContam=True,
                ConstPhotRatio=constant_phot_ratio,
                GAIN_KEY=GAIN_KEY,
                SATUR_KEY=SATUR_KEY,
                # Disk-expanded ban list: the listed positions plus every
                # pixel inside their exclusion disks, so an island offset
                # from the catalogue position is still banned (single-point
                # lookup previously failed open - the ban was silently
                # dropped when it missed the detected segment).
                XY_PriorBan=_prior_ban_xy,
                MatchTol=None,
                # Cross-match divisor (see -match_tol_factor help): larger
                # is tighter; 3.0 matches SFFT's own default.
                MatchTolFactor=float(getattr(args, "match_tol_factor", 3.0)),
                BeltHW=0.2,
                PointSource_MINELLIP=float(
                    getattr(args, "point_source_min_ellip", 0.3)
                ),
                ANALYSIS_THRESH=DETECT_THRESH,
                COARSE_VAR_REJECTION=COARSE_VAR_REJECTION,
                CVREJ_MAGD_THRESH=CVREJ_MAGD_THRESH,
                ELABO_VAR_REJECTION=ELABO_VAR_REJECTION,
                EVREJ_RATIO_THREH=EVREJ_RATIO_THREH,
                EVREJ_SAFE_MAGDEV=EVREJ_SAFE_MAGDEV,
                StarExt_iter=StarExt_iter,
                PostAnomalyCheck=True,
                PAC_RATIO_THRESH=PAC_RATIO_THRESH,
                BoundarySIZE=boundary,
                ONLY_FLAGS=ONLY_FLAGS,
                BACKEND_4SUBTRACT=BACKEND_4SUBTRACT,
                CUDA_DEVICE_4SUBTRACT=CUDA_DEVICE_4SUBTRACT,
                NUM_CPU_THREADS_4SUBTRACT=NUM_CPU_THREADS_4SUBTRACT,
            )

            def _run_esp(use_priors: bool):
                kw = dict(_esp_common)
                kw["XY_PriorSelect"] = matching_sources if use_priors else None
                # Relaxed Hough thresholds when SFFT must find its own
                # sources (SFFT defaults).
                kw["Hough_MINFR"] = _hough_minfr if use_priors else 0.1
                kw["Hough_PeakClip"] = _hough_peakclip if use_priors else 0.7
                return Easy_SparsePacket.ESP(**kw)

            _used_unvetted = False
            try:
                # First attempt: honour prior matching/ban lists from the pipeline.
                result = _run_esp(True)
            except MemoryError:
                # An OOM is not "too few priors"; retrying with the same or a
                # larger peak is likely to OOM again and hides the real cause.
                raise
            except (KeyError, AttributeError, ImportError) as e:
                # SFFT API/schema mismatch: a prior-free retry cannot fix it.
                raise RuntimeError(
                    f"SFFT ESP failed with an API/schema error "
                    f"({type(e).__name__}): {e}"
                ) from e
            except Exception as e:
                log_info(
                    f"SFFT ESP failed with {type(e).__name__} when using vetted priors: {e}"
                )
                if not ALLOW_UNVETTED_SOURCE_RETRY:
                    raise RuntimeError(
                        "SFFT failed using vetted point-source priors; refusing "
                        "automatic unvetted source matching."
                    ) from e
                log_info(
                    "This typically occurs when:"
                    f"  1. Too few prior sources for reliable kernel fitting (minimum: {args.min_prior_sources})"
                    "  2. Prior sources are collinear or poorly distributed"
                    "  3. Prior sources have large positional errors"
                    "Retrying without prior-selected sources (keeping prior-ban list)."
                )
                _used_unvetted = True
                result = _run_esp(False)
            # ESP returns (diff_image, prep_data, ...); support tuple or list.
            if len(result) < 2:
                raise ValueError(
                    f"SFFT ESP returned {len(result)} value(s), expected at least 2"
                )
            diff_image, prep_data = result[0], result[1]

            # A missing/constant/NaN diff must not be reported as success.
            _validate_diff_product(FITS_DIFF, (ny, nx), _frac_output_invalid)

            # --- Extract matched-source catalog and gate on source count ---
            # Do this BEFORE the B-Spline refinement so an under-constrained
            # first pass can still fall back to SFFT's own source matching.
            cat_key = "SExCatalog-SubSource"

            def _extract_matched_df(pd_obj):
                if not isinstance(pd_obj, dict) or cat_key not in pd_obj:
                    raise KeyError(
                        f"SFFT prep_data missing '{cat_key}'; incompatible SFFT version?"
                    )
                return _to_dataframe(pd_obj[cat_key])

            matched_sources = _extract_matched_df(prep_data)
            _n_matched = len(matched_sources)
            try:
                _anom_union.append(_extract_anomaly_xy(prep_data, matched_sources))
            except Exception:
                pass

            # Prior-ban positions take effect through SFFT's detected
            # SubSource segments: a ban position landing off any segment is
            # silently dropped from the ban list, so count the segments that
            # were actually banned and surface a shortfall.
            if (
                masked_sources is not None
                and "MASK_PriorBan" in matched_sources.columns
            ):
                _n_ban_sub = int(
                    np.count_nonzero(matched_sources["MASK_PriorBan"])
                )
                if _n_ban_sub < len(masked_sources):
                    log_warning(
                        f"SFFT mapped {_n_ban_sub} of "
                        f"{len(masked_sources)} prior-ban positions to "
                        "detected SubSources; positions without a detected "
                        "segment stay active in the kernel fit."
                    )

            # If the vetted priors yielded too few matched sources, SFFT's own
            # SExtractor detection may still find enough -- compare one prior-free
            # retry before accepting it.  The first output is backed up because a
            # larger but worse source set should not replace a valid vetted fit.
            _min_matched = 3
            _self_match_min = max(
                _min_matched,
                int(getattr(args, "self_match_min_sources", 20) or 20),
            )
            if (
                _n_matched < _self_match_min
                and matching_sources is not None
                and not _used_unvetted
                and ALLOW_UNVETTED_SOURCE_RETRY
            ):
                log_warning(
                    f"Prior-vetted matching produced {_n_matched} matched "
                    f"sources (< {_self_match_min}). Trying one prior-free "
                    "SFFT match for more kernel constraints."
                )
                _first_result = result
                _first_diff = diff_image
                _first_prep = prep_data
                _first_matched = matched_sources
                _first_n = _n_matched
                _backups = {}
                for _path in (FITS_DIFF, fits_solution):
                    if _path and os.path.isfile(_path):
                        _backup = f"{_path}.prior_backup_{os.getpid()}"
                        shutil.copy2(_path, _backup)
                        _backups[_path] = _backup
                    elif _path:
                        _backups[_path] = None

                _adopt_unvetted = False
                try:
                    result = _run_esp(False)
                    if len(result) < 2:
                        raise ValueError(
                            f"SFFT ESP returned {len(result)} value(s), "
                            "expected at least 2"
                        )
                    diff_image, prep_data = result[0], result[1]
                    matched_sources = _extract_matched_df(prep_data)
                    _n_matched = len(matched_sources)
                    # Keep the exploratory pass's anomalies even if it is
                    # rejected - a position that subtracted badly under ANY
                    # attempted kernel is evidence the retry must see.
                    try:
                        _anom_union.append(
                            _extract_anomaly_xy(prep_data, matched_sources)
                        )
                    except Exception:
                        pass

                    _eval_xy = _xy_from_sfft_catalog(matched_sources)
                    if _eval_xy.size == 0:
                        _eval_xy = _xy_from_sfft_catalog(_first_matched)
                    if _eval_xy.size == 0 and matching_sources is not None:
                        _eval_xy = np.asarray(matching_sources, dtype=float) - 1.0
                        _eval_xy = _eval_xy[np.isfinite(_eval_xy).all(axis=1)]

                    _resid_first = _diff_source_residual_scale(_first_diff, _eval_xy)
                    _resid_second = _diff_source_residual_scale(diff_image, _eval_xy)
                    _adopt_unvetted = _adopt_prior_free_retry(
                        _n_matched,
                        _first_n,
                        _self_match_min,
                        _resid_first,
                        _resid_second,
                    )
                    log_info(
                        f"Prior-free SFFT retry: matched={_n_matched} "
                        f"source-residual={_resid_second} vs prior={_resid_first}; "
                        f"adopt={_adopt_unvetted}"
                    )
                except Exception as retry_exc:
                    log_warning(
                        f"Prior-free SFFT retry failed ({type(retry_exc).__name__}: "
                        f"{retry_exc}); keeping prior-vetted result."
                    )
                    result = _first_result
                    diff_image = _first_diff
                    prep_data = _first_prep
                    matched_sources = _first_matched
                    _n_matched = _first_n

                if not _adopt_unvetted:
                    for _path, _backup in _backups.items():
                        if _backup is not None and os.path.isfile(_backup):
                            shutil.copy2(_backup, _path)
                            os.remove(_backup)
                        elif _path and os.path.isfile(_path):
                            os.remove(_path)
                    result = _first_result
                    diff_image = _first_diff
                    prep_data = _first_prep
                    matched_sources = _first_matched
                    _n_matched = _first_n
                else:
                    _used_unvetted = True
                    for _backup in _backups.values():
                        if _backup is not None and os.path.isfile(_backup):
                            os.remove(_backup)

            log_info(f"Number of sources used in matching: {_n_matched}")

            # Quality gate: warn when too few sources were used for kernel fitting.
            # With < 10 sources, the kernel solution is poorly constrained and
            # may produce dipole residuals in the difference image.
            if _n_matched < 10:
                log_info(
                    f"WARNING: Only {_n_matched} sources used for SFFT kernel fitting. "
                    f"Kernel solution may be unreliable - dipole residuals likely. "
                    f"Consider providing more pipeline-matched sources or relaxing source filtering."
                )

            # BUG 110: Hard abort when too few sources for a constrained kernel.
            # With < 3 matched sources, the kernel solution is mathematically
            # unconstrained (2 points cannot determine a 2D kernel + flux scaling).
            # SFFT will produce a wildly wrong kernel (e.g., flux scaling = -24
            # vs true ~2.5).  Abort so templates.py can fall back to HOTPANTS.
            #
            # Exception: when ConstPhotRatio=True, the flux scaling is a
            # single constant rather than a spatial polynomial, removing
            # free parameters.  This allows proceeding with 2 matched
            # sources (the kernel shape is still under-constrained, but the
            # reduced model helps prevent the most catastrophic failures).
            if _n_matched < _min_matched:
                raise RuntimeError(
                    f"SFFT kernel fitting failed: only {_n_matched} matched sources "
                    f"(minimum {_min_matched} required for a constrained kernel solution"
                    f"{' with ConstPhotRatio=True' if constant_phot_ratio else ''}). "
                    f"Field is too sparse for reliable SFFT subtraction."
                )

            # Apply B-Spline kernel if requested (SFFT v1.5.0+).
            # NOTE: in sfft 1.7.x the B-Spline path is Cupy/GPU-only - on the
            # Numpy backend SSC() returns None and ESS() raises an unbound
            # local error, so skip explicitly rather than catching it below.
            if use_bspline_kernel and _HAS_BSPLINE and BACKEND_4SUBTRACT != "Cupy":
                log_warning(
                    "B-Spline kernel refinement requires the Cupy backend "
                    "(sfft 1.7.x has no Numpy path); keeping the standard "
                    "kernel result. Install cupy to enable."
                )
                use_bspline_kernel = False
            if use_bspline_kernel and _HAS_BSPLINE:
                try:
                    log_info("Applying B-Spline kernel refinement...")
                    # SFFT 1.7.3 BSP() API is completely different from ESP():
                    # - KerSpDegree replaces KerPolyOrder
                    # - ScaSpDegree + SEPARATE_SCALING replaces ConstPhotRatio
                    # - BkgSpDegree replaces BGPolyOrder
                    # - No source detection/matching params (BSP operates on raw images)
                    # - No background estimation params (BSP models background internally)
                    # - FITS_mREF/FITS_mSCI are required mask file paths (not None)
                    from astropy.io import fits as _fits_bsp

                    # BSP only needs the image *shape* for its mask files, not
                    # the pixel data.  Read the header (NAXIS) instead of
                    # decoding the full image via getdata.
                    _ref_hdr = _fits_bsp.getheader(FITS_REF)
                    _ref_shape = (int(_ref_hdr["NAXIS2"]), int(_ref_hdr["NAXIS1"]))
                    _bsp_mref = _sidecar_path(FITS_REF, "_bsp_mask")
                    _bsp_msci = _sidecar_path(FITS_SCI, "_bsp_mask")
                    _ones_mask = np.ones(_ref_shape, dtype=np.float32)
                    _fits_bsp.writeto(_bsp_mref, _ones_mask, overwrite=True)
                    _sci_hdr = _fits_bsp.getheader(FITS_SCI)
                    _sci_shape = (int(_sci_hdr["NAXIS2"]), int(_sci_hdr["NAXIS1"]))
                    _ones_mask_sci = np.ones(_sci_shape, dtype=np.float32)
                    _fits_bsp.writeto(_bsp_msci, _ones_mask_sci, overwrite=True)
                    _bsp_kwargs = dict(
                        FITS_REF=FITS_REF,
                        FITS_SCI=FITS_SCI,
                        FITS_mREF=_bsp_mref,
                        FITS_mSCI=_bsp_msci,
                        FITS_DIFF=FITS_DIFF,
                        FITS_Solution=fits_solution,
                        ForceConv=ForceConv,
                        GKerHW=int(kernel_half_width),
                        KerSpType="Polynomial",
                        KerSpDegree=int(kernel_poly_order),
                        SEPARATE_SCALING=not constant_phot_ratio,
                        ScaSpType="Polynomial",
                        ScaSpDegree=0,
                        BkgSpType="Polynomial",
                        BkgSpDegree=int(bg_poly_order),
                        BACKEND_4SUBTRACT=BACKEND_4SUBTRACT,
                        CUDA_DEVICE_4SUBTRACT=CUDA_DEVICE_4SUBTRACT,
                        NUM_CPU_THREADS_4SUBTRACT=NUM_CPU_THREADS_4SUBTRACT,
                        VERBOSE_LEVEL=2,
                    )

                    # Kernel regularization (Hu et al. 2024): Laplacian penalty
                    # on the matching kernel sampled at the matched-source
                    # positions.  "auto" enables it on sparse fields where the
                    # delta-function basis is most prone to overfitting.
                    _rx, _ry = _pick_xy_columns(matched_sources)
                    _reg_xy = (
                        matched_sources[[_rx, _ry]].to_numpy(dtype=float)
                        if _rx is not None and _ry is not None
                        else None
                    )
                    _reg_kwargs = _resolve_kernel_regularization(
                        regularize_kernel_mode,
                        _n_matched,
                        regularize_sparse_threshold,
                        regularize_lambda,
                        _reg_xy,
                    )
                    if _reg_kwargs is not None:
                        _bsp_kwargs.update(_reg_kwargs)
                        log_info(
                            "Kernel regularization enabled "
                            f"(lambda={regularize_lambda:g}, "
                            f"{len(_reg_kwargs['XY_REGULARIZE'])} points)."
                        )
                    elif regularize_kernel_mode != "false" and (
                        regularize_kernel_mode != "auto"
                        or _n_matched < regularize_sparse_threshold
                    ):
                        log_warning(
                            "Kernel regularization requested but no valid "
                            "matched-source coordinates; running unregularized."
                        )

                    bspline_result = BSpline_Packet.BSP(**_bsp_kwargs)
                    # BSP returns (Solution, PixA_DIFF) -- NOTE the order differs
                    # from ESP/ECP, which return (PixA_DIFF, SFFTPrepDict, ...).
                    # Keep the ESP prep_data (BSP performs no source detection)
                    # and adopt the BSP Solution so downstream kernel
                    # realization (decorrelation, SOLPATH) matches the written
                    # difference image.
                    if bspline_result is not None and len(bspline_result) >= 2:
                        _bsp_solution, diff_image = bspline_result[0], bspline_result[1]
                        result = (result[0], result[1], _bsp_solution) + tuple(
                            result[3:]
                        )
                        log_info("B-Spline kernel refinement completed successfully")
                    # Clean up mask files
                    for _mf in [_bsp_mref, _bsp_msci]:
                        try:
                            os.remove(_mf)
                        except Exception:
                            pass
                except Exception as e:
                    log_warning(
                        f"B-Spline kernel refinement failed: {e}. Using standard kernel result."
                    )

            # main.py expects columns X_IMAGE_REF_SCI_MEAN, Y_IMAGE_REF_SCI_MEAN
            xcol, ycol = _pick_xy_columns(matched_sources)

            # --- Position consistency check: verify SFFT matched sources are
            # close to pipeline-vetted prior positions.  Sources that SFFT
            # finds on its own (not in the prior list) may be poorly aligned
            # and produce dipole residuals.  Log how many are far from any
            # prior so the user can diagnose subtraction quality issues.
            if (
                matching_sources is not None
                and not _used_unvetted
                and len(matching_sources) > 0
                and xcol is not None
                and ycol is not None
            ):
                prior_xy = np.asarray(matching_sources, dtype=float)  # 1-based FITS
                sfft_xy = matched_sources[[xcol, ycol]].values.astype(float)
                from scipy.spatial import cKDTree

                tree = cKDTree(prior_xy)
                dists, _ = tree.query(sfft_xy, k=1)
                _far_threshold = 5.0  # px (1-based, so ~5px in image space)
                n_far = int((dists > _far_threshold).sum())
                if n_far > 0:
                    log_info(
                        f"Position consistency: {n_far}/{len(sfft_xy)} SFFT-matched "
                        f"sources are > {_far_threshold:.0f}px from any pipeline-vetted "
                        f"prior (may be poorly aligned)."
                    )
                else:
                    log_info(
                        f"Position consistency: all {len(sfft_xy)} SFFT-matched "
                        f"sources are within {_far_threshold:.0f}px of a pipeline prior."
                    )
            out_csv = os.path.join(out_dir, f"SFFT_Matching_Sources_{out_base}.csv")
            if xcol and ycol:
                if (
                    xcol == "X_IMAGE_REF"
                    and "X_IMAGE_SCI" in matched_sources.columns
                    and "Y_IMAGE_SCI" in matched_sources.columns
                ):
                    # Have both ref and sci positions: write the mean (matches
                    # the REF_SCI_MEAN convention) instead of ref-only.
                    _xr = pd.to_numeric(matched_sources["X_IMAGE_REF"], errors="coerce")
                    _yr = pd.to_numeric(matched_sources["Y_IMAGE_REF"], errors="coerce")
                    _xs = pd.to_numeric(matched_sources["X_IMAGE_SCI"], errors="coerce")
                    _ys = pd.to_numeric(matched_sources["Y_IMAGE_SCI"], errors="coerce")
                    df_out = pd.DataFrame(
                        {
                            "X_IMAGE_REF_SCI_MEAN": (_xr + _xs) / 2.0,
                            "Y_IMAGE_REF_SCI_MEAN": (_yr + _ys) / 2.0,
                        }
                    )
                else:
                    df_out = matched_sources[[xcol, ycol]].rename(
                        columns={
                            xcol: "X_IMAGE_REF_SCI_MEAN",
                            ycol: "Y_IMAGE_REF_SCI_MEAN",
                        }
                    )
                df_out["PRIOR_ORIGIN"] = (
                    "sfft_self_match" if _used_unvetted else "pipeline_priors"
                )
                df_out.to_csv(out_csv, index=False, float_format="%.6f")
            else:
                matched_sources.to_csv(out_csv, index=False, float_format="%.6f")

        try:
            _anom_extra = None
            if _anom_union:
                _anom_extra = np.vstack(
                    [a for a in _anom_union if a is not None and a.size]
                ) if any(a is not None and a.size for a in _anom_union) else None
            _write_post_anomaly_sources_csv(
                prep_data_obj=prep_data,
                matched_df=matched_sources,
                out_dir_path=out_dir,
                out_base_name=out_base,
                extra_xy=_anom_extra,
            )
        except Exception as e:
            log_warning(f"Could not export post-anomaly sources: {e}")

        # --- Verify banned-position exclusion on the adopted solve ---
        # SFFT's Active-Mask marks exactly which pixels fed the kernel /
        # flux-scale solve.  Counting active pixels inside each banned
        # position's disk turns "the transient was banned" from a log
        # claim into a checkable card: any active pixel left inside a ban
        # disk is a verifiable exclusion failure.  Stamped on the diff
        # header so the photometry stage can flag it.
        try:
            # SFFTPrepDict masks live in SFFT's transposed (nx, ny) pixel
            # convention (cf. the pix_a_vis.T write-back in save_fitted_pix);
            # transpose back to FITS (ny, nx) so the banned-position disks
            # below land on the right pixels.
            _am = prep_data.get("Active-Mask") if isinstance(prep_data, dict) else None
            _active_mask = (
                np.asarray(_am, dtype=bool).T if _am is not None else None
            )
            _verify_r = max(_ban_disk_r, 1.5)
            _ban_mode = (
                "none"
                if masked_sources is None
                else (
                    ("disk+island" if _ban_disk_r > 0 else "island")
                    if not args.crowded
                    else ("disk" if _ban_disk_r > 0 else "unenforced")
                )
            )
            if _active_mask is None:
                if masked_sources is not None:
                    log_warning(
                        "SFFT Active-Mask unavailable - prior-ban coverage "
                        "cannot be verified for this product."
                    )
            else:
                _ban_stats = (
                    _ban_coverage_stats(_active_mask, masked_sources, _verify_r)
                    if masked_sources is not None
                    else {"n_total": 0, "n_covered": 0, "n_missed": 0, "active_px": 0}
                )
                _tgt_stats = (
                    _ban_coverage_stats(_active_mask, _target_xy, _verify_r)
                    if _target_xy is not None
                    else None
                )
                if FITS_DIFF and os.path.isfile(FITS_DIFF):
                    with fits.open(FITS_DIFF, mode="update", memmap=False) as _hd:
                        _bh = _hd[0].header
                        _bh["HIERARCH BANMODE"] = (
                            _ban_mode,
                            "prior-ban enforcement channel",
                        )
                        _bh["HIERARCH BANNTOT"] = (
                            int(_ban_stats["n_total"]),
                            "banned positions requested",
                        )
                        _bh["HIERARCH BANNOK"] = (
                            int(_ban_stats["n_covered"]),
                            "banned positions verifiably excluded",
                        )
                        _bh["HIERARCH BANMISS"] = (
                            int(_ban_stats["n_missed"]),
                            "banned positions still active in solve",
                        )
                        _bh["HIERARCH BANACTPX"] = (
                            int(_ban_stats["active_px"]),
                            "active solve pixels inside ban disks",
                        )
                        _bh["HIERARCH BANDISK"] = (
                            float(_ban_disk_r),
                            "banned-position exclusion disk radius (px)",
                        )
                        if _tgt_stats is not None:
                            _bh["HIERARCH TGTACTPX"] = (
                                int(_tgt_stats["active_px"]),
                                "active solve pixels within disk of target",
                            )
                            _bh["HIERARCH TGTBANOK"] = (
                                bool(_tgt_stats["active_px"] == 0),
                                "no solve-active pixels inside target disk",
                            )
                if _ban_stats["n_missed"]:
                    log_warning(
                        f"Prior-ban verification: {_ban_stats['n_missed']} "
                        f"of {_ban_stats['n_total']} banned positions still "
                        f"had solve-active pixels "
                        f"({_ban_stats['active_px']} px) - exclusion "
                        "incomplete."
                    )
                elif _ban_stats["n_total"]:
                    log_info(
                        f"Prior-ban verification: all "
                        f"{_ban_stats['n_total']} banned position(s) "
                        f"excluded from the solve (mode={_ban_mode})."
                    )
                if _tgt_stats is not None:
                    if _tgt_stats["active_px"] == 0:
                        log_info(
                            "Target exclusion verified: 0 solve-active "
                            f"pixels within {_verify_r:.1f}px of the target."
                        )
                    else:
                        log_warning(
                            f"Target exclusion FAILED: "
                            f"{_tgt_stats['active_px']} solve-active "
                            f"pixel(s) within {_verify_r:.1f}px of the "
                            "target - its flux fed the kernel/flux-scale "
                            "solve."
                        )
        except Exception as _ban_e:
            log_warning(f"Prior-ban verification failed (non-fatal): {_ban_e}")

        try:
            convd = fits.getheader(FITS_DIFF).get("CONVD", "UNKNOWN")
            log_info(f"[{convd}] is convolved in subtraction.")
        except Exception:
            convd = "UNKNOWN"

        # Record the convolution/photometric flux scalings in the diff header
        # directly from SFFT's return values -- avoids fragile downstream
        # log parsing (templates.py still falls back to the log if missing).
        #   result[3]/[4] = SFFT_FSCAL_MEAN / SFFT_FSCAL_SIG (convolution-based)
        #   PHOT_FSCAL    = 10^(MAG_OFFSET / -2.5) in SFFTPrepDict, inverted
        #                   when the science image was convolved.
        try:
            if (
                result is not None
                and len(result) >= 4
                and FITS_DIFF
                and os.path.isfile(FITS_DIFF)
            ):
                _fscal_conv = float(result[3])
                _fscal_sig = float(result[4]) if len(result) > 4 else float("nan")
                _phot_fscal = float("nan")
                try:
                    _mag_off = prep_data.get("MAG_OFFSET")
                    if _mag_off is not None and np.isfinite(float(_mag_off)):
                        _phot_fscal = 10.0 ** (float(_mag_off) / -2.5)
                        if str(convd).strip().upper() == "SCI":
                            _phot_fscal = 1.0 / _phot_fscal
                    else:
                        log_warning(
                            "FSCAL_PHOT unavailable: MAG_OFFSET missing or "
                            "non-finite in SFFT prep-data."
                        )
                except Exception as _fscal_e:
                    log_warning(f"FSCAL_PHOT computation failed: {_fscal_e}")
                with fits.open(FITS_DIFF, mode="update", memmap=False) as _hd:
                    _fhdr = _hd[0].header
                    if np.isfinite(_fscal_conv):
                        _fhdr["HIERARCH FSCAL_CONV"] = (
                            _fscal_conv,
                            "SFFT convolution flux scaling (mean)",
                        )
                    if np.isfinite(_fscal_sig):
                        _fhdr["HIERARCH FSCAL_SIG"] = (
                            _fscal_sig,
                            "SFFT convolution flux scaling (std)",
                        )
                    if np.isfinite(_phot_fscal):
                        _fhdr["HIERARCH FSCAL_PHOT"] = (
                            _phot_fscal,
                            "SFFT photometric flux scaling",
                        )
                    if np.isfinite(_fscal_conv) and np.isfinite(_phot_fscal):
                        _fhdr["HIERARCH FSCAL_DISC"] = (
                            abs(_fscal_conv - _phot_fscal)
                            / max(abs(_fscal_conv), abs(_phot_fscal), 1e-10)
                            * 100.0,
                            "FSCAL conv-vs-phot discrepancy (percent)",
                        )
                    # Sanity gate on the realised convolution scale.  SFFT has
                    # been observed to return fscal=-24 for under-constrained
                    # kernels; a scale near 0/negative/very large is not a
                    # photometric scale and must be flagged for the caller.
                    _fscal_ok = bool(
                        np.isfinite(_fscal_conv) and 0.1 <= abs(_fscal_conv) <= 10.0
                    )
                    _fhdr["HIERARCH FSCAL_OK"] = (
                        _fscal_ok,
                        "Flux scale within a plausible bound",
                    )
                    if not _fscal_ok:
                        log_warning(
                            f"FSCAL_CONV={_fscal_conv:.4g} is outside the "
                            "plausible [0.1, 10] bound - the kernel is likely "
                            "under-constrained (poor subtraction)."
                        )
                    _hd.flush()
                if np.isfinite(_fscal_conv) and np.isfinite(_phot_fscal):
                    log_info(
                        f"Flux scaling: convolution={_fscal_conv:.4f}, "
                        f"photometric={_phot_fscal:.4f}"
                    )
        except Exception as e:
            log_warning(f"Could not write FSCAL headers: {e}")

        # ------------------------------------------------------------------
        # Post-subtraction image quality improvements (ip_diffim-inspired + SFFT v1.5.0+)
        #
        # 1. SFFT NOISE DECORRELATION (SFFT v1.5.0+)
        #    SFFT provides built-in noise decorrelation for difference images,
        #    particularly useful for coadded images or when convolution is involved.
        #    This whitens correlated noise in the difference image.
        #
        # 2. DECORRELATION KERNEL  (DMTN-021, Reiss & Lupton 2016)
        #    The A&L PSF-matching kernel kappa is convolved with the template,
        #    which introduces pixel-pixel covariance in the difference image D.
        #    Detected sources therefore appear correlated, inflating peak S/N
        #    at scales of ~KerHW px and causing a detection threshold that must
        #    be raised to ~5.5sigma (rather than the canonical 5.0sigma) to control false
        #    positives.  The correction convolves D with a whitening
        #    (decorrelation) kernel psi computed in Fourier space from kappa and the
        #    mean variances of the two images (DMTN-021 Eq. 2):
        #
        #      psi(k) = sqrt( (sigma_1^2 + sigma_2^2) / (sigma_1^2 + kappa^2(k)*sigma_2^2) )
        #      D'   = psi x D
        #
        #    After decorrelation, pixel noise is spatially uncorrelated and
        #    matched-filter detection can be run at 5.0sigma with no excess FPR.
        #    The decorrelation kernel is ~2xKerHW px in size and inexpensive.
        #
        # 3. VARIANCE SCALING  (ScaleVarianceTask semantics, DMTN-021 4.1)
        #    Warping and co-adding introduce pixel covariance that causes the
        #    variance plane to underestimate the true noise.  The reference rescales the
        #    variance by a factor that brings IQR(D/sqrt(V)) to unity.
        #    Here we measure the actual difference-image noise (IQR sigma) and
        #    record VSCALE = sigma_diff / sigma_sci in the header; main.py then
        #    rescales the science-derived background_rms so the error model
        #    matches the difference image.  The image pixels are NOT rescaled:
        #    their flux scale is set by SFFT's kernel integral, and rescaling
        #    would bias all measured fluxes.  This is the DMTN-021 semantics --
        #    ScaleVarianceTask rescales the VARIANCE model, not the image.
        # ------------------------------------------------------------------
        log_info(
            border_msg(
                "Post-subtraction quality improvements",
                metadata="ip_diffim-inspired + SFFT v1.5.0+",
                use_ansi=False,
            )
        )
        if decorrelate_noise or save_decorrelated:
            log_info(
                "  Decorrelation kernel (DMTN-021) - whitens A&L convolution noise (detection side product)"
            )
        log_info(
            "  Variance calibration (ScaleVarianceTask) - VSCALE noise-model factor"
        )

        # Apply noise decorrelation if requested
        # Note: SFFT's DeCorrelation_Calculator requires kernel information from the SFFT solution
        # which is not easily accessible in the current pipeline architecture. The DMTN-021 decorrelation
        # provides equivalent noise whitening and is used as the primary method.
        if decorrelate_noise:
            if _HAS_DECORRELATION:
                log_info(
                    "SFFT decorrelation available but requires kernel information from SFFT solution."
                )
                log_info("Using DMTN-021 decorrelation as equivalent alternative.")
            else:
                log_info("SFFT decorrelation not available (SFFT v1.5.0+ required).")
                log_info("Using DMTN-021 decorrelation as equivalent alternative.")

        def _decorrelate_diffim(
            diff: np.ndarray,
            kernel: np.ndarray,
            var_sci: float,
            var_ref: float,
            nan_mask: np.ndarray,
        ) -> np.ndarray:
            """Apply DMTN-021 decorrelation to the A&L difference image.

            Parameters
            ----------
            diff : (H, W) float array - the raw difference image.
            kernel : (kH, kW) float array - the A&L matching kernel kappa used to
                     convolve the template (already normalised to sum ~ 1).
            var_sci : mean per-pixel variance of the science image (sigma_1^2).
            var_ref : mean per-pixel variance of the reference/template image (sigma_2^2).
            nan_mask : bool array, True where pixels are invalid; used to
                       temporarily fill NaN regions with zeros for FFTs.

            Returns
            -------
            Decorrelated difference image D' (same shape as diff).

            Notes
            -----
            Algorithm (DMTN-021 2.1):
              psi(k) = sqrt( (sigma_1^2 + sigma_2^2) / (sigma_1^2 + |kappa(k)|^2 * sigma_2^2) )

            Implementation:
              1. Embed kappa in a zero-padded array of the full image size (HxW).
                 This makes psi(k) defined at the same Fourier frequencies as D.
              2. Compute psi(k) in Fourier space.
              3. IRFFT2 back to image size, FFT-shift to centre, and extract the
                 central (2*kH + 1) x (2*kW + 1) support of psi.
                 psi is compact - its real-space support is the same spatial scale
                 as kappa itself.  Extracting at hw = kH captures >99% of the power
                 and avoids edge wrap-around artefacts.
              4. Convolve D with psi via scipy.fftconvolve (real-space, so masked
                 pixels are handled gracefully without full-image FFT).
            """
            try:
                from scipy.signal import fftconvolve

                H, W = diff.shape
                kH, kW = kernel.shape

                # --- Build psi in the full-image Fourier domain ---
                # Embed kappa in a (H, W) zero-padded array, centred at (0,0) via
                # ifftshift so that the origin is at the top-left corner (numpy
                # rfft2 convention).
                ker_full = np.zeros((H, W), dtype=np.float64)
                ker_full[:kH, :kW] = kernel
                K_f = np.fft.rfft2(np.fft.ifftshift(ker_full))  # (H, W//2+1)
                K2 = np.real(K_f * np.conj(K_f))  # |kappa(k)|^2

                denom = var_sci + K2 * var_ref
                # Guard against near-zero denominator (numerical safety)
                denom = np.where(
                    denom > 1e-30 * (var_sci + var_ref),
                    denom,
                    var_sci + var_ref,
                )
                psi_f = np.sqrt((var_sci + var_ref) / denom)  # (H, W//2+1)

                # --- Extract compact real-space psi kernel ---
                # IRFFT2 back to image size then FFT-shift to centre.
                psi_full = np.real(np.fft.irfft2(psi_f, s=(H, W)))  # (H, W)
                psi_full = np.fft.fftshift(psi_full)

                # Extract central +/-kH / +/-kW support (psi is compact at ~kernel scale)
                cH, cW = H // 2, W // 2
                hw_h, hw_w = max(kH, 1), max(kW, 1)
                psi_small = psi_full[
                    cH - hw_h : cH + hw_h + 1,
                    cW - hw_w : cW + hw_w + 1,
                ].copy()

                # Normalise so psi preserves total flux (unit sum, not unit energy)
                psi_sum = float(psi_small.sum())
                if abs(psi_sum) > 1e-10:
                    psi_small /= psi_sum

                # --- Convolve D with psi ---
                # Replace NaNs with 0 for convolution; restore afterwards.
                diff_filled = diff.copy()
                diff_filled[nan_mask] = 0.0

                diff_decorr = fftconvolve(diff_filled, psi_small, mode="same")

                diff_decorr[nan_mask] = np.nan
                return diff_decorr.astype(diff.dtype)

            except Exception as _e:
                log_warning(f"Decorrelation kernel failed ({_e}); skipping.")
                return diff

        def _measure_diff_noise_sigma(
            diff: np.ndarray,
            nan_mask: np.ndarray,
        ) -> float:
            """IQR-based noise sigma of the difference image.

            The IQR resists bright sources and artifacts.  Returns NaN
            when too few valid pixels are available.

            Note: this deliberately does NOT rescale the difference image.
            SFFT's kernel integral already sets the photometric flux scale of
            the difference image; rescaling the pixels to hit a predicted
            noise target would silently corrupt that calibration.  Following
            ScaleVarianceTask semantics, the *noise model* is corrected
            instead (via the VSCALE header keyword consumed by main.py).
            """
            try:
                valid = ~nan_mask & np.isfinite(diff)
                if valid.sum() < 1000:
                    return float("nan")
                q25, q75 = np.percentile(diff[valid], [25.0, 75.0])
                iqr_sigma = (q75 - q25) / 1.3489795003921634  # 1/Phi^-1(0.75)
                if iqr_sigma < 1e-10 or not np.isfinite(iqr_sigma):
                    return float("nan")
                return float(iqr_sigma)
            except Exception as _e:
                log_warning(f"Noise sigma measurement failed ({_e}); skipping.")
                return float("nan")

        # Apply optional decorrelation + variance calibration to the SFFT output.
        #
        # IMPORTANT: the main FITS_DIFF always keeps the original SFFT pixels.
        # Decorrelation (DMTN-021) whitens the noise but changes the
        # difference-image PSF (P -> P x psi); it is a detection-only product,
        # written to a *_decorr.fits side file.  Likewise the measured noise
        # level is propagated through the VSCALE header keyword (consumed by
        # main.py to rescale background_rms) rather than by rescaling pixels,
        # which would corrupt the photometric flux calibration.
        try:
            with fits.open(FITS_DIFF, mode="update", memmap=False) as hdul:
                diff_arr = np.asarray(hdul[0].data, dtype=np.float64)
                diff_hdr = hdul[0].header

                # Masked pixels that stayed finite carry unsubtracted input
                # flux; they would contaminate the decorrelation convolution
                # and the noise IQR below, so invalidate them up front.
                if output_invalid_mask.shape == diff_arr.shape:
                    _n_leak = int(
                        np.count_nonzero(np.isfinite(diff_arr) & output_invalid_mask)
                    )
                    if _n_leak:
                        log_info(
                            f"Invalidating {_n_leak} finite masked pixels in diff "
                            "(saturated/defect footprints carrying raw input flux)."
                        )
                        diff_arr[output_invalid_mask] = np.nan

                _nan_mask = ~np.isfinite(diff_arr)

                # Estimate per-image variances from sigma-clipped noise of each
                # input image (use the data already loaded).  clean_fits_nans
                # writes the 0.0 sentinel for invalid pixels - those are
                # finite, so they would drag the IQR toward zero on heavily
                # masked images.  Exclude them alongside the non-finite.
                _sci_var = None
                _ref_var = None

                def _frame_var(path: str, label: str) -> Optional[float]:
                    """Per-image variance from a noise/RMS extension, if present.

                    Returns None when no usable sigma map exists so the caller
                    can fall back to an IQR estimate.
                    """
                    try:
                        with fits.open(path, memmap=False) as _hd:
                            for prefix in ("NOISE", "RMS", "ERR", "SIG", "STD"):
                                try:
                                    _im = _hd[prefix, 1].data
                                except Exception:
                                    continue
                                if _im is None:
                                    continue
                                _d = np.asarray(_im, dtype=float)
                                _f = _d[np.isfinite(_d) & (_d > 0)]
                                if _f.size > 1000:
                                    _q25, _q75 = np.percentile(_f, [25.0, 75.0])
                                    _var = ((_q75 - _q25) / 1.3489795003921634) ** 2
                                    log_info(
                                        f"{label} variance from '{prefix}' extension."
                                    )
                                    return float(_var)
                    except Exception as _ve:
                        log_warning(f"Failed to read {label} noise extension: {_ve}")
                    return None

                _sci_var = _frame_var(FITS_SCI, "science")
                _ref_var = _frame_var(FITS_REF, "template")
                try:
                    if _sci_var is None or _ref_var is None:
                        # Fall back to an IQR of the pixel values.  clean_fits_nans
                        # writes the 0.0 sentinel for invalid pixels - those are
                        # finite, so they would drag the IQR toward zero on heavily
                        # masked images.  Exclude them alongside the non-finite.
                        with fits.open(FITS_SCI, memmap=True) as _hd:
                            _d = _hd[0].data
                            _sci_vals = _d[np.isfinite(_d) & (_d != 0.0)].ravel()
                        with fits.open(FITS_REF, memmap=True) as _hd:
                            _d = _hd[0].data
                            _ref_vals = _d[np.isfinite(_d) & (_d != 0.0)].ravel()
                        if len(_sci_vals) > 1000 and len(_ref_vals) > 1000:
                            _q25s, _q75s = np.percentile(_sci_vals, [25.0, 75.0])
                            _q25r, _q75r = np.percentile(_ref_vals, [25.0, 75.0])
                            _sci_var = ((_q75s - _q25s) / 1.3489795003921634) ** 2
                            _ref_var = ((_q75r - _q25r) / 1.3489795003921634) ** 2
                except Exception as _ve:
                    log_warning(f"Variance estimation from inputs failed: {_ve}")

                # --- Realize the SFFT matching kernel at the image centre ---
                # Shared by the decorrelation step and by the expected-variance
                # diagnostic below.  Result[2] is the SFFT solution array.
                _ker_2d = None
                try:
                    if len(result) >= 3:
                        from sfft.utils.SFFTSolutionReader import Realize_MatchingKernel

                        _solution = result[2]
                        _kerhw = int(diff_hdr.get("KERHW", 0))
                        if _kerhw > 0 and _solution is not None:
                            _L = 2 * _kerhw + 1
                            # SFFT transposes images on load (fits.getdata().T),
                            # so its internal N0 = nx (columns), N1 = ny (rows).
                            # image shape is (ny, nx), so swap for FromArray.
                            _ny_img, _nx_img = ny, nx
                            _DK = int(
                                diff_hdr.get("KERORDER", diff_hdr.get("KERPOLY", 0))
                            )
                            _Fpq_raw = diff_hdr.get(
                                "BGORDER", diff_hdr.get("BGPOLY", 0)
                            )
                            _Fpq = int((_Fpq_raw + 1) * (_Fpq_raw + 2) // 2)
                            # Realize the kernel at the image centre.
                            # Realize_MatchingKernel takes XY_q in [X, Y] = [col, row]
                            # order (SFFT's Fortran convention).
                            _cx = (float(_nx_img) + 1.0) / 2.0  # X = column
                            _cy = (float(_ny_img) + 1.0) / 2.0  # Y = row
                            _XY_q = np.array([[_cx, _cy]])
                            _ker_stack = Realize_MatchingKernel(_XY_q).FromArray(
                                Solution=_solution,
                                N0=_nx_img,
                                N1=_ny_img,  # SFFT: N0=nx, N1=ny
                                L0=_L,
                                L1=_L,
                                DK=_DK,
                                Fpq=_Fpq,
                            )
                            # KerStack[0] is the kernel at the requested coordinate.
                            # SFFT stores the kernel in transposed (X, Y) = (col, row)
                            # order.  Transpose to numpy (Y, X) = (row, col) for
                            # fftconvolve with non-transposed images.
                            _cand = np.asarray(_ker_stack[0]).squeeze().T
                            if (
                                _cand.ndim == 2
                                and _cand.shape[0] == _L
                                and _cand.shape[1] == _L
                            ):
                                _ker_2d = _cand
                except Exception as _e:
                    log_warning(f"Could not realize SFFT matching kernel: {_e}")

                _ker_l2 = None
                _ker_noise = _ker_negfrac = _ker_conc = None
                if _ker_2d is not None:
                    _ker_l2 = float(np.sqrt(np.nansum(_ker_2d**2)))
                    if not np.isfinite(_ker_l2) or _ker_l2 <= 0:
                        _ker_l2 = None

                # --- Kernel-quality audit ---
                # The delta-basis solve spreads white noise across all kernel
                # pixels; the wing MAD relative to the peak measures it.
                # On an under-constrained solve (few matched sources, large
                # kernel) the wings are mostly noise and convolve into
                # bright-star residuals that background-noise metrics miss.
                # KERNOISE is read by templates.py to drive the small-kernel
                # retry; KERNEG records the sidelobe mass for provenance.
                _ker_noise_warn = float(
                    getattr(args, "kernel_noise_thresh", 0.12) or 0.12
                )
                try:
                    if _ker_2d is not None:
                        _Lk = _ker_2d.shape[0]
                        _khalf = (_Lk - 1) / 2.0
                        _ky, _kx = np.mgrid[0:_Lk, 0:_Lk]
                        _kr = np.hypot(_ky - _khalf, _kx - _khalf)
                        _kpeak = float(np.nanmax(_ker_2d))
                        _kout = _ker_2d[_kr > 0.8 * _khalf]
                        _kout = _kout[np.isfinite(_kout)]
                        _ker_noise = None
                        if _kpeak > 0 and _kout.size >= 8:
                            _kmed = float(np.median(_kout))
                            _ker_noise = float(
                                1.4826 * np.median(np.abs(_kout - _kmed)) / _kpeak
                            )
                        _kabs = float(np.nansum(np.abs(_ker_2d)))
                        _ker_negfrac = (
                            float(np.nansum(np.abs(_ker_2d[_ker_2d < 0])) / _kabs)
                            if _kabs > 0
                            else None
                        )
                        # Kernel concentration: |kernel| mass inside the
                        # expected support (r <= FWHM_conv) divided by the
                        # area fraction inside that radius.  A real
                        # broadening kernel piles mass in the centre
                        # (KERCONC ~1.7+); an under-constrained solve
                        # spreads mass uniformly so mass tracks area and
                        # KERCONC ~1.0 - no coherent core exists at all,
                        # which KERNOISE alone does not distinguish.
                        _ker_conc = None
                        try:
                            _fs = float(diff_hdr.get("FWHM_SCI", 0) or 0)
                            _fr = float(diff_hdr.get("FWHM_REF", 0) or 0)
                            _fconv = float(
                                np.sqrt(
                                    max(max(_fs, _fr) ** 2 - min(_fs, _fr) ** 2, 0.0)
                                )
                            )
                            _rc = max(3.0, _fconv) if _fconv > 0 else (0.4 * _khalf)
                            _kin = np.abs(_ker_2d[_kr <= _rc])
                            _kin = _kin[np.isfinite(_kin)]
                            _n_in = int(np.count_nonzero(_kr <= _rc))
                            _n_tot = int(np.count_nonzero(np.isfinite(_kr)))
                            if _kabs > 0 and _kin.size and _n_tot > 0:
                                _ker_conc = float(
                                    (np.nansum(_kin) / _kabs) / (_n_in / _n_tot)
                                )
                        except Exception:
                            _ker_conc = None
                        if _ker_conc is not None and np.isfinite(_ker_conc):
                            diff_hdr["KERCONC"] = (
                                round(_ker_conc, 4),
                                "Kernel core-mass concentration (uniform=1)",
                            )
                        # Truncation discriminators: KERNOISE alone cannot
                        # separate an under-constrained solve (incoherent
                        # wing noise) from a stamp too small for the true
                        # kernel (coherent mass left at the stamp edge).
                        # KEREDGE = |k| mass fraction in the outer annulus;
                        # KERCOH  = |mean(wing)| / MAD(wing) sign coherence.
                        # Both high -> the kernel is truncated, so a retry
                        # must GROW the stamp, not shrink it.
                        _kedge = kernel_edge_metrics(_ker_2d)
                        if _kedge["keredge"] is not None:
                            diff_hdr["KEREDGE"] = (
                                round(_kedge["keredge"], 4),
                                "Kernel |k| mass frac in outer annulus",
                            )
                        if _kedge["kercoh"] is not None and np.isfinite(
                            _kedge["kercoh"]
                        ):
                            diff_hdr["KERCOH"] = (
                                round(_kedge["kercoh"], 4),
                                "Kernel wing |mean|/MAD (coherent=truncated)",
                            )
                        if _ker_noise is not None and np.isfinite(_ker_noise):
                            diff_hdr["KERNOISE"] = (
                                round(_ker_noise, 4),
                                "Kernel wing MAD / peak (solve noise level)",
                            )
                            _kmsg = f"Kernel quality: wing noise/peak={_ker_noise:.3f}"
                            if _ker_negfrac is not None:
                                diff_hdr["KERNEG"] = (
                                    round(_ker_negfrac, 4),
                                    "Kernel negative-mass fraction",
                                )
                                _kmsg += f", negative mass={_ker_negfrac:.2f}"
                            if _ker_noise > _ker_noise_warn:
                                _kmsg += " -- under-constrained solve"
                                log_warning(_kmsg)
                            else:
                                log_info(_kmsg)
                except Exception as _kq_e:
                    log_warning(f"Kernel-quality audit failed ({_kq_e}); skipping.")

                # Diagnostic-plot format shared by the kernel and matching
                # plots; resolved once so a skipped kernel block cannot leave
                # the name undefined for generate_plot().
                _plot_fmt = (
                    str(getattr(args, "plot_format", "png") or "png")
                    .strip()
                    .lower()
                    .lstrip(".")
                )
                if _plot_fmt not in ("png", "svg"):
                    _plot_fmt = "png"

                # --- Kernel PNG ---
                # The realized matching kernel is the direct evidence for
                # under-constrained solves (noisy wings), undersized kernels
                # (clipped core), and sidelobes (dipole residuals) - write it
                # whenever the kernel was realized, not just on -plot runs.
                try:
                    if _ker_2d is not None:
                        import matplotlib

                        matplotlib.use("agg")
                        import matplotlib.pyplot as plt
                        from astropy.visualization import ZScaleInterval
                        from matplotlib.colors import (
                            LinearSegmentedColormap,
                            TwoSlopeNorm,
                        )
                        from ..core.plotting_utils import (
                            apply_autophot_mplstyle,
                            autophot_colorbar,
                            get_divergent_color,
                            get_plot_color,
                            safe_tight_layout,
                        )

                        apply_autophot_mplstyle()
                        _kfig, _kax = plt.subplots(
                            1,
                            2,
                            figsize=set_size(540, aspect=0.8),
                            dpi=150,
                            gridspec_kw={"width_ratios": (1.0, 1.2)},
                        )
                        _Lk = _ker_2d.shape[0]
                        _khalf = (_Lk - 1) / 2.0
                        _finite_kernel = _ker_2d[np.isfinite(_ker_2d)]
                        _kzmin, _kzmax = ZScaleInterval().get_limits(_finite_kernel)
                        _kvlim = max(abs(_kzmin), abs(_kzmax))
                        if not np.isfinite(_kvlim) or _kvlim <= 0:
                            _kvlim = float(np.nanmax(np.abs(_finite_kernel)))
                        if not np.isfinite(_kvlim) or _kvlim <= 0:
                            _kvlim = 1.0
                        _norm = TwoSlopeNorm(vcenter=0.0, vmin=-_kvlim, vmax=_kvlim)
                        _div_cmap = LinearSegmentedColormap.from_list(
                            "autophot_divergent",
                            [
                                get_divergent_color("negative"),
                                get_divergent_color("neutral"),
                                get_divergent_color("positive"),
                            ],
                        )
                        _im = _kax[0].imshow(
                            _ker_2d,
                            norm=_norm,
                            cmap=_div_cmap,
                            origin="lower",
                            interpolation="nearest",
                            extent=(
                                -_khalf - 0.5,
                                _khalf + 0.5,
                                -_khalf - 0.5,
                                _khalf + 0.5,
                            ),
                        )
                        _kax[0].axhline(
                            0.0,
                            color=get_plot_color("error_bar"),
                            lw=0.6,
                            alpha=0.6,
                        )
                        _kax[0].axvline(
                            0.0,
                            color=get_plot_color("error_bar"),
                            lw=0.6,
                            alpha=0.6,
                        )
                        _kax[0].set_title("2-D Matching Kernel")
                        _kax[0].set_xlabel("X offset [px]")
                        _kax[0].set_ylabel("Y offset [px]")
                        _kax[0].set_aspect("equal", adjustable="box")
                        _kax[0].locator_params(axis="both", nbins=5)
                        _kcbar = autophot_colorbar(
                            _im,
                            ax=_kax[0],
                            fraction=0.046,
                            pad=0.03,
                            ticks=np.linspace(-_kvlim, _kvlim, 5),
                            format="%.2g",
                        )
                        _kcbar.set_label("Amplitude")

                        # Axis-aligned cuts show the signed kernel profile
                        # without assuming azimuthal symmetry.
                        _c = int(round(_khalf))
                        _offsets = np.arange(-_c, _c + 1)
                        _kax[1].axhline(
                            0.0,
                            color=get_plot_color("zero_line"),
                            lw=0.8,
                            alpha=0.5,
                        )
                        _kax[1].axvline(
                            0.0,
                            color=get_plot_color("error_bar"),
                            lw=0.6,
                            alpha=0.6,
                        )
                        _profiles = (
                            (
                                "X",
                                _ker_2d[_c, :],
                                "o",
                                get_plot_color("negative"),
                            ),
                            (
                                "Y",
                                _ker_2d[:, _c],
                                "s",
                                get_plot_color("threshold_line"),
                            ),
                        )
                        for _label, _vals, _marker, _color in _profiles:
                            _keep = np.isfinite(_vals)
                            _kax[1].step(
                                _offsets[_keep],
                                _vals[_keep],
                                where="mid",
                                color=_color,
                                lw=1.0,
                                marker=_marker,
                                ms=3.6,
                                mfc="none",
                                mec=_color,
                                mew=0.9,
                                alpha=0.95,
                                label=_label,
                                zorder=3,
                            )
                        _tick_mid = max(1, int(round(_c / 2.0)))
                        _xticks = np.array([-_c, -_tick_mid, 0, _tick_mid, _c])
                        _kax[1].set_xlim(-_c - 0.5, _c + 0.5)
                        _kax[1].set_xticks(_xticks)
                        _kax[1].set_box_aspect(1)
                        _kax[1].set_title("Kernel Profile")
                        _kax[1].set_xlabel("Offset from centre [px]")
                        _kax[1].set_ylabel("Kernel value")
                        _kax[1].grid(
                            True,
                            which="both",
                            linestyle=":",
                            linewidth=0.5,
                            alpha=0.7,
                        )
                        _kax[1].legend(loc="best", frameon=False, fontsize=8, ncol=2)

                        safe_tight_layout(_kfig)
                        autophot_sci_axes(_kfig)
                        _kfig.savefig(
                            os.path.join(
                                out_dir, f"SFFT_Kernel_{out_base}.{_plot_fmt}"
                            ),
                            bbox_inches="tight",
                            facecolor=get_plot_color("figure_facecolor"),
                        )
                        plt.close(_kfig)
                except Exception as _kpng_e:
                    log_warning(f"Kernel PNG failed ({_kpng_e}); skipping.")

                # Realized kernel-fit source count.  templates.py provisions
                # kernel size/order from priors before SFFT runs; this
                # measured count lets the pipeline re-check that provisioning
                # instead of trusting an assumed self-match total.
                try:
                    _n_kersrc = (
                        len(matched_sources)
                        if isinstance(matched_sources, pd.DataFrame)
                        else 0
                    )
                    diff_hdr["NKERSRC"] = (
                        int(_n_kersrc),
                        "Sources retained for SFFT kernel fit",
                    )
                    diff_hdr["PRIORSRC"] = (
                        (
                            "ecp"
                            if _used_unvetted is None
                            else ("self" if _used_unvetted else "pipe")
                        ),
                        "SFFT source selection: pipeline priors or self-match",
                    )
                except Exception:
                    pass

                # Which image was convolved?  CONVD records the actual
                # direction (also resolves AUTO); fall back to ForceConv.
                _convd_side = str(diff_hdr.get("CONVD", "")).strip().upper()
                if _convd_side not in ("REF", "SCI"):
                    _convd_side = ForceConv if ForceConv in ("REF", "SCI") else "REF"

                # Kernel-implied noise autocorrelation for the quality gate.
                # Convolving white noise with K correlates it with profile
                # corr(K, K); the difference image inherits that correlation
                # in proportion to the convolved side's variance fraction.
                # Positive lag correlation from a broadening match is expected
                # physics, not a subtraction defect - record the level so the
                # gate can score measured-vs-expected instead of penalising
                # the convolution itself.  EXPACN covers the rarer case of
                # kernel-implied negative correlation (sidelobe kernels).
                try:
                    if (
                        _ker_2d is not None
                        and _sci_var is not None
                        and _ref_var is not None
                    ):
                        from scipy.signal import correlate as _sig_corr

                        _kk = _sig_corr(_ker_2d, _ker_2d, mode="full")
                        _kc = _kk.shape[0] // 2
                        _ac0 = _kk[_kc, _kc]
                        if np.isfinite(_ac0) and _ac0 > 0:
                            # 1-D row/column profile matching the gate's
                            # measurement convention, normalised to lag 0.
                            _lag_max = min(20, _kc)
                            _ac_prof = np.concatenate(
                                [
                                    _kk[_kc, _kc + 1 : _kc + _lag_max + 1],
                                    _kk[_kc + 1 : _kc + _lag_max + 1, _kc],
                                ]
                            ) / _ac0
                            _ac_prof = _ac_prof[np.isfinite(_ac_prof)]
                            if _ac_prof.size:
                                _k2 = float(np.nansum(_ker_2d**2))
                                _var_conv = (
                                    float(_sci_var)
                                    if _convd_side == "SCI"
                                    else float(_ref_var)
                                ) * _k2
                                _var_other = (
                                    float(_ref_var)
                                    if _convd_side == "SCI"
                                    else float(_sci_var)
                                )
                                _f_conv = _var_conv / max(
                                    _var_conv + _var_other, 1e-30
                                )
                                _exp_pos = _f_conv * max(
                                    float(np.max(_ac_prof)), 0.0
                                )
                                _exp_neg = _f_conv * min(
                                    float(np.min(_ac_prof)), 0.0
                                )
                                diff_hdr["EXPAC"] = (
                                    round(float(_exp_pos), 4),
                                    "Expected +noise autocorr (kernel-implied)",
                                )
                                diff_hdr["EXPACN"] = (
                                    round(float(_exp_neg), 4),
                                    "Expected -noise autocorr (kernel-implied)",
                                )
                                log_info(
                                    f"Expected kernel-implied noise autocorr: "
                                    f"+{_exp_pos:.3f} / {_exp_neg:.3f} "
                                    f"(convolved-side fraction {_f_conv:.2f})."
                                )
                except Exception as _expac_e:
                    log_warning(
                        f"Expected-autocorr estimate failed ({_expac_e}); skipping."
                    )

                # --- Step 1: Noise decorrelation (detection-only product) ---
                # Runs only when explicitly requested (decorrelate_noise /
                # save_decorrelated).  The decorrelated image is written to
                # *_decorr.fits; diff_arr for photometry is left untouched.
                _applied_decorr = False
                if decorrelate_noise or save_decorrelated:
                    if (
                        _ker_2d is not None
                        and _sci_var is not None
                        and _ref_var is not None
                    ):
                        try:
                            # _decorrelate_diffim(diff, kernel, var_unconv, var_conv, mask):
                            # the convolved side's variance is multiplied by |kappa|^2.
                            if _convd_side == "SCI":
                                _decorr = _decorrelate_diffim(
                                    diff_arr,
                                    _ker_2d,
                                    float(_ref_var),
                                    float(_sci_var),
                                    _nan_mask,
                                )
                            else:
                                _decorr = _decorrelate_diffim(
                                    diff_arr,
                                    _ker_2d,
                                    float(_sci_var),
                                    float(_ref_var),
                                    _nan_mask,
                                )
                            _decorr_diff_path = _sidecar_path(FITS_DIFF, "_decorr")
                            _decorr_hdr = diff_hdr.copy()
                            _decorr_hdr["DECORR"] = (
                                True,
                                "DMTN-021 A&L decorrelation applied",
                            )
                            _decorr_hdr["PURPOSE"] = "DETECTION"
                            safe_fits_write(
                                _decorr_diff_path,
                                _decorr.astype(np.float32),
                                _decorr_hdr,
                                overwrite=True,
                            )
                            _applied_decorr = True
                            log_info(
                                f"Decorrelation kernel applied: KerHW={int(diff_hdr.get('KERHW', 0))} px, "
                                f"sigma_sci={np.sqrt(_sci_var):.2f}, sigma_ref={np.sqrt(_ref_var):.2f}. "
                                f"Saved decorrelated image for detection: {_decorr_diff_path}"
                            )
                        except Exception as _de:
                            log_warning(f"Decorrelation failed ({_de}); skipping.")
                    else:
                        log_warning(
                            "Noise decorrelation requested but the matching "
                            "kernel or input variances are unavailable; skipped."
                        )
                diff_hdr["DECORR"] = (
                    False,
                    "Non-decorrelated difference image (photometry)",
                )

                # --- Step 2: Variance calibration of the noise MODEL ---
                # Measure the actual difference-image noise (IQR sigma) and
                # record VSCALE = sigma_diff / sigma_sci.  main.py multiplies
                # the science-derived background_rms by VSCALE so the error
                # model matches the difference image.  The image pixels are
                # NOT rescaled: their flux scale is set by SFFT's kernel
                # integral and rescaling would bias all measured fluxes.
                _applied_vscale = False
                if _sci_var is not None and _sci_var > 0:
                    _sigma_diff = _measure_diff_noise_sigma(diff_arr, _nan_mask)
                    if np.isfinite(_sigma_diff) and _sigma_diff > 0:
                        _vscale = _sigma_diff / float(np.sqrt(_sci_var))
                        # Diagnostic decomposition: how much of the excess is
                        # explained by the kernel L2 norm on the convolved side.
                        if _ker_l2 is not None and _ref_var is not None:
                            _k2 = _ker_l2**2
                            _var_exp = (
                                _sci_var * _k2 + _ref_var
                                if _convd_side == "SCI"
                                else _sci_var + _ref_var * _k2
                            )
                            _explained = float(np.sqrt(_var_exp / _sci_var))
                            log_info(
                                f"Noise check: measured sigma_diff={_sigma_diff:.4g}, "
                                f"kernel-L2 expectation vs sigma_sci={_explained:.3f}x "
                                f"(VSCALE={_vscale:.4f})."
                            )
                        # Record the measured factor up to the same generous
                        # sanity cap the ZOGY backend uses (1e4).  The old 5.0
                        # cap silently left VSCALE=1.0 - understating the
                        # uncertainty by up to the true factor.  VSCALE<1 (an
                        # over-subtraction noise deficit) is also recorded so
                        # the error model is honest in both directions.
                        if 0.2 < _vscale < 1e4:
                            diff_hdr["VSCALE"] = (
                                round(float(_vscale), 6),
                                "Noise-model factor sigma_diff/sigma_sci (IQR)",
                            )
                            _applied_vscale = True
                            if _vscale > 5.0:
                                log_warning(
                                    f"Difference-image noise is {_vscale:.1f}x the "
                                    "science noise model - suspiciously large "
                                    "(check subtraction quality); VSCALE written "
                                    "to header regardless."
                                )
                            elif _vscale < 0.8:
                                log_warning(
                                    f"Difference-image noise is only {_vscale:.2f}x "
                                    "the science model - possible over-subtraction; "
                                    "VSCALE written to header."
                                )
                            else:
                                log_info(
                                    f"Variance calibration: VSCALE={_vscale:.4f} written "
                                    "to header; background_rms will be rescaled to "
                                    "match the measured difference-image noise."
                                )
                        elif _vscale >= 1e4:
                            log_warning(
                                f"Difference-image noise is {_vscale:.1f}x the science "
                                "noise model - implausibly large; leaving VSCALE=1.0 "
                                "(check subtraction quality)."
                            )
                        else:
                            log_info(
                                f"Variance calibration: noise consistent "
                                f"(sigma_diff/sigma_sci={_vscale:.3f}); VSCALE=1."
                            )

                decorr_status = "ON (side file)" if _applied_decorr else "OFF"
                vscale_status = "ON" if _applied_vscale else "OFF"
                log_info(
                    f"Post-subtraction summary: decorrelation={decorr_status}, variance scaling={vscale_status}"
                )

                hdul[0].data = diff_arr.astype(np.float32)
                hdul[0].header = diff_hdr

        except Exception as _post_e:
            log_warning(
                f"Post-subtraction processing failed ({_post_e}); skipping.",
            )
            logger.debug("Post-subtraction processing traceback", exc_info=True)

        # ------------------------------------------------------------------
        # Re-impose the full invalid-pixel mask on the output difference
        # products.  Two layers: no-data inputs (NaN/zero - chip gaps, SWarp
        # padding) and the universal source mask (saturated/defect
        # footprints).  Masked pixels that stayed finite carry unsubtracted
        # input flux and read as transient candidates downstream, so they
        # must not survive into the saved products.  This also covers the
        # path where post-subtraction processing raised before writing.
        # ------------------------------------------------------------------
        if np.any(output_invalid_mask) and FITS_DIFF and os.path.isfile(FITS_DIFF):
            for _path, _label in (
                (FITS_DIFF, "main diff"),
                (_sidecar_path(FITS_DIFF, "_decorr"), "decorrelated diff"),
            ):
                if not os.path.isfile(_path):
                    continue
                try:
                    _n_new, _n_tot = _remask_diff_fits(_path, output_invalid_mask)
                    log_info(
                        f"Output mask applied to {_label}: {_n_new} finite "
                        f"masked pixels invalidated ({_n_tot} total non-finite)."
                    )
                except Exception as _e:
                    log_warning(f"Could not apply output mask to {_label}: {_e}")

        # Write ForceConv and solution path to difference image header so
        # downstream photometry knows which PSF the difference image has and
        # can retrieve the SFFT kernel to convolve the science ePSF.
        # ForceConv=REF => DIFF has science PSF; ForceConv=SCI => DIFF has ref PSF.
        # SFFT already writes FWHM_SCI, FWHM_REF, KERHW, KERORDER, BGORDER to header.
        try:
            if FITS_DIFF and os.path.isfile(FITS_DIFF):
                with fits.open(FITS_DIFF, mode="update", memmap=False) as hdul:
                    hdr = hdul[0].header
                    hdr["FORCECON"] = (
                        ForceConv,
                        "SFFT convolution direction (REF or SCI)",
                    )
                    if fits_solution and os.path.isfile(fits_solution):
                        hdr["SOLPATH"] = (
                            fits_solution,
                            "Path to SFFT solution FITS (kernel)",
                        )
                    hdul.flush()
        except Exception as e:
            log_warning(f"Failed to write ForceConv/solution header: {e}")

        t1_sfft = time.time()
        log_info(f"SFFT core elapsed: {t1_sfft - t0_sfft:.3f} s")

        # --- Save Fitted-Pixel Visuals (sequential to avoid extra processes / semaphore leaks) ---
        if args.plot:

            def save_fitted_pix(label: str, fits_path: str) -> None:
                try:
                    pix_a = prep_data.get(f"PixA_{label}")
                    active_mask = prep_data.get("Active-Mask")
                    if pix_a is None or active_mask is None:
                        return
                    sky, sky_sig = SkyLevel_Estimator.SLE(PixA_obj=pix_a)
                    noise = np.random.normal(sky, sky_sig, pix_a.shape)
                    pix_a_vis = pix_a.copy()
                    pix_a_vis[~active_mask] = noise[~active_mask]
                    out_path = os.path.join(
                        out_dir,
                        f"{os.path.basename(fits_path).replace('.fits', '')}.fittedPix.fits",
                    )
                    with fits.open(fits_path, mode="readonly") as hdl:
                        header_copy = hdl[0].header.copy()
                    safe_fits_write(out_path, pix_a_vis.T, header_copy)
                except Exception as e:
                    log_warning(f"Failed to save fitted-pixel for {label}: {e}")

            for _label, _path in [("SCI", FITS_SCI), ("REF", FITS_REF)]:
                save_fitted_pix(_label, _path)

        # --- Diagnostic Plot (Parallel) ---
        if args.plot:

            def generate_plot() -> None:
                try:
                    import matplotlib

                    matplotlib.use("agg")
                    import matplotlib.pyplot as plt

                    ast_ss = prep_data.get("SExCatalog-SubSource")
                    if ast_ss is None or len(ast_ss) == 0:
                        return
                    required_cols = [
                        "MAG_REF_REF",
                        "MAGERR_REF_REF",
                        "MAG_REF_SCI",
                        "MAGERR_REF_SCI",
                    ]
                    # Handle both pandas DataFrame and astropy Table
                    col_names = (
                        ast_ss.columns
                        if hasattr(ast_ss, "columns")
                        else ast_ss.dtype.names
                    )
                    missing_cols = [c for c in required_cols if c not in col_names]
                    if missing_cols:
                        log_warning(
                            f"Diagnostic plot skipped - missing columns: {missing_cols}. "
                            "SFFT catalog schema may differ from expected version."
                        )
                        return

                    n_input = (
                        len(matching_sources) if matching_sources is not None else 0
                    )
                    n_final = len(ast_ss)

                    x_data = ast_ss["MAG_REF_REF"]
                    ex_data = ast_ss["MAGERR_REF_REF"]
                    y_data = ast_ss["MAG_REF_SCI"] - ast_ss["MAG_REF_REF"]
                    ey_data = ast_ss["MAGERR_REF_SCI"]
                    median = np.median(y_data)
                    lower, upper = (
                        median - CVREJ_MAGD_THRESH,
                        median + CVREJ_MAGD_THRESH,
                    )
                    from ..core.plotting_utils import (
                        autophot_sci_axes,
                        autophot_sci_axes,
                        apply_autophot_mplstyle,
                        get_plot_color,
                    )

                    apply_autophot_mplstyle()
                    fig, ax = plt.subplots(figsize=set_size(540, aspect=1.01), dpi=150)
                    ax.errorbar(
                        x_data,
                        y_data,
                        xerr=ex_data,
                        yerr=ey_data,
                        fmt="o",
                        markersize=3.5,
                        mfc="none",
                        color=get_plot_color("sfft_scatter"),
                        ecolor=get_plot_color("sfft_scatter"),
                        capsize=3.5 / 4,
                        elinewidth=0.5,
                        markeredgewidth=0.9,
                        alpha=0.85,
                        label=f"Final sources ({n_final})",
                    )
                    ax.hlines(
                        [median, lower, upper],
                        xmin=np.nanmin(x_data),
                        xmax=np.nanmax(x_data),
                        linestyles=(0, (5, 2)),
                        linewidth=1.2,
                        colors=get_plot_color("threshold_line"),
                        label="median / thresholds",
                    )
                    ax.set_xlabel("Reference Instrumental Magnitude [mag]")
                    ax.set_ylabel(
                        r"$\Delta$ Instrumental Magnitude (Science $-$ Reference) [mag]"
                    )
                    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)
                    ax.legend(loc="best", frameon=False, fontsize=8)
                    ax.set_title(
                        f"SFFT source matching: {n_input} input -> {n_final} final sources",
                        fontsize=10,
                    )
                    png_path = os.path.join(
                        out_dir, f"SFFT_Matching_{out_base}.{_plot_fmt}"
                    )
                    autophot_sci_axes(fig)
                    fig.savefig(
                        png_path,
                        bbox_inches="tight",
                        dpi=150,
                        facecolor=get_plot_color("figure_facecolor"),
                    )
                    plt.close(fig)
                except Exception as e:
                    log_warning(f"Failed to generate diagnostic plot: {e}")

            generate_plot()

        # --- Per-image SFFT quality summary ---
        _n_matched_final = (
            len(matched_sources) if isinstance(matched_sources, pd.DataFrame) else 0
        )
        _diff_finite_frac = float("nan")
        try:
            if FITS_DIFF and os.path.isfile(FITS_DIFF):
                with fits.open(FITS_DIFF, memmap=True) as _hdl:
                    _diff_data = np.asarray(_hdl[0].data)
                    _diff_finite_frac = float(
                        np.count_nonzero(np.isfinite(_diff_data))
                    ) / float(_diff_data.size)
        except Exception:
            pass
        log_info(
            f"SFFT per-image summary: matched_sources={_n_matched_final} | "
            f"kernel_hw={kernel_half_width} px | ForceConv={ForceConv} | "
            f"diff_finite_frac={_diff_finite_frac * 100:.1f}% | "
            f"invalid_input_frac={_frac_invalid_max * 100:.1f}%"
        )
        # A diff that is nearly all NaN is not a successful subtraction even
        # when some finite pixels remain.  The floor is derived from the
        # achievable coverage - after the output mask is re-imposed the diff
        # can be finite on at most 1 - _frac_output_invalid of the frame.
        if not np.isfinite(_diff_finite_frac):
            _diff_finite_frac = 0.0
        _fin_floor = _achievable_finite_floor(_frac_output_invalid)
        if _diff_finite_frac < _fin_floor:
            raise RuntimeError(
                f"Difference image is only {_diff_finite_frac * 100:.1f}% "
                f"finite (input-invalid floor {_fin_floor * 100:.1f}%); "
                "subtraction failed."
            )

    except Exception as e:
        exc_type, _, exc_tb = sys.exc_info()
        fname = (
            os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            if exc_tb
            else "unknown"
        )
        line = exc_tb.tb_lineno if exc_tb else -1
        logger.error(
            f"Fatal Error: {exc_type} in {fname} at line {line}: {e}",
            exc_info=True,
        )
        return None
    finally:
        # Clean up temporary synchronized-mask FITS files if they were created.
        _tmp_paths_to_clean = locals().get("_temp_paths_created", [])
        for _tmp_path in _tmp_paths_to_clean:
            try:
                if os.path.isfile(_tmp_path):
                    os.remove(_tmp_path)
                    log_info(f"Cleaned up temp file: {_tmp_path}")
            except Exception:
                pass
            _TEMP_FILES.discard(_tmp_path)

    log_info(f"Total elapsed: {time.time() - t0_total:.3f} s")
    return 1


if __name__ == "__main__":
    # Ensure the package parent dir is on sys.path when run as a script.
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _repo_root = os.path.abspath(os.path.join(_script_dir, "..", ".."))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    sys.exit(0 if run_sfft() else 1)
