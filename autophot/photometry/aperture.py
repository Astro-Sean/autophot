#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aperture photometry and aperture correction.

This module measures fluxes using circular apertures, estimates an
optimum-radius (curve-of-growth style) when requested, and computes
aperture-correction factors used to calibrate the photometry.
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import os
import logging
import warnings
import functools

# Safeguard: force BLAS/OpenMP to 1 thread before importing numpy (avoids exhausting
# process/thread limits when using multiprocessing on HPC; OpenBLAS often defaults to 128).
for _env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env] = "1"

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from multiprocessing import Pool, cpu_count
from scipy.interpolate import interp1d
from scipy.ndimage import label as _cc_label
from scipy.stats import mstats, median_abs_deviation

from astropy.stats import (
    biweight_midvariance,
    biweight_scale,
    sigma_clipped_stats,
    mad_std,
    biweight_location,
    sigma_clip,
)
from photutils.aperture import (
    AperturePhotometry,
    CircularAperture,
    CircularAnnulus,
    decode_aperture_flags,
)
from photutils.utils import calc_total_error
from photutils.profiles import CurveOfGrowth
from astropy.visualization import ImageNormalize, ZScaleInterval

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from ..core.functions import (
    log_step,
    log_exception,
    log_warning_from_exception,
    mag,
    set_size,
    fit_to_pagewidth,
    resolve_verbose_level,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Minimum source count to justify spawning worker processes: below this,
# worker startup + shared-state broadcast cost more than serial execution
# (on spawn platforms the image/masks are pickled once per worker).
NSOURCES = 50
MAX_WORKERS_DEFAULT = (
    16  # cap on default n_jobs to avoid exhausting HPC process/thread limits
)


def _resolve_positive_scalar(value, input_yaml, yaml_key, label, unit):
    """Resolve ``label`` from an explicit value or ``input_yaml[yaml_key]``.

    The value must be finite and > 0 in ``unit``; raises ``ValueError``
    otherwise.  Shared by the exposure-time and gain resolvers so their
    validation cannot drift apart.
    """
    if value is not None:
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {label} argument: {value!r}") from exc
        if np.isfinite(v) and v > 0:
            return v
        raise ValueError(f"{label} must be finite and > 0 {unit}, got {value!r}")
    raw = input_yaml.get(yaml_key)
    if raw is None:
        raise ValueError(
            f"{label} is required: pass it to measure(), or set "
            f"input_yaml[{yaml_key!r}] (normally set from the FITS header "
            "before running photometry)."
        )
    try:
        v = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"input_yaml[{yaml_key!r}] is not numeric: {raw!r}"
        ) from exc
    if not np.isfinite(v) or v <= 0:
        raise ValueError(
            f"input_yaml[{yaml_key!r}] must be finite and > 0 {unit}, got {raw!r}"
        )
    return v


def _positive_scalar_from_header(header, preferred_keys, fallback_keys, label, hint):
    """Return ``(value, key_used)`` for the first finite, >0 keyword found."""
    keys = []
    if preferred_keys is not None:
        for k in preferred_keys:
            if not k or k == "not_given_by_user":
                continue
            if k not in keys:
                keys.append(k)
    for alt in fallback_keys:
        if alt not in keys:
            keys.append(alt)
    for key in keys:
        if key not in header:
            continue
        raw = header[key]
        if raw is None or (isinstance(raw, str) and not str(raw).strip()):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(val) and val > 0:
            return val, key
    raise ValueError(
        f"No valid {label} in FITS header; tried keys {keys[:12]!r}. {hint}"
    )


def resolve_exposure_time_seconds(exposure_time, input_yaml: dict) -> float:
    """
    Return a valid exposure time in seconds.

    Parameters
    ----------
    exposure_time : float or None
        If not ``None``, this value is used (must be finite and > 0).
    input_yaml : dict
        Must contain ``exposure_time`` when *exposure_time* is ``None`` - normally
        set from the FITS header in ``main`` before any photometry.

    Raises
    ------
    ValueError
        If no finite exposure > 0 s is available.
    """
    return _resolve_positive_scalar(
        exposure_time, input_yaml, "exposure_time", "exposure_time", "s"
    )


def exposure_seconds_from_header(header, preferred_keys=None):
    """
    Read a positive, finite exposure time in seconds from a FITS ``header``.

    Parameters
    ----------
    header : mapping
        FITS header (supports ``in`` / ``__getitem__``).
    preferred_keys : sequence of str, optional
        Tried first in order (e.g. telescope.yml ``exptime`` mapping), then
        standard alternates.

    Returns
    -------
    (exposure_time, key_used) : (float, str)

    Raises
    ------
    ValueError
        If no usable exposure keyword is found.
    """
    return _positive_scalar_from_header(
        header,
        preferred_keys,
        (
            "EXPTIME",
            "EXPOSURE",
            "TEXP",
            "EXPTIME0",
            "TEXPTIME",
            "INTTIME",
            "EXPTIM",
            "ESO DET TELE INT",
        ),
        "exposure time",
        "Add EXPTIME or EXPOSURE (seconds).",
    )


def resolve_gain_e_per_adu(gain, input_yaml: dict) -> float:
    """
    Return a valid detector gain in electrons per ADU.

    Parameters
    ----------
    gain : float or None
        If not ``None``, this value is used (must be finite and > 0).
    input_yaml : dict
        Must contain ``gain`` when *gain* is ``None`` - normally set from the
        FITS header in ``main`` before any photometry.

    Raises
    ------
    ValueError
        If no finite gain > 0 e-/ADU is available.
    """
    return _resolve_positive_scalar(
        gain, input_yaml, "gain", "gain", "e-/ADU"
    )


def gain_e_per_adu_from_header(header, preferred_keys=None):
    """
    Read a positive, finite gain (e-/ADU) from a FITS ``header``.

    Parameters
    ----------
    header : mapping
        FITS header (supports ``in`` / ``__getitem__``).
    preferred_keys : sequence of str, optional
        Tried first in order (e.g. telescope.yml ``gain`` mapping), then
        standard alternates.

    Returns
    -------
    (gain, key_used) : (float, str)

    Raises
    ------
    ValueError
        If no usable gain keyword is found.
    """
    # Pan-STARRS / PS1 hierarchy cards (see
    # scripts/fix_panstarrs_headers.py).
    return _positive_scalar_from_header(
        header,
        preferred_keys,
        (
            "GAIN",
            "gain",
            "EGAIN",
            "CONADU",
            "CELL.GAIN",
            "DET.GAIN",
        ),
        "detector gain (e-/ADU)",
        "Add GAIN or the instrument-specific keyword.",
    )


def _scale_from_radius(radius_fwhm, fwhm, min_scale=7, pad=0.0):
    """Cutout scale (half-size) for a radius given in FWHM units.

    Centralised so every return path in ``measure_optimum_radius`` derives
    the scale from the radius actually being returned, instead of reusing
    a value computed once from the fallback radius.
    """
    return max(min_scale, int(np.ceil((radius_fwhm + pad) * fwhm))) + 0.5


def _resolve_n_jobs(n_jobs, half_cpus=False):
    """Resolve and cap worker count for multiprocessing (safeguards HPC process/thread limits).

    ``n_jobs is None`` defaults to 1 (serial).  The result is capped by
    ``MAX_WORKERS_DEFAULT`` (halved when ``half_cpus`` is set) and by the
    number of cores actually available to this process - under cgroup
    CPU limits (containers, Slurm allocations) ``sched_getaffinity``
    reports the allowed set rather than the machine total.
    """
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        try:
            n_cpu = cpu_count()
        except NotImplementedError:
            n_cpu = 1
    cap = MAX_WORKERS_DEFAULT // 2 if half_cpus else MAX_WORKERS_DEFAULT
    cap = max(1, min(cap, n_cpu))
    if n_jobs is None:
        return 1
    return min(cap, max(1, int(n_jobs)))


def _scoped_quiet(fn):
    """Suppress noisy warnings/options for the duration of ``fn`` only.

    ``warnings.filterwarnings`` and ``pd.options`` mutate *process-global*
    state; calling them at the top of a long-running method would silence
    RuntimeWarnings for every later caller in the process.  The context
    managers here restore the previous state on exit.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings(), pd.option_context(
            "mode.chained_assignment", None
        ):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            return fn(*args, **kwargs)

    return wrapper


# ===========================================================================
# Module-level worker functions  (MUST be at module scope for pickle)
# ===========================================================================

# Shared per-worker state: the full image, error map, phot table, masks, and
# all aperture/annulus masks are broadcast ONCE via Pool(initializer=...)
# instead of being pickled into every per-source task.
_AP_CTX: dict = {}

# Per-image ledger recording files whose empirical noise factor exceeded
# the warning threshold; the driver reads it once per run and reports a
# single aggregated warning instead of one line per image.
NOISE_FACTOR_LEDGER_NAME = ".empirical_noise_factor.csv"


def _measure_init_shared(
    aperture_masks, annulus_masks, image_e, error, read_noise_sq,
    inv_exposure_time, area, phot, gain, enforce_nonnegative_local_bkg,
    verbose, defects_mask,
):
    _AP_CTX.update(
        aperture_masks=aperture_masks,
        annulus_masks=annulus_masks,
        image_e=image_e,
        error=error,
        read_noise_sq=read_noise_sq,
        inv_exposure_time=inv_exposure_time,
        area=area,
        phot=phot,
        gain=gain,
        enforce_nonnegative_local_bkg=enforce_nonnegative_local_bkg,
        verbose=verbose,
        defects_mask=defects_mask,
    )


def _measure_worker_shared(i):
    """Pool entry point: only the source index is pickled per task."""
    c = _AP_CTX
    return _measure_worker(
        (
            i,
            c["aperture_masks"],
            c["annulus_masks"],
            c["image_e"],
            c["error"],
            c["read_noise_sq"],
            c["inv_exposure_time"],
            c["area"],
            c["phot"],
            c["gain"],
            c["enforce_nonnegative_local_bkg"],
            c["verbose"],
            c["defects_mask"],
        )
    )


def _optimum_radius_init_shared(
    fwhm, radii, image, error, norm_factor, stability_threshold,
    use_moffat_cog, moffat_beta, mask,
):
    _AP_CTX.update(
        opt_fwhm=fwhm,
        opt_radii=radii,
        opt_image=image,
        opt_error=error,
        opt_norm_factor=norm_factor,
        opt_stability_threshold=stability_threshold,
        opt_use_moffat_cog=use_moffat_cog,
        opt_moffat_beta=moffat_beta,
        opt_mask=mask,
    )


def _optimum_radius_worker_shared(args):
    """Pool entry point: only (idx, x_pix, y_pix) is pickled per task."""
    idx, x_pix, y_pix = args
    c = _AP_CTX
    return _optimum_radius_worker(
        (
            idx,
            x_pix,
            y_pix,
            c["opt_fwhm"],
            c["opt_radii"],
            c["opt_image"],
            c["opt_error"],
            c["opt_norm_factor"],
            c["opt_stability_threshold"],
            c["opt_use_moffat_cog"],
            c["opt_moffat_beta"],
            c["opt_mask"],
        )
    )


def _measure_worker(args):
    """
    Perform aperture photometry for a single source.

    Parameters
    ----------
    args : tuple
        (i, aperture_masks, annulus_masks, image_e, error,
         read_noise_sq, inv_exposure_time, area, phot, gain,
         enforce_nonnegative_local_bkg, verbose, defects_mask)

    Returns
    -------
    dict  - result keyed by 'idx'; contains 'fail_reason' on failure.
    """
    (
        i,
        aperture_masks,
        annulus_masks,
        image_e,
        error,
        read_noise_sq,
        inv_exposure_time,
        area,
        phot,
        gain,
        enforce_nonnegative_local_bkg,
        verbose,
        defects_mask,
    ) = args

    try:
        ap_mask = aperture_masks[i]
        an_mask = annulus_masks[i]

        # The mask weight arrays are invariant across the image/defect/error
        # lookups below; computing them once avoids rebuilding (and
        # re-multiplying) them on every call.
        ap_w = np.asarray(ap_mask.data, dtype=float) > 0
        an_w = np.asarray(an_mask.data, dtype=float) > 0

        def _finite_mask_values(mask_obj, mask_w, img2d):
            """
            Return pixel values under an ApertureMask, excluding padded bounding-box
            zeros introduced by mask multiplication.
            """
            try:
                cut = mask_obj.multiply(img2d)
                vals = np.asarray(cut, dtype=float)[mask_w]
                return vals
            except Exception as exc:
                # Fallback to photutils helper (may include bbox-padding zeros).
                logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                    "ApertureMask.multiply failed; using get_values: %s", exc
                )
                return mask_obj.get_values(img2d)

        ap_pix = _finite_mask_values(ap_mask, ap_w, image_e)
        bkg_pix = _finite_mask_values(an_mask, an_w, image_e)

        # Apply hardware defects mask (trails, streaks, saturation, NaN)
        # so bad pixels are excluded from aperture flux and annulus background.
        ap_mask_vals = None
        if defects_mask is not None:
            ap_mask_vals = _finite_mask_values(ap_mask, ap_w, defects_mask)
            bkg_mask_vals = _finite_mask_values(an_mask, an_w, defects_mask)
            if len(ap_mask_vals) == len(ap_pix):
                ap_pix = np.where(ap_mask_vals > 0, np.nan, ap_pix)
            else:
                # Length mismatch means the get_values fallback path ran
                # for one frame but not the other; without a log bad
                # pixels would silently enter the aperture sum.
                logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                    "Source %d: defects-mask/aperture length mismatch (%d vs %d); "
                    "defects mask not applied to the aperture.",
                    i, len(ap_mask_vals), len(ap_pix),
                )
            if len(bkg_mask_vals) == len(bkg_pix):
                bkg_pix = np.where(bkg_mask_vals > 0, np.nan, bkg_pix)
            else:
                logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                    "Source %d: defects-mask/annulus length mismatch (%d vs %d); "
                    "defects mask not applied to the annulus.",
                    i, len(bkg_mask_vals), len(bkg_pix),
                )

        # Optional per-pixel uncertainty (e.g. from Background2D / calc_total_error).
        ap_err_pix = None
        if error is not None:
            ap_err_pix = _finite_mask_values(ap_mask, ap_w, error)
            if ap_mask_vals is not None and len(ap_mask_vals) == len(ap_err_pix):
                ap_err_pix = np.where(ap_mask_vals > 0, np.nan, ap_err_pix)

        # Remove NaNs/infs. Do NOT discard exact zeros here: difference images
        # and locally background-subtracted stamps can legitimately contain 0-valued
        # pixels. However, if the aperture is dominated by exact zeros, it's likely
        # SWarp padding rather than real data.

        # STRICT CHECK: Aperture must have NO NaNs (measurement region must be clean)
        ap_has_nan = not np.all(np.isfinite(ap_pix))
        if ap_has_nan:
            return {"idx": i, "fail_reason": "aperture_has_nan"}

        # Check for SWarp-padded zero regions in the aperture.  Resampling
        # pads uncovered image area with one contiguous exact-zero block;
        # genuine zero-flux pixels on a background-subtracted or
        # difference image are scattered and isolated.  Rejecting on the
        # largest *connected* zero region keeps real sources whose
        # aperture merely contains many true zeros (previously a flat
        # >50% zero fraction dropped them indistinguishably from
        # padding).
        ap_zero2d = np.zeros(ap_w.shape, dtype=bool)
        ap_zero2d[ap_w] = ap_pix == 0.0
        if np.any(ap_zero2d):
            z_lab, _ = _cc_label(ap_zero2d)
            largest_zero_block = (
                int(np.max(np.bincount(z_lab.ravel())[1:]))
                if z_lab.max() > 0
                else 0
            )
            if largest_zero_block > 0.5 * ap_pix.size:
                return {"idx": i, "fail_reason": "aperture_swarp_padding"}

        # TOLERANT CHECK: Annulus can have some NaNs, but needs minimum valid pixels
        # Also filter exact-zero pixels: SWarp pads uncovered regions with 0.0
        # (not NaN), and these produce zero-variance backgrounds (bkg_invalid).
        # On science images with real sky background, exact 0.0 ADU is unphysical;
        # on difference images the sky is already subtracted to ~0 but has noise,
        # so zero-variance zeros are still SWarp padding, not real pixels.
        n_annulus_total = bkg_pix.size  # before NaN/zero filtering
        bkg_pix = bkg_pix[np.isfinite(bkg_pix)]
        bkg_pix = bkg_pix[bkg_pix != 0.0]
        # Require at least 50% of *annulus* pixels to be valid for background
        # estimation, with an absolute floor of 10 pixels (a heavily clipped
        # edge annulus could otherwise pass with a handful of pixels).
        # NOTE: the denominator must be the annulus pixel count, not the
        # aperture count -- the annulus is typically ~4-6x larger, so using
        # len(ap_pix) here would accept sites with only ~10% valid annulus.
        annulus_valid_fraction = 0.5
        if bkg_pix.size < max(10.0, annulus_valid_fraction * n_annulus_total):
            return {"idx": i, "fail_reason": "annulus_too_many_nans"}

        if ap_pix.size == 0:
            return {"idx": i, "fail_reason": "empty_aperture"}

        # Sigma-clip the annulus before the median/MAD: a bright neighbour
        # or cosmic-ray cluster in a thin annulus can still bias a plain
        # median.  The clip is deliberately mild (4 sigma) so real sky
        # structure is retained; it runs AFTER the minimum-valid-pixel
        # check so that floor counts the uncut sample.
        _bkg_clipped = sigma_clip(
            bkg_pix, sigma=4.0, maxiters=3, masked=False
        )
        if _bkg_clipped.size >= 10:
            bkg_pix = _bkg_clipped

        # Median background with MAD scatter: resistant to outliers, handles negatives cleanly.
        bkg_value = np.median(bkg_pix)
        bkg_value_used = (
            max(float(bkg_value), 0.0)
            if bool(enforce_nonnegative_local_bkg)
            else float(bkg_value)
        )
        local_bkg_floored = bool(
            bool(enforce_nonnegative_local_bkg) and np.isfinite(bkg_value) and bkg_value < 0
        )
        empirical_std = 1.4826 * np.median(np.abs(bkg_pix - bkg_value))

        # On heavily quantized data (integer ADU, low bit depth) the MAD
        # collapses to zero even though real scatter exists.  biweight_scale
        # is MAD-normalized internally, so it collapses too - the annulus
        # is already 4-sigma-clipped above, so a plain std is the
        # quantization-resistant scale here.
        if empirical_std <= 0 or not np.isfinite(empirical_std):
            _std = float(np.std(bkg_pix))
            if np.isfinite(_std) and _std > 0:
                empirical_std = _std

        if empirical_std <= 0 or not np.isfinite(empirical_std):
            return {"idx": i, "fail_reason": "bkg_invalid"}

        row = phot.iloc[i]
        raw_aperture_sum = row.aperture_sum
        if not np.isfinite(raw_aperture_sum):
            return {"idx": i, "fail_reason": "aperture_sum_invalid"}

        # IMPORTANT: `AperturePhotometry` (used upstream) integrates
        # flux with an exact aperture model by default (fractional edge pixels).
        # The background subtraction must therefore use the same *geometric*
        # area (pi*r^2), not the integer pixel count from a "center" mask.
        # Using mask-summed area here can under-subtract background and inflate
        # fluxes (and breaks "quiet site" selection for injections).
        effective_area = float(area)
        aperture_bkg = bkg_value_used * effective_area
        aperture_sum = raw_aperture_sum - aperture_bkg

        # Peak pixel within the aperture: use the raw (unweighted) pixel
        # values covered by the mask.  mask.multiply() returns weight*value,
        # so a brightest pixel landing on a fractional-weight edge pixel of
        # an "exact" aperture would be biased low; cutout()+w>0 selects the
        # raw values instead.  (ap_pix is already guaranteed all-finite and
        # defect-free by the checks above.)
        try:
            _ap_raw = np.asarray(ap_mask.cutout(image_e), dtype=float)[
                np.asarray(ap_mask.data, dtype=float) > 0
            ]
            raw_max = float(np.nanmax(_ap_raw)) if _ap_raw.size else np.nan
            if not np.isfinite(raw_max):
                raw_max = np.max(ap_pix)
        except Exception:
            raw_max = np.max(ap_pix)
        max_val = raw_max - bkg_value_used

        # Variance model: prefer fully propagated per-pixel uncertainties
        # when available; otherwise fall back to a simple Poisson+sky+read-noise
        # approximation based on the empirical background standard deviation.
        sqrt_var = np.nan
        # Preferred path: photutils' aperture_sum_err, which uses the same
        # fractional-pixel (exact) aperture geometry as raw_aperture_sum.
        # The center-mask error sum below drops edge pixels entirely and
        # undercounts the aperture noise by ~perimeter/area.
        if error is not None and "aperture_sum_err" in phot.columns:
            _ase = row.get("aperture_sum_err", np.nan)
            if np.isfinite(_ase) and _ase > 0:
                sqrt_var = float(_ase)
                # Cross-check against the center-mask per-pixel sum.  If
                # the error map had NaN holes inside the exact-aperture
                # footprint, photutils treats them as zero contribution
                # and aperture_sum_err underestimates by a large factor.
                # The center-mask sum drops fractional edge pixels, so it
                # should be SMALLER than _ase; flag only a >3x excess.
                if ap_err_pix is not None:
                    _chk = ap_err_pix[np.isfinite(ap_err_pix)]
                    if _chk.size:
                        _alt = float(
                            np.sqrt(np.nansum(_chk.astype(float) ** 2))
                        )
                        if np.isfinite(_alt) and _alt > 3.0 * sqrt_var:
                            sqrt_var = _alt
        if not np.isfinite(sqrt_var) and ap_err_pix is not None:
            # error array is in electrons; propagate by summing variances.
            # Use only finite values to avoid contamination from bad pixels
            ap_err_finite = ap_err_pix[np.isfinite(ap_err_pix)]
            if len(ap_err_finite) > 0:
                var_from_error = np.nansum(ap_err_finite.astype(float) ** 2)
                if var_from_error > 0 and np.isfinite(var_from_error):
                    sqrt_var = np.sqrt(var_from_error)

        if not np.isfinite(sqrt_var):
            # Fallback variance: |source| + area * sigma_sky^2
            # empirical_std is the MAD-based per-pixel scatter from the
            # annulus, which already includes read noise, so read_noise_sq
            # is used only as a FLOOR -- an unusually quiet or sparse
            # annulus should never imply less noise than read noise alone.
            # Do NOT add it on top; that would double-count.
            source_flux = max(aperture_sum, 0.0)
            sky_var = max(empirical_std**2, read_noise_sq)
            total_var = source_flux + effective_area * sky_var
            if total_var > 0 and np.isfinite(total_var):
                sqrt_var = np.sqrt(total_var)

        # Annulus-estimator noise: the subtracted bkg_used * effective_area
        # carries SE(bkg)^2 * area^2 variance (the DAOPHOT A^2/N_ann term).
        # aperture_sum_err covers only pixel noise INSIDE the aperture, so
        # without this term flux_AP_err is underestimated by ~25-40% for
        # typical annulus/aperture area ratios (and more for sparse annuli).
        # SE(median) ~ 1.2533 * sigma / sqrt(N_ann), N_ann = clipped pixels
        # actually used for the median.
        if np.isfinite(sqrt_var) and bkg_pix.size > 0:
            _bkg_se = 1.2533 * empirical_std / np.sqrt(bkg_pix.size)
            _ann_noise = abs(_bkg_se * effective_area)
            if np.isfinite(_ann_noise) and _ann_noise > 0:
                sqrt_var = float(np.hypot(sqrt_var, _ann_noise))

        if np.isfinite(sqrt_var) and sqrt_var > 0:
            snr = aperture_sum / sqrt_var
        else:
            # nan means "unmeasured" (variance unavailable), matching the
            # convention of failed workers whose SNR stays nan; a 0.0 would
            # claim a measured zero signal.
            sqrt_var = np.nan
            snr = np.nan

        # Aperture sum is integrated over the exposure in image_e units (e- in frame);
        # flux is the rate in e-/s for use with mag() and PSF outputs (also e-/s).
        # Aperture-only flux (for total light include aperture correction).
        flux_ap = aperture_sum * inv_exposure_time

        try:
            mag_val = mag(flux_ap)
        except Exception:
            mag_val = np.nan

        # Magnitude uncertainty: use the standard linear approximation
        # (2.5/ln(10)) * (flux_err/flux) = 1.0857/SNR, consistent with PSF
        # photometry (psf.py) and _compute_delta_mag (zeropoint.py).
        # The old snr_err(snr) = 2.5*log10(1 + 1/SNR) is the exact lower
        # error bar and is always smaller than the linear approx, causing
        # AP magnitude errors to be systematically underestimated relative
        # to PSF at the same SNR (15% bias at SNR=5, 25% at SNR=3).
        mag_err_val = np.nan
        try:
            if (
                np.isfinite(flux_ap)
                and flux_ap > 0
                and np.isfinite(snr)
                and snr > 0
            ):
                mag_err_val = (2.5 / np.log(10.0)) / snr
        except Exception:
            mag_err_val = np.nan

        # maxPixel_err is the uncertainty of a SINGLE pixel (the brightest
        # pixel in the aperture), not the aperture sum.  The variance of a
        # single pixel is source_e + sky_e + read^2 ~ |max_val| + std^2
        # (max_val = raw_max - bkg is the sky-subtracted peak; empirical_std^2
        # already contains sky+read noise).  Using |raw_max| here would
        # double-count the sky term (raw_max ~ source + sky).
        # Do NOT scale sky by aperture area (that would overestimate by
        # sqrt(area) and bias the m_peak_err weights in FWHM fitting).
        # clip(max_val, 0), not abs(): a negative sky-subtracted peak has no
        # source photons, matching the calc_total_error Poisson convention.
        max_flux_err = np.sqrt(np.clip(max_val, 0, None) + empirical_std**2) * inv_exposure_time

        return {
            "idx": i,
            "maxPixel": max_val * inv_exposure_time,
            "maxPixel_err": max_flux_err,
            "area": effective_area,
            # photutils aperture flags (no_overlap/partial_overlap) mark
            # edge sources whose geometric area the flux sum cannot cover.
            "ap_flags": int(row.get("flags", 0) or 0),
            "counts_AP": aperture_sum,
            "flux_AP": flux_ap,
            "flux_AP_err": (
                sqrt_var * inv_exposure_time if np.isfinite(sqrt_var) else np.nan
            ),
            "sky_bkg_total": aperture_bkg,
            "sky_bkg_total_flux": aperture_bkg * inv_exposure_time,
            "noiseSky": empirical_std * inv_exposure_time,
            "threshold": max_val / empirical_std,
            "SNR": snr,
            "bkg_std_method": "MAD",
            "local_bkg_raw": float(bkg_value),
            "local_bkg_used": float(bkg_value_used),
            "local_bkg_floored": local_bkg_floored,
            "mag": mag_val,
            "mag_err": mag_err_val,
        }

    except Exception as exc:
        if verbose >= 2:
            logging.getLogger(__name__.rsplit(".", 1)[-1]).error(
                f"Error processing source {i}: {exc}", exc_info=True
            )
        return {"idx": i, "fail_reason": str(exc)}


def _empirical_noise_factor(
    image_e,
    error,
    radius,
    annulus_inner,
    annulus_outer,
    defects_mask=None,
    source_xy=None,
    n_trials=500,
    seed=0,
):
    """Ratio of measured to predicted scatter in empty-sky apertures.

    Resampling (alignment, SWarp) correlates the noise of neighbouring
    pixels, so summing the per-pixel variance under-counts the noise of
    an aperture sum; unresolved faint sources add further scatter.  Both
    effects are measured directly here: apertures are placed at random
    sky positions (away from detected sources and defect pixels), each
    sum is corrected by the local annulus median exactly as the science
    apertures are, and the robust scatter of the residuals is compared
    to the predicted error (pixel variance plus the annulus-median
    term).  The factor is floored at 1 -- the test can only inflate the
    reported errors, never shrink them.

    The residuals are standardised by their own predicted error before
    the scatter is measured, so the factor stays unbiased when the noise
    varies across the frame (e.g. a coadd depth map); on a uniform-noise
    image it reduces to scatter/median(pred) as before.
    """
    if error is None:
        return 1.0, 0
    rng = np.random.default_rng(seed)
    ny, nx = image_e.shape
    margin = int(np.ceil(annulus_outer)) + 2
    if nx <= 2 * margin or ny <= 2 * margin:
        return 1.0, 0
    xs = rng.uniform(margin, nx - margin, 4 * int(n_trials))
    ys = rng.uniform(margin, ny - margin, 4 * int(n_trials))
    if source_xy is not None and len(source_xy):
        from scipy.spatial import cKDTree

        tree = cKDTree(np.asarray(source_xy, dtype=float))
        d, _ = tree.query(np.c_[xs, ys])
        keep = d > annulus_outer
        xs, ys = xs[keep], ys[keep]
    positions = np.c_[xs, ys]
    if len(positions) == 0:
        return 1.0, 0

    # A test aperture touching a bad pixel (even a fractional edge
    # overlap) is rejected, as is any annulus that is mostly bad.  A
    # single photometry pass does the rejection bookkeeping (aperture
    # flags mark masked/non-finite overlap) and returns both the sum and
    # the propagated error; the error path uses weight-squared
    # propagation, the same convention aperture_sum_err uses upstream.
    bad = ~np.isfinite(image_e) | ~np.isfinite(error)
    if defects_mask is not None:
        bad = bad | np.asarray(defects_mask, dtype=bool)
    apertures = CircularAperture(positions, r=radius)
    phot = AperturePhotometry(
        image_e, apertures, error=error, mask=bad, method="exact"
    ).to_table()
    flags = np.asarray(phot["flags"], dtype=int)
    idx = np.nonzero((flags & 24) == 0)[0][: int(n_trials)]
    positions = positions[idx]
    sums = np.asarray(phot["flux"], dtype=float)[idx]
    pix_err = np.asarray(phot["flux_err"], dtype=float)[idx]
    if len(positions) < 50:
        return 1.0, int(len(positions))

    # Gather each aperture's annulus pixels in one vectorised step.
    # photutils' "center" convention includes a pixel centre when
    # r_in <= d < r_out, measured from the exact (fractional) position.
    r_out_i = int(np.ceil(annulus_outer))
    rel = np.arange(-r_out_i, r_out_i + 1)
    fx = positions[:, 0] - np.floor(positions[:, 0])
    fy = positions[:, 1] - np.floor(positions[:, 1])
    dx = rel[None, :] - fx[:, None]
    dy = rel[None, :] - fy[:, None]
    dist2 = dx[:, :, None] ** 2 + dy[:, None, :] ** 2
    in_ann = (dist2 >= annulus_inner**2) & (dist2 < annulus_outer**2)
    xi = (np.floor(positions[:, 0])[:, None] + rel[None, :]).astype(np.intp)
    yi = (np.floor(positions[:, 1])[:, None] + rel[None, :]).astype(np.intp)
    masked_image = np.where(bad, np.nan, image_e)
    ann_vals = np.where(
        in_ann, masked_image[yi[:, None, :], xi[:, :, None]], np.nan
    ).reshape(len(positions), -1)

    area = np.pi * radius**2
    resid = np.full(len(positions), np.nan)
    pred = np.full(len(positions), np.nan)
    for i in range(len(positions)):
        vals = ann_vals[i]
        # Same sky convention as the worker: drop exact zeros (SWarp
        # padding), then take the median.  No sigma-clip is needed here:
        # the median/MAD are already robust to contaminated pixels, and
        # outlier apertures are clipped at the residual stage below.
        vals = vals[np.isfinite(vals) & (vals != 0.0)]
        if vals.size < 10:
            continue
        med = float(np.median(vals))
        std = 1.4826 * np.median(np.abs(vals - med))
        if not np.isfinite(std) or std <= 0:
            std = float(np.std(vals))
        if not np.isfinite(std) or std <= 0:
            continue
        resid[i] = sums[i] - med * area
        se = 1.2533 * std / np.sqrt(vals.size)
        pred[i] = np.hypot(float(pix_err[i]), se * area)
    ok = np.isfinite(resid) & np.isfinite(pred) & (pred > 0)
    n_used = int(np.count_nonzero(ok))
    if n_used < 50:
        return 1.0, n_used
    z = resid[ok] / pred[ok]
    # A test aperture can still catch an undetected faint source; clip
    # the standardised sample so the factor tracks noise, not confusion
    # outliers.
    clipped = sigma_clip(z, sigma=4.0, maxiters=3, masked=False)
    if clipped.size >= 20:
        z = clipped
    measured = 1.4826 * np.median(np.abs(z - np.median(z)))
    if not np.isfinite(measured) or measured <= 0:
        return 1.0, n_used
    return float(max(measured, 1.0)), n_used


def _aperture_noise_curve(
    image_e,
    radii_px,
    fwhm,
    annulus_gap_fwhm=0.75,
    annulus_width_fwhm=2.0,
    defects_mask=None,
    source_xy=None,
    n_trials=200,
    min_valid=40,
    seed=0,
):
    """Empirical measurement noise of an aperture flux vs radius (e-).

    Places empty apertures at random sky positions (away from detected
    sources and defect pixels) and measures the robust scatter of the
    annulus-median-corrected aperture sum at each radius in ``radii_px``.
    The correction replicates the ``measure()`` convention: the same
    gap/width annulus radii, "exact" aperture weights, drop of non-finite
    and exact-zero (SWarp padding) annulus pixels, the >=50% valid-annulus
    floor, and the mild 4-sigma clip before the median.  The returned
    scatter therefore includes pixel noise, annulus-median noise,
    resampling correlation and residual sky structure - everything the
    delivered aperture flux is subject to except the source Poisson term.

    Returns
    -------
    sigma : (len(radii_px),) array
        Robust (sigma-clipped MAD) scatter of blank-aperture residuals,
        in the same units as ``image_e``.  NaN where the valid-position
        count fell below ``min_valid``.
    n_ok : (len(radii_px),) int array
        Number of valid blank apertures used at each radius.
    """
    radii_px = np.asarray(radii_px, dtype=float)
    sigma = np.full(radii_px.size, np.nan)
    n_ok = np.zeros(radii_px.size, dtype=int)
    ny, nx = image_e.shape

    # Per-radius annulus radii, matching Aperture.measure().
    ann_in = np.ceil(radii_px + annulus_gap_fwhm * fwhm)
    ann_out = np.ceil(ann_in + annulus_width_fwhm * fwhm)
    ann_out_max = float(np.nanmax(ann_out))
    margin = int(np.ceil(ann_out_max)) + 2
    if nx <= 2 * margin or ny <= 2 * margin:
        return sigma, n_ok

    rng = np.random.default_rng(seed)
    xs = rng.uniform(margin, nx - margin, 4 * int(n_trials))
    ys = rng.uniform(margin, ny - margin, 4 * int(n_trials))
    if source_xy is not None and len(source_xy):
        from scipy.spatial import cKDTree

        tree = cKDTree(np.asarray(source_xy, dtype=float))
        d, _ = tree.query(np.c_[xs, ys])
        keep = d > ann_out_max
        xs, ys = xs[keep], ys[keep]
    positions = np.c_[xs, ys]
    # Cap the working set: flag/annulus rejection removes some positions,
    # and extra trials beyond ~1.5x the target add runtime, not accuracy.
    positions = positions[: int(1.5 * n_trials)]
    if len(positions) < min_valid:
        return sigma, n_ok

    bad = ~np.isfinite(image_e)
    if defects_mask is not None:
        bad = bad | np.asarray(defects_mask, dtype=bool)
    masked_image = np.where(bad, np.nan, image_e)

    fx = positions[:, 0] - np.floor(positions[:, 0])
    fy = positions[:, 1] - np.floor(positions[:, 1])
    xi0 = np.floor(positions[:, 0]).astype(np.intp)
    yi0 = np.floor(positions[:, 1]).astype(np.intp)

    for ir in range(radii_px.size):
        r = float(radii_px[ir])
        if not np.isfinite(r) or r <= 0:
            continue
        apertures = CircularAperture(positions, r=r)
        phot = AperturePhotometry(
            image_e, apertures, mask=bad, method="exact"
        ).to_table()
        flags = np.asarray(phot["flags"], dtype=int)
        sums = np.asarray(phot["flux"], dtype=float)
        # Same bit test as _empirical_noise_factor: reject apertures
        # overlapping masked or non-finite pixels.
        ap_ok = (flags & 24) == 0

        r_in, r_out = float(ann_in[ir]), float(ann_out[ir])
        rel = np.arange(-int(np.ceil(r_out)), int(np.ceil(r_out)) + 1)
        dx = rel[None, :] - fx[:, None]
        dy = rel[None, :] - fy[:, None]
        dist2 = dx[:, :, None] ** 2 + dy[:, None, :] ** 2
        in_ann = (dist2 >= r_in**2) & (dist2 < r_out**2)
        xi = xi0[:, None] + rel[None, :]
        yi = yi0[:, None] + rel[None, :]
        ann_vals = np.where(
            in_ann, masked_image[yi[:, None, :], xi[:, :, None]], np.nan
        ).reshape(len(positions), -1)
        n_ann = np.count_nonzero(in_ann, axis=(1, 2))

        area = np.pi * r * r
        resid = np.full(len(positions), np.nan)
        for i in range(len(positions)):
            if not ap_ok[i]:
                continue
            vals = ann_vals[i]
            vals = vals[np.isfinite(vals) & (vals != 0.0)]
            if vals.size < max(10.0, 0.5 * n_ann[i]):
                continue
            clipped_bkg = sigma_clip(
                vals, sigma=4.0, maxiters=3, masked=False
            )
            if clipped_bkg.size >= 10:
                vals = clipped_bkg
            resid[i] = sums[i] - float(np.median(vals)) * area

        ok = np.isfinite(resid)
        n_ok[ir] = int(np.count_nonzero(ok))
        if n_ok[ir] < min_valid:
            continue
        z = resid[ok]
        # Undetected faint sources inflate some residuals; clip so the
        # scatter tracks noise, not confusion outliers.
        clipped = sigma_clip(z, sigma=4.0, maxiters=3, masked=False)
        if clipped.size >= 20:
            z = clipped
        s = 1.4826 * np.median(np.abs(z - np.median(z)))
        if np.isfinite(s) and s > 0:
            sigma[ir] = s

    return sigma, n_ok


def _snr_optimal_radius_pix(
    image_e,
    gain,
    fine_r,
    fine_profile,
    radii,
    fwhm,
    defects_mask,
    source_xy,
    background_rms,
    annulus_gap_fwhm,
    annulus_width_fwhm,
    min_ee_frac,
    min_radius_fwhm,
    n_trials,
    min_valid,
    reference_flux_e,
    ee_frac_ref,
    seed,
    logger,
):
    """S/N-optimal aperture radius in pixels (np.nan when unavailable).

    Maximises the expected S/N of a sky-limited point source,
    E(r)/sigma(r), on the smoothed median curve of growth.  sigma(r) is
    the empirical blank-aperture noise curve from
    ``_aperture_noise_curve`` (captures resampling correlation and
    residual sky structure); when it cannot be measured an analytic
    annulus-noise model built on the median ``background_rms`` is used
    instead.  ``reference_flux_e`` (electrons) optionally adds the source
    Poisson term E(r)*F to the variance for brighter-target optimisation.

    The argmax is floored at the radius enclosing ``min_ee_frac`` of the
    flux and at ``min_radius_fwhm * fwhm`` so the delivered radius stays
    consistent with the undersampled floor applied in ``measure()``.
    """
    try:
        fine_r = np.asarray(fine_r, dtype=float)
        fine_profile = np.asarray(fine_profile, dtype=float)
        ok = (
            np.isfinite(fine_r)
            & np.isfinite(fine_profile)
            & (fine_r > 0)
        )
        if np.count_nonzero(ok) < 5:
            return np.nan
        fr = fine_r[ok]
        fp = np.clip(fine_profile[ok], 0.0, 1.0)

        # ---- Noise model: empirical blank apertures, analytic fallback ----
        sigma_fine = None
        noise_src = None
        n_blank_lo = n_blank_hi = 0
        try:
            sig_r, n_blank = _aperture_noise_curve(
                image_e,
                radii,
                fwhm,
                annulus_gap_fwhm=annulus_gap_fwhm,
                annulus_width_fwhm=annulus_width_fwhm,
                defects_mask=defects_mask,
                source_xy=source_xy,
                n_trials=n_trials,
                min_valid=min_valid,
                seed=seed,
            )
            okb = np.isfinite(sig_r) & (sig_r > 0) & (n_blank >= min_valid)
            if np.count_nonzero(okb) >= max(5, int(0.5 * len(sig_r))):
                sigma_fine = np.interp(fr, np.asarray(radii)[okb], sig_r[okb])
                noise_src = "blank-aperture"
                n_blank_lo = int(np.min(n_blank[okb]))
                n_blank_hi = int(np.max(n_blank[okb]))
            else:
                logger.warning(
                    "Blank-aperture noise curve under-populated (%d/%d "
                    "radii with >=%d valid apertures); trying analytic "
                    "noise model.",
                    int(np.count_nonzero(okb)),
                    len(sig_r),
                    int(min_valid),
                )
        except Exception as exc:
            log_warning_from_exception(
                logger, "Blank-aperture noise curve failed", exc
            )

        if sigma_fine is None and background_rms is not None:
            sky_e = float(np.nanmedian(np.asarray(background_rms, dtype=float)))
            sky_e *= float(gain)
            if np.isfinite(sky_e) and sky_e > 0:
                area = np.pi * fr**2
                ann_in = np.ceil(fr + annulus_gap_fwhm * fwhm)
                ann_out = np.ceil(ann_in + annulus_width_fwhm * fwhm)
                n_ann = np.maximum(np.pi * (ann_out**2 - ann_in**2), 10.0)
                # Same annulus-estimator convention as measure(): median
                # SE = 1.2533*sigma/sqrt(N), scaled to the aperture area.
                var = area * sky_e**2 + (1.2533 * sky_e * area / np.sqrt(n_ann)) ** 2
                sigma_fine = np.sqrt(np.maximum(var, 1e-30))
                noise_src = "analytic"

        if sigma_fine is None:
            return np.nan

        var_tot = sigma_fine**2
        if reference_flux_e is not None:
            var_tot = var_tot + fp * float(reference_flux_e)
        snr = fp / np.sqrt(np.maximum(var_tot, 1e-30))
        i_opt = int(np.nanargmax(snr))
        r_opt = float(fr[i_opt])
        snr_peak = float(snr[i_opt])

        # Floors: minimum delivered EE and the undersampled radius floor.
        r_final = r_opt
        notes = []
        if float(np.nanmax(fp)) >= min_ee_frac:
            r_ee_floor = float(np.interp(min_ee_frac, fp, fr))
            if r_final < r_ee_floor:
                r_final = r_ee_floor
                notes.append(f"EE>={min_ee_frac:.0%} floor")
        r_min_px = float(min_radius_fwhm) * fwhm
        if r_final < r_min_px:
            r_final = r_min_px
            notes.append(f">={min_radius_fwhm:.2f} FWHM floor")
        r_final = min(r_final, float(fr[-1]))

        ee_at = float(np.interp(r_final, fr, fp))
        r_ee_ref = float(np.interp(ee_frac_ref, fp, fr))
        snr_at_ee = float(np.interp(r_ee_ref, fr, snr))
        if noise_src == "blank-aperture":
            noise_desc = f"blank-aperture sigma(r), {n_blank_lo}-{n_blank_hi} apertures"
        else:
            noise_desc = "analytic annulus-noise model"
        logger.info(
            "S/N-optimal aperture: r=%.2f FWHM (EE %.0f%%, %s%s) vs "
            "EE-%.0f%% r=%.2f FWHM (keeps %.0f%% of peak S/N).",
            r_final / fwhm,
            100.0 * ee_at,
            noise_desc,
            "; " + ", ".join(notes) if notes else "",
            100.0 * ee_frac_ref,
            r_ee_ref / fwhm,
            100.0 * snr_at_ee / max(snr_peak, 1e-30),
        )
        return r_final
    except Exception as exc:
        log_warning_from_exception(
            logger, "S/N-optimal radius selection failed", exc
        )
        return np.nan


def _cog_cutout(image, error, mask, x_pix, y_pix, outer_r):
    """Return per-source cutouts of image/error/mask around (x_pix, y_pix).

    photutils' ProfileBase._compute_mask runs several full-frame passes
    per call (isfinite on data and error, mask ORs, np.any); passing the
    full image to a per-source CurveOfGrowth makes that scan the dominant
    cost. Apertures only read pixels within ``outer_r`` of the centre, so
    a cutout clipped at the array edges gives identical profiles.
    """
    half = int(np.ceil(outer_r)) + 2
    iy, ix = int(np.floor(y_pix)), int(np.floor(x_pix))
    y0 = max(0, iy - half)
    y1 = min(image.shape[0], iy + half + 1)
    x0 = max(0, ix - half)
    x1 = min(image.shape[1], ix + half + 1)
    sub_image = image[y0:y1, x0:x1]
    sub_error = error[y0:y1, x0:x1] if error is not None else None
    sub_mask = mask[y0:y1, x0:x1] if mask is not None else None
    xycen = np.array([x_pix - x0, y_pix - y0])
    return sub_image, sub_error, sub_mask, xycen


def _cog_profile_worker(args):
    """
    Compute a normalised Curve-of-Growth profile for one source.

    Parameters
    ----------
    args : tuple
        (idx, x_pix, y_pix, fwhm, radii, image, error)

    Returns
    -------
    dict or None
    """
    idx, x_pix, y_pix, fwhm, radii, image, error = args
    try:
        sub_image, sub_error, _, xycen = _cog_cutout(
            image, error, None, x_pix, y_pix, float(radii[-1])
        )
        cog = CurveOfGrowth(
            sub_image, xycen, radii, error=sub_error, mask=None, method="subpixel"
        )
        cog.normalize()
        return {"idx": idx, "radii": cog.radii, "profile": cog.profile}
    except Exception as _cog_exc:
        logging.getLogger(__name__).debug(
            "CoG profile worker failed for source %s: %s", idx, _cog_exc
        )
        return None


def _optimum_radius_worker(args):
    """
    Compute the per-source optimum aperture radius at the target encircled
    energy fraction (norm_factor), with an SNR guard.

    Parameters
    ----------
    args : tuple
        (idx, x_pix, y_pix, fwhm, radii, image, error,
         norm_factor, stability_threshold, use_moffat_cog, moffat_beta)

    Returns
    -------
    dict or None
    """
    (
        idx,
        x_pix,
        y_pix,
        fwhm,
        radii,
        image,
        error,
        norm_factor,
        stability_threshold,
        use_moffat_cog,
        moffat_beta,
        mask,
    ) = (
        args
    )

    try:
        # The environment annulus reaches 4*FWHM; take the cutout large
        # enough to cover both it and the outermost CoG radius.
        sub_image, sub_error, sub_mask, xycen = _cog_cutout(
            image,
            error,
            mask,
            x_pix,
            y_pix,
            max(float(radii[-1]), 4.0 * fwhm),
        )
        cog = CurveOfGrowth(
            sub_image, xycen, radii, error=sub_error, mask=sub_mask, method="subpixel"
        )
        # Normalize by the median of the outermost ~0.5 FWHM of profile
        # bins rather than the profile maximum (photutils' normalize()):
        # a single contaminated, masked or truncated outer annulus
        # inflates/collapses one bin, and using it as the denominator
        # biases the EE radius of an otherwise clean star.
        raw_profile = np.asarray(cog.profile, dtype=float)
        raw_error = np.asarray(cog.profile_error, dtype=float)
        if len(cog.radii) < 5:
            # A handful of bins cannot support a stable EE inversion or a
            # meaningful normalisation median - reject pathological grids.
            return None
        _step = (
            float(np.nanmedian(np.diff(cog.radii)))
            if len(cog.radii) > 1
            else 0.1
        )
        _n_norm = max(3, int(round(0.5 * fwhm / max(_step, 1e-6))))
        _denom = float(np.nanmedian(raw_profile[-_n_norm:]))
        if not np.isfinite(_denom) or _denom <= 0:
            return None
        norm_profile = raw_profile / _denom
        norm_profile_err = raw_error / _denom

        if use_moffat_cog:
            # Analytic encircled-energy inversion for a circular Moffat profile:
            # E(r) = 1 - [1 + (r/alpha)^2]^(1-beta), beta>1.
            b = max(float(moffat_beta), 1.01)
            alpha = float(fwhm) / (2.0 * np.sqrt(2.0 ** (1.0 / b) - 1.0))
            ee = float(np.clip(norm_factor, 1e-6, 1 - 1e-6))
            # For b -> 1 the EE radius genuinely diverges ((1-ee)^(1/(1-b))
            # overflows); the isfinite check below then returns None for
            # that source.  Suppress the overflow RuntimeWarning.
            with np.errstate(over="ignore", invalid="ignore"):
                r_at_norm = alpha * np.sqrt(
                    (1.0 - ee) ** (1.0 / (1.0 - b)) - 1.0
                )
        else:
            # Invert the profile on its monotonically-enforced form; a
            # CoG can only grow with radius, so dips are lifted to the
            # running maximum and the EE fraction takes its first
            # crossing (same role as photutils' calc_radius_at_ee, which
            # trims to the monotonic region and inverts with PCHIP).
            _ok = np.isfinite(norm_profile)
            if _ok.sum() >= 2:
                _pmono = np.maximum.accumulate(norm_profile[_ok])
                if norm_factor <= _pmono[-1]:
                    r_at_norm = float(
                        np.interp(norm_factor, _pmono, cog.radii[_ok])
                    )
                else:
                    r_at_norm = float("nan")
            else:
                r_at_norm = float("nan")
        if not np.isfinite(r_at_norm):
            return None

        opt_r_fwhm = float(r_at_norm / fwhm)

        # SNR guard at the chosen radius.
        r_pix = opt_r_fwhm * fwhm
        idx_r = int(np.argmin(np.abs(cog.radii - r_pix)))
        enc_f = norm_profile[idx_r]
        # profile_error is an empty array when no error map was supplied;
        # guard against indexing it (returns scalar error when present).
        enc_err = (
            norm_profile_err[idx_r]
            if norm_profile_err is not None and np.size(norm_profile_err) > idx_r
            else None
        )
        if (
            enc_err is not None
            and np.isfinite(enc_err)
            and enc_err > 0
            and (enc_f / enc_err) < 3
        ):
            return None

        # Mean slope inside the per-source optimum radius (monotonicity proxy).
        within_opt = (cog.radii / fwhm) <= opt_r_fwhm
        if np.count_nonzero(within_opt) > 1:
            mean_slope = float(
                np.nanmean(np.gradient(norm_profile[within_opt], cog.radii[within_opt]))
            )
        else:
            mean_slope = float("nan")

        # Local tail deviation and excess above 1 (neighbour contamination).
        beyond_local = (cog.radii / fwhm) > opt_r_fwhm
        tail_max_dist = (
            float(np.nanmax(np.abs(norm_profile[beyond_local] - 1.0)))
            if np.any(beyond_local)
            else float("nan")
        )
        # Excess above 1 at large radius: CoG increasing there indicates a neighbouring source.
        tail_excess = (
            float(max(0.0, np.nanmax(norm_profile[beyond_local]) - 1.0))
            if np.any(beyond_local)
            else 0.0
        )

        # Surrounding environment: MAD-based scatter in an annulus just outside the star.
        # Prefer low local std (clean background, no bright neighbour or gradient).
        local_env_std = float("nan")
        try:
            inner_r = max(r_at_norm * 1.2, 2.0 * fwhm)
            outer_r = 4.0 * fwhm
            if outer_r > inner_r + fwhm * 0.5:
                annulus = CircularAnnulus(xycen, inner_r, outer_r)
                amask = annulus.to_mask(method="center")
                apix = amask.get_values(sub_image)
                apix = apix[np.isfinite(apix)]
                if len(apix) >= 10:
                    local_env_std = float(biweight_scale(apix))
        except Exception as exc:
            logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                "Source %s: local_env_std estimation failed: %s", idx, exc
            )

        return {
            "idx": idx,
            "optimum_radius": opt_r_fwhm,
            "mean_slope": mean_slope,
            "tail_max_dist_local": tail_max_dist,
            "tail_excess": tail_excess,
            "local_env_std": local_env_std,
            "profile": norm_profile,
        }

    except Exception:
        return None


# ===========================================================================
# Aperture class
# ===========================================================================


class Aperture:
    """
    Circular aperture photometry with background annulus subtraction.

    Provides:
    * measure()               - per-source flux / magnitude measurements
    * measure_optimum_radius() - data-driven aperture radius selection
    * compute_aperture_correction() - CoG-based aperture correction

    **Flux / count conventions in ``measure()`` output**

    Photometry is performed on ``self.image * gain`` (``image_e``), so sums are in
    *electrons* integrated over the exposure, unless the caller uses gain=1.0
    and treats ADU as a proxy.

    * ``counts_AP`` - background-subtracted aperture sum over the *full* exposure
      (e- in the frame, i.e. integrated, not a rate).
    * ``flux_AP`` - per-second rate ``counts_AP / exposure_time`` (e-/s), matching
      ``functions.mag()`` and PSF photometry's ``flux_PSF`` (also e-/s).
    * ``noiseSky`` - local sky RMS per *pixel* in the same *rate* units (e-/s per
      pixel), consistent with ``flux_AP`` in ``beta_aperture``-style S/N.
    """

    def __init__(self, input_yaml: dict, image: np.ndarray, verbose: int | None = None):
        """
        Parameters
        ----------
        input_yaml : dict   pipeline configuration
        image      : ndarray  2-D science image
        verbose    : int      0 = quiet, 1 = normal, 2 = debug; None reads
                     ``global_verbose_level`` from *input_yaml*.
        """
        self.input_yaml = input_yaml
        self.image = image
        if verbose is None:
            verbose = (input_yaml or {}).get("global_verbose_level", 1)
        self.verbose = resolve_verbose_level(verbose)

    # -----------------------------------------------------------------------
    # Background statistics helpers
    # -----------------------------------------------------------------------

    def optimal_background_std_estimation(
        self, bkg_pixels: np.ndarray, verbose: bool = False
    ):
        """
        Estimate the background standard deviation with a cascade of
        outlier-resistant estimators (best -> worst).

        Parameters
        ----------
        bkg_pixels : 1-D ndarray
        verbose    : bool

        Returns
        -------
        (std_bkg, method_name) : (float, str)
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

        def _percentile_std(data):
            p16, p84 = np.percentile(data, [16, 84])
            return 0.5 * (p84 - p16)

        def _winsorized_std(data):
            return float(np.sqrt(mstats.winsorize(data, limits=(0.05, 0.05)).var()))

        # Biweight scale first: matches the pipeline's canonical RMS
        # estimator (BiweightScaleBackgroundRMS) and, unlike MAD, stays
        # continuous on heavily quantized data.
        methods = [
            ("Biweight", lambda d: biweight_scale(d, c=9.0, ignore_nan=True)),
            ("MAD", lambda d: mad_std(d, ignore_nan=True)),
            ("Percentile", _percentile_std),
            ("Winsorized", _winsorized_std),
            ("SigmaClip", lambda d: sigma_clipped_stats(d, sigma=3, maxiters=5)[2]),
        ]

        for name, fn in methods:
            try:
                std_value = fn(bkg_pixels)
                if std_value > 0 and np.isfinite(std_value):
                    if verbose:
                        logger.debug(
                            f"Background std [{name}]: sigma = {std_value:.3f}"
                        )
                    return std_value, name
            except Exception as exc:
                if verbose:
                    logger.debug("%s failed: %s", name, exc)

        return np.nan, "None"

    def enhanced_background_estimation(
        self, bkg_pixels: np.ndarray, image_gain: float = 1.0, verbose: bool = False
    ):
        """
        Estimate background level and standard deviation with Poisson sanity check.

        Returns
        -------
        (bkg_level, std, method_name) or (nan, nan, 'InsufficientData')
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        finite = np.isfinite(bkg_pixels)
        if finite.sum() < 10:
            return np.nan, np.nan, "InsufficientData"

        clean = bkg_pixels[finite]
        bkg_lvl = biweight_location(clean, c=6.0)

        # Biweight midvariance with Poisson sanity check.
        try:
            bw_var = biweight_midvariance(clean, c=6.0, M=bkg_lvl)
            if bw_var > 0 and np.isfinite(bw_var):
                emp_std = np.sqrt(bw_var)
                if bkg_lvl > 0:
                    poisson_std = np.sqrt(bkg_lvl / image_gain)
                    ratio = emp_std / poisson_std
                    if 0.5 < ratio < 5.0:
                        return bkg_lvl, emp_std, "Biweight"
                    if verbose:
                        logger.debug("Biweight ratio outside range: %.2f", ratio)
        except Exception as _est_exc:
            logger.debug("Biweight midvariance failed: %s", _est_exc)

        # Biweight-scale fallback (consistent with the canonical estimator).
        try:
            ms = float(biweight_scale(clean, c=9.0))
            if ms > 0 and np.isfinite(ms):
                return bkg_lvl, ms, "BiweightScale"
        except Exception as _est_exc:
            logger.debug("Biweight scale failed: %s", _est_exc)

        # Percentile fallback.
        try:
            p16, p84 = np.percentile(clean, [16, 84])
            ps = 0.5 * (p84 - p16)
            if ps > 0:
                return bkg_lvl, ps, "Percentile"
        except Exception as _est_exc:
            logger.debug("Percentile fallback failed: %s", _est_exc)

        return bkg_lvl, np.nan, "Failed"

    # -----------------------------------------------------------------------
    # Aperture photometry
    # -----------------------------------------------------------------------

    @_scoped_quiet
    def measure(
        self,
        sources: pd.DataFrame,
        ap_size: float = None,
        exposure_time: float = None,
        read_noise: float = None,
        gain: float = None,
        plot: bool = False,
        background_rms: np.ndarray = None,
        saveTarget: bool = False,
        verbose: int | None = None,
        n_jobs: int = None,
        mask: np.ndarray = None,
    ) -> pd.DataFrame:
        """
        Measure aperture photometry for all sources in *sources*.

        Parameters
        ----------
        sources        : DataFrame with 'x_pix', 'y_pix' columns
        ap_size        : aperture radius (pixels); read from config if None
        exposure_time  : seconds; read from config if None
        read_noise     : electrons; read from config if None
        gain           : e-/ADU; from ``input_yaml`` if ``None`` (must be set; normally from FITS header in ``main``)
        plot           : save per-source diagnostic PDF
        background_rms : 2-D RMS map for error model
        saveTarget     : use filename stem (not index) when naming plot files
        verbose        : 0 quiet, 1 normal, 2 debug; None reads
                         ``global_verbose_level`` from ``input_yaml``
        n_jobs         : worker processes; None -> 1 (serial)

        Returns
        -------
        sources : DataFrame (in-place columns added / updated)

        ``counts_AP`` and ``flux_AP`` follow the conventions described in
        :class:`Aperture` (integrated e- in frame, and e-/s, respectively, when
        the pipeline uses ``image * gain`` as in this implementation).
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        if verbose is None:
            verbose = (self.input_yaml or {}).get("global_verbose_level", 1)
        verbose = resolve_verbose_level(verbose)

        # ---- Configuration -------------------------------------------------
        fwhm = float(self.input_yaml["fwhm"])
        if not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError(f"Invalid FWHM={fwhm}; expected finite and >0.")
        gain = resolve_gain_e_per_adu(gain, self.input_yaml)
        exposure_time = resolve_exposure_time_seconds(exposure_time, self.input_yaml)
        # Use explicit read_noise if provided (including 0.0); fall back to
        # input_yaml only when None.  Using `or` would ignore read_noise=0.0.
        if read_noise is None:
            read_noise = float(self.input_yaml.get("read_noise", 0.0))
        else:
            read_noise = float(read_noise)
        if ap_size is None or not np.isfinite(float(ap_size)) or ap_size <= 0:
            ap_size = self.input_yaml["photometry"]["aperture_radius"]
        ap_size = float(ap_size)
        if not np.isfinite(ap_size) or ap_size <= 0:
            raise ValueError(
                f"Invalid aperture radius={ap_size}; expected finite and >0."
            )

        crowded = self.input_yaml.get("photometry", {}).get("crowded_field", False)
        enforce_nonnegative_local_bkg = bool(
            self.input_yaml.get("photometry", {}).get(
                "enforce_nonnegative_local_background", False
            )
        )
        
        # Configurable annulus radii (in units of FWHM)
        # gap_fwhm: distance from aperture edge to annulus inner edge
        # width_fwhm: width of the annulus
        phot_cfg = self.input_yaml.get("photometry", {})
        if crowded:
            gap_fwhm = float(phot_cfg.get("annulus_gap_fwhm", 0.5))  # Default: 0.5 FWHM from aperture edge
            width_fwhm = float(phot_cfg.get("annulus_width_fwhm", 1.5))  # Default: 1.5 FWHM width
        else:
            gap_fwhm = float(phot_cfg.get("annulus_gap_fwhm", 0.75))  # Default: 0.75 FWHM from aperture edge
            width_fwhm = float(phot_cfg.get("annulus_width_fwhm", 2.0))  # Default: 2.0 FWHM width
        
        # Calculate annulus radii: inner = aperture + gap, outer = inner + width
        annulusIN = float(np.ceil(ap_size + gap_fwhm * fwhm))
        annulusOUT = float(np.ceil(annulusIN + width_fwhm * fwhm))
        
        # --- Undersampled-data aperture floor ----------------------------------
        # On undersampled data (FWHM ~2 px) a sub-FWHM aperture throws away a
        # large fraction of the PSF core and biases fluxes/colors.  Enforce a
        # minimum radius relative to FWHM so even compact sources are measured
        # over a meaningful fraction of the core.
        _min_ap_rad_fwhm = float(
            phot_cfg.get("min_aperture_radius_fwhm", 0.75)
        )
        _min_ap_rad = _min_ap_rad_fwhm * fwhm
        if ap_size < _min_ap_rad:
            logger.info(
                "Aperture radius %.2f px < %.2f x FWHM (%.2f px); "
                "increasing to %.2f px for undersampled-source robustness.",
                ap_size, _min_ap_rad_fwhm, fwhm, _min_ap_rad,
            )
            ap_size = _min_ap_rad

        # --- Undersampled-data annulus sanity check ----------------------------
        # A thin annulus (few pixels) gives a noisy/biased background median,
        # which is especially damaging on undersampled data where the annulus
        # is naturally small.  Validate the pixel count and widen outward if
        # needed; do not shrink the aperture.
        _annulus_pix = int(np.floor(np.pi * (annulusOUT**2 - annulusIN**2)))
        _ann_min_pix = int(phot_cfg.get("annulus_min_pixels", 20))
        if _annulus_pix < _ann_min_pix:
            logger.warning(
                "Annulus has only %d pixels (< %d minimum) for aperture "
                "r=%.2f, FWHM=%.2f; background median may be noisy. "
                "Widening annulus outward.",
                _annulus_pix, _ann_min_pix, ap_size, fwhm,
            )
            annulusOUT = float(
                np.ceil(np.sqrt(annulusIN**2 + _ann_min_pix / np.pi) + 1)
            )

        area = np.pi * ap_size**2

        image_e = self.image * gain
        image_e[~np.isfinite(image_e)] = np.nan

        inv_exp_time = 1.0 / exposure_time
        read_noise_sq = read_noise**2

        filt = self.input_yaml["imageFilter"]
        mag_col = f"inst_{filt}_AP"
        err_col = f"inst_{filt}_AP_err"

        # ---- Ensure output columns exist -----------------------------------
        float_cols = [
            "maxPixel",
            "maxPixel_err",
            "counts_AP",
            "flux_AP",
            "flux_AP_err",
            "flux_AP_err_stat",
            "sky_bkg_total",
            "sky_bkg_total_flux",
            "noiseSky",
            "SNR",
            mag_col,
            err_col,
            "threshold",
            "area",
            "ap_flags",
            "noise_factor",
        ]
        str_cols = ["bkg_std_method", "fail_reason", "ap_flags_decoded"]
        for col in float_cols:
            if col not in sources.columns:
                sources[col] = np.nan
        for col in str_cols:
            if col not in sources.columns:
                sources[col] = ""

        # ---- Error model ---------------------------------------------------
        if background_rms is not None:
            # Replace NaN values (chip gaps, interpolation failures) with
            # the median of finite values so calc_total_error doesn't break.
            _bkg_rms = np.asarray(background_rms, dtype=float)
            if np.any(np.isnan(_bkg_rms)):
                _n_bad = int(np.count_nonzero(~np.isfinite(_bkg_rms)))
                _finite_median = float(np.nanmedian(_bkg_rms))
                _had_finite = np.isfinite(_finite_median) and _finite_median > 0
                if not _had_finite:
                    _finite_median = 1.0
                _bkg_rms = np.where(np.isfinite(_bkg_rms), _bkg_rms, _finite_median)
                _lvl = logging.WARNING if not _had_finite else logging.DEBUG
                logging.getLogger(__name__.rsplit(".", 1)[-1]).log(
                    _lvl,
                    "background_rms: filled %d/%d non-finite pixels with %.6g ADU%s.",
                    _n_bad,
                    int(_bkg_rms.size),
                    _finite_median,
                    "" if _had_finite else " (no finite pixels; fallback floor)",
                )
            _bkg_rms = np.abs(_bkg_rms)
            # calc_total_error already drops the Poisson term for negative
            # pixels (returns only bkg_error), which is physically correct for
            # difference images: negative pixels are noise fluctuations with
            # no source photons.  Do NOT wrap with abs() or maximum(,0) -- that
            # would add spurious Poisson noise for negative pixels.
            # image_e was already NaN-cleaned above.
            error = calc_total_error(
                image_e, _bkg_rms * gain, effective_gain=1
            )
        else:
            error = None

        # ---- Validate source positions -------------------------------------
        if not {"x_pix", "y_pix"}.issubset(sources.columns):
            raise ValueError(
                "sources must contain 'x_pix' and 'y_pix' columns."
            )
        x, y = sources["x_pix"].values, sources["y_pix"].values
        valid_mask = (
            (x >= 0) & (x < self.image.shape[1]) & (y >= 0) & (y < self.image.shape[0])
        )
        n_dropped = int((~valid_mask).sum())
        if n_dropped > 0:
            logger.info(
                "Dropped %d out-of-bounds/non-finite source(s) before photometry.",
                n_dropped,
            )
        sources = sources[valid_mask].reset_index(drop=True)
        if mask is not None:
            # photutils 3.1 rejects non-boolean masks in AperturePhotometry
            # and the compiled overlap code, so normalise once here; the
            # pipeline convention is 1/True = bad pixel.
            mask = np.asarray(mask, dtype=bool)
            # ``mask`` is passed BOTH to AperturePhotometry (soft exclusion
            # from the flux sum) and to the workers as a hard defects veto -
            # a mis-shaped array would silently do neither correctly.
            if mask.shape != self.image.shape:
                raise ValueError(
                    f"mask shape {mask.shape} != image shape {self.image.shape}"
                )
        if sources.empty:
            if verbose:
                logger.warning("No valid sources within image bounds.")
            return sources

        positions = list(zip(sources["x_pix"], sources["y_pix"]))

        # ---- Aperture objects & photutils photometry -----------------------
        apertures_obj = CircularAperture(positions, r=ap_size)
        annuli_obj = CircularAnnulus(positions, r_in=annulusIN, r_out=annulusOUT)

        n_jobs = _resolve_n_jobs(n_jobs, half_cpus=True)
        # AperturePhotometry is the photutils>=3.1 replacement for the
        # deprecated aperture_photometry(); the compiled n_threads path
        # shares the worker budget already resolved for this call, and
        # the flux_err column carries the corrected partial-pixel
        # error propagation.  ``flags`` (no/partial aperture overlap)
        # rides into the per-source rows as ap_flags.
        phot = (
            AperturePhotometry(
                image_e,
                apertures_obj,
                error=error,
                mask=mask,
                n_threads=n_jobs,
            )
            .to_table()
            .to_pandas()
            .rename(
                columns={"flux": "aperture_sum", "flux_err": "aperture_sum_err"}
            )
        )
        # Decode the photutils aperture quality flags into human-readable
        # names (partial_overlap, masked_pixels, non_finite_data, ...) so
        # downstream QC and logging can identify bad aperture measurements
        # instead of interpreting a raw bitmask.  The raw bitmask is kept in
        # ap_flags; the decoded names ride in ap_flags_decoded.
        try:
            _flag_vals = np.asarray(phot["flags"], dtype=int)
            _flag_names = decode_aperture_flags(_flag_vals)
            phot["ap_flags_decoded"] = [
                "; ".join(names) for names in _flag_names
            ]
        except Exception:
            phot["ap_flags_decoded"] = [""] * len(phot)
        # Use unweighted (center) pixel inclusion for consistency across the pipeline.
        # This avoids fractional-weight median biases and makes AP/PSF background
        # conventions comparable on difference images.
        aperture_masks = [ap.to_mask(method="center") for ap in apertures_obj]
        # Background estimation should use *unweighted* annulus pixels. Using the
        # "exact" (fractional) masks scales edge pixels by <1 and biases the
        # annulus median low, which then mis-subtracts sky and confuses diagnostics.
        annulus_masks = [an.to_mask(method="center") for an in annuli_obj]

        # ---- Empirical noise factor ----------------------------------------
        # Resampling correlates pixel noise, so summed per-pixel variance
        # under-counts the noise of an aperture sum.  Measure the deficit
        # directly from the scatter of empty-sky aperture sums and inflate
        # the propagated errors by it (never deflate: factor >= 1).
        noise_factor = 1.0
        if error is not None and phot_cfg.get("empirical_noise_factor", True):
            try:
                noise_factor, n_noise_ap = _empirical_noise_factor(
                    image_e,
                    error,
                    ap_size,
                    annulusIN,
                    annulusOUT,
                    defects_mask=mask,
                    source_xy=np.asarray(positions),
                    seed=int(self.input_yaml.get("rng_seed") or 0),
                )
            except Exception as exc:
                logger.warning(
                    "Empirical noise factor failed (%s); using 1.0.", exc
                )
                noise_factor, n_noise_ap = 1.0, 0
            _enf_tag = os.path.basename(
                str(self.input_yaml.get("fpath") or "image")
            )
            # measure() runs several times per file and the driver runs
            # each file in its own subprocess, so report only on the
            # first pass per file; the driver aggregates the threshold
            # crossings into a single warning at the end of the run.
            _seen = self.input_yaml.setdefault("_noise_factor_seen", set())
            _first = _enf_tag not in _seen
            _seen.add(_enf_tag)
            if _first and n_noise_ap > 0:
                logger.info(
                    "Empirical noise factor: %.3f from %d empty apertures [%s].",
                    noise_factor,
                    n_noise_ap,
                    _enf_tag,
                )
            if _first and noise_factor > 1.5:
                _led_dir = self.input_yaml.get("wdir")
                _written = False
                if _led_dir:
                    try:
                        _led = os.path.join(
                            str(_led_dir), NOISE_FACTOR_LEDGER_NAME
                        )
                        _fd = os.open(
                            _led, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                        )
                        try:
                            os.write(
                                _fd,
                                f"{_enf_tag},{noise_factor:.3f}\n".encode(),
                            )
                        finally:
                            os.close(_fd)
                        _written = True
                    except OSError:
                        pass
                if not _written:
                    # No ledger destination (standalone use): warn here
                    # instead so the threshold crossing is not lost.
                    logger.warning(
                        "[%s] Background noise is %.1fx larger than the "
                        "propagated variance predicts (resampling "
                        "correlation and/or confusion noise); aperture "
                        "errors are inflated accordingly.",
                        _enf_tag,
                        noise_factor,
                    )

        # ---- Dispatch (parallel for large catalogs) ------------------------
        # Pooled path: broadcast shared state once per worker via initializer;
        # only the source index is pickled per task (image/masks/phot can be
        # tens of MB -- pickling them per task dominates runtime otherwise).
        if len(sources) >= NSOURCES:
            # Bounded chunksize keeps imbalanced per-source costs from
            # serialising onto one worker; a dead worker otherwise raises
            # an opaque BrokenProcessPool with no run context.
            chunksize = max(1, len(sources) // (4 * n_jobs))
            try:
                with Pool(
                    processes=n_jobs,
                    initializer=_measure_init_shared,
                    initargs=(
                        aperture_masks,
                        annulus_masks,
                        image_e,
                        error,
                        read_noise_sq,
                        inv_exp_time,
                        area,
                        phot,
                        gain,
                        enforce_nonnegative_local_bkg,
                        verbose,
                        mask,
                    ),
                ) as pool:
                    results = pool.map(
                        _measure_worker_shared,
                        range(len(sources)),
                        chunksize=chunksize,
                    )
            except Exception:
                logger.error(
                    "Aperture photometry worker pool failed "
                    "(n_jobs=%d, n_sources=%d)",
                    n_jobs,
                    len(sources),
                )
                raise
        else:
            args_list = [
                (
                    i,
                    aperture_masks,
                    annulus_masks,
                    image_e,
                    error,
                    read_noise_sq,
                    inv_exp_time,
                    area,
                    phot,
                    gain,
                    enforce_nonnegative_local_bkg,
                    verbose,
                    mask,
                )
                for i in range(len(sources))
            ]
            results = [_measure_worker(a) for a in args_list]

        # ---- Batch update DataFrame (one dict -> update is much faster) -----
        # Collect all successful results into column-keyed lists, then assign.
        updates: dict[str, list] = {c: [np.nan] * len(sources) for c in float_cols}
        for c in str_cols:
            updates[c] = [""] * len(sources)

        fail_count = 0
        floored_count = 0
        floored_values = []
        for res in results:
            i = res.pop("idx")
            if "fail_reason" in res:
                updates["fail_reason"][i] = res["fail_reason"]
                fail_count += 1
                continue
            if bool(res.get("local_bkg_floored", False)):
                floored_count += 1
                raw_bkg = res.get("local_bkg_raw", np.nan)
                if np.isfinite(raw_bkg):
                    floored_values.append(float(raw_bkg))

            updates["maxPixel"][i] = res["maxPixel"]
            updates["maxPixel_err"][i] = res["maxPixel_err"]
            updates["area"][i] = res["area"]
            updates["ap_flags"][i] = res["ap_flags"]
            updates["counts_AP"][i] = res["counts_AP"]
            updates["flux_AP"][i] = res["flux_AP"]
            # flux_AP_err covers the aperture sum (pixel noise + annulus
            # term), so the empirical factor scales it, and through it
            # SNR and mag_err; maxPixel_err and noiseSky are per-pixel
            # quantities that pixel correlation does not change.
            updates["flux_AP_err"][i] = res["flux_AP_err"] * noise_factor
            updates["flux_AP_err_stat"][i] = res["flux_AP_err"] * noise_factor
            updates["noise_factor"][i] = noise_factor
            updates["sky_bkg_total"][i] = res["sky_bkg_total"]
            updates["sky_bkg_total_flux"][i] = res["sky_bkg_total_flux"]
            updates["noiseSky"][i] = res["noiseSky"]
            updates["threshold"][i] = res["threshold"]
            updates["SNR"][i] = (
                res["SNR"] / noise_factor
                if np.isfinite(res["SNR"])
                else np.nan
            )
            updates["bkg_std_method"][i] = res["bkg_std_method"]
            updates[mag_col][i] = res["mag"]
            updates[err_col][i] = res["mag_err"] * noise_factor

        # Single DataFrame assignment per column - avoids .at[] overhead.
        for col, vals in updates.items():
            sources[col] = vals

        if verbose >= 1 and fail_count > 0:
            # Collect fail reasons for diagnostic output
            fail_reasons = []
            for i in range(len(sources)):
                fr = updates.get("fail_reason", [""] * len(sources))[i]
                if fr:
                    fail_reasons.append(f"source #{i}: {fr}")
            # For single-source (target) fits, always show the reason
            if len(sources) == 1 and fail_reasons:
                logger.warning(
                    f"Target photometry failed: {fail_reasons[0]}"
                )
            else:
                logger.warning(
                    f"{fail_count}/{len(results)} sources failed. "
                    f"Fail reasons: {'; '.join(fail_reasons[:5])}"
                    + (f" ... ({len(fail_reasons)-5} more)" if len(fail_reasons) > 5 else "")
                )
        if verbose >= 1 and floored_count > 0:
            min_raw_bkg = (
                float(np.nanmin(floored_values))
                if len(floored_values) > 0
                else float("nan")
            )
            logger.warning(
                "Aperture photometry: floored negative local background to 0 for %d/%d sources (min raw local background=%g).",
                int(floored_count),
                int(len(results)),
                min_raw_bkg,
            )

        # ---- Per-source diagnostic plots -----------------------------------
        if plot:
            # When saveTarget=True and there are multiple target rows, produce
            # a single multi-target plot (N rows x 1 column) instead of
            # individual per-source plots that would overwrite each other.
            _multi_target = (
                saveTarget
                and len(sources) > 1
                and "x_pix" in sources.columns
                and "y_pix" in sources.columns
            )
            if _multi_target:
                try:
                    _centers = []
                    _names = []
                    for i in range(len(sources)):
                        if sources.at[i, "fail_reason"]:
                            continue
                        _centers.append((
                            float(sources.at[i, "x_pix"]),
                            float(sources.at[i, "y_pix"]),
                        ))
                        # Use _additional_target_name if available, else generic
                        _nm = sources.at[i, "_additional_target_name"] if "_additional_target_name" in sources.columns else None
                        if not _nm or str(_nm) == "nan":
                            if i == 0:
                                _nm = self.input_yaml.get(
                                    "target_name_display"
                                ) or self.input_yaml.get("target_name", "Main target")
                                # Use "Main target" for generic placeholder names
                                if _nm in ("Transient", "Center of Field", "Primary", None, "nan"):
                                    _nm = "Main target"
                            else:
                                _nm = f"Sub target {i}"
                        _names.append(str(_nm))
                    if _centers:
                        self._generate_multi_target_plot(
                            image=image_e,
                            target_centers=_centers,
                            target_names=_names,
                            ap_size=ap_size,
                            annulusIN=annulusIN,
                            annulusOUT=annulusOUT,
                            fwhm=fwhm,
                            error=error,
                            mask=mask,
                        )
                except Exception as exc:
                    logger.exception("Multi-target aperture plot failed: %s", exc)
                    # Fall back to per-source plots
                    _multi_target = False

            if not _multi_target:
                for i in range(len(sources)):
                    if sources.at[i, "fail_reason"]:
                        continue
                    try:
                        self._generate_plot(
                            image=image_e,
                            cutout_center=(
                                float(sources.at[i, "x_pix"]),
                                float(sources.at[i, "y_pix"]),
                            ),
                            ap_size=ap_size,
                            annulusIN=annulusIN,
                            annulusOUT=annulusOUT,
                            fwhm=fwhm,
                            saveTarget=saveTarget,
                            index=i,
                            error=error,
                            mask=mask,
                        )
                    except Exception as exc:
                        logger.exception("Plot failed for source %s: %s", i, exc)

        return sources

    # -----------------------------------------------------------------------
    # Multi-target diagnostic plot (N rows x 1 column, one row per target)
    # -----------------------------------------------------------------------

    def _generate_multi_target_plot(
        self,
        image,
        target_centers,
        target_names,
        ap_size,
        annulusIN,
        annulusOUT,
        fwhm,
        error=None,
        mask=None,
    ):
        """
        Multi-target diagnostic: N rows x 1 column, one row per target.

        Each row has the same 3-panel layout (main image + right profile +
        bottom profile) zoomed around that target.  All other target positions
        are marked with crosshairs on every panel so contamination is visible.

        Parameters
        ----------
        image            : 2-D array (electrons)
        target_centers   : list of (x, y) tuples in full-image coordinates
        target_names     : list of str labels (primary first)
        ap_size, annulusIN, annulusOUT, fwhm : aperture/annulus parameters
        error, mask      : optional 2-D arrays matching *image*
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        plt.ioff()
        from ..core.plotting_utils import apply_autophot_mplstyle, get_plot_color, autophot_sci_axes
        apply_autophot_mplstyle()

        fpath = self.input_yaml["fpath"]
        write_dir = os.path.dirname(fpath)
        base = os.path.splitext(os.path.basename(fpath))[0]

        n_targets = len(target_centers)

        zoom_bounds = []
        for cx, cy in target_centers:
            zoom_size = 1.25 * (annulusOUT + fwhm)
            x_min = max(0, int(np.floor(cx - zoom_size)))
            x_max = min(image.shape[1], int(np.ceil(cx + zoom_size)))
            y_min = max(0, int(np.floor(cy - zoom_size)))
            y_max = min(image.shape[0], int(np.ceil(cy + zoom_size)))
            zoom_bounds.append((x_min, x_max, y_min, y_max))

        # Size the figure from the widest cutout aspect so the equal-aspect
        # image panels keep square pixels; a fixed figsize would stretch
        # or shrink them inside mismatched cells. Each gridspec row holds
        # the main panel plus the 20% side/bottom profiles the divider
        # carves out of it: row = 1.2 * main + pad.
        ax_h = 2.8
        pad_in = 0.15
        main_w = max(
            ax_h * (x1 - x0) / max(y1 - y0, 1)
            for (x0, x1, y0, y1) in zoom_bounds
        )
        col_w = 1.2 * main_w + pad_in
        row_h = 1.2 * ax_h + pad_in
        gap_in = 0.60
        left_in, right_in = 0.62, 0.72
        bottom_in, top_in = 0.78, 0.45
        fig_w = left_in + col_w + right_in
        fig_h = (
            bottom_in
            + row_h * n_targets
            + gap_in * (n_targets - 1)
            + top_in
        )
        fig_w, fig_h = fit_to_pagewidth(fig_w, fig_h)

        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = GridSpec(
            n_targets,
            1,
            figure=fig,
            left=left_in / fig_w,
            right=1.0 - right_in / fig_w,
            bottom=bottom_in / fig_h,
            top=1.0 - top_in / fig_h,
            hspace=gap_in / row_h,
        )

        # Use a shared normalisation computed from ALL target zoom regions
        # so that panels remain comparable even when targets are far apart
        # and in different brightness regimes.
        _all_finite = []
        for _xb in zoom_bounds:
            _x0, _x1, _y0, _y1 = _xb
            _cut = image[_y0:_y1, _x0:_x1]
            _all_finite.append(_cut[np.isfinite(_cut)])
        _all_finite = np.concatenate(_all_finite) if _all_finite else np.array([])
        if _all_finite.size > 0:
            _med = float(np.nanmedian(_all_finite))
            _std = float(np.nanstd(_all_finite))
            if _std <= 0 or not np.isfinite(_std):
                _std = 1.0
            vmin_shared = _med - 3 * _std
            vmax_shared = _med + 3 * _std
        else:
            vmin_shared, vmax_shared = 0.0, 1.0

        plot_zero_as_nan = bool(
            (self.input_yaml.get("plotting") or {}).get("plot_zero_as_nan", True)
        )

        # Target marker colors: primary=white, others=muted teal (was neon cyan)
        _target_colors = ["white"] + ["#17A2B8"] * (n_targets - 1)

        for row_idx, (cx, cy) in enumerate(target_centers):
            x_min, x_max, y_min, y_max = zoom_bounds[row_idx]
            zoom_image = image[y_min:y_max, x_min:x_max]
            zoom_error = (
                error[y_min:y_max, x_min:x_max]
                if error is not None
                else np.zeros_like(zoom_image)
            )
            zoom_mask = (
                mask[y_min:y_max, x_min:x_max]
                if mask is not None
                else None
            )

            ax_main = fig.add_subplot(gs[row_idx, 0])
            divider = make_axes_locatable(ax_main)
            ax_right = divider.append_axes("right", size="20%", pad=0.15, sharey=ax_main)
            ax_bottom = divider.append_axes("bottom", size="20%", pad=0.15, sharex=ax_main)

            ax_main.tick_params(axis="x", labelbottom=False)
            ax_right.tick_params(axis="y", labelleft=False)
            ax_right.yaxis.tick_right()
            ax_right.xaxis.tick_top()
            ax_main.xaxis.tick_top()
            ax_bottom.tick_params(axis="both", labelsize=8)
            ax_right.tick_params(axis="both", labelsize=8)
            ax_bottom.tick_params(axis="x", labelrotation=30)
            # Vertical labels on the 20%-wide strip: tilted ones pile up.
            ax_right.tick_params(axis="x", labelrotation=90)

            _title = (
                target_names[row_idx]
                if row_idx < len(target_names)
                else f"Target {row_idx}"
            )
            ax_main.set_title(_title, fontsize=9, pad=4)

            # Guard: skip profiles for tiny regions
            if zoom_image.shape[0] < 5 or zoom_image.shape[1] < 5:
                logger.warning(
                    f"Zoom region too small for profile plotting: {zoom_image.shape}"
                )
                norm = ImageNormalize(zoom_image, interval=ZScaleInterval())
                cmap = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
                cmap = cmap.with_extremes(bad="none")
                zmask = ~np.isfinite(zoom_image)
                zoom_disp = np.ma.array(zoom_image, mask=zmask)
                ax_main.imshow(zoom_disp, origin="lower", norm=norm, cmap=cmap, aspect="equal")
                from ..core.plotting_utils import get_plot_color, overlay_mask_hatch
                overlay_mask_hatch(ax_main, zmask)
                ax_main.set_xlim(0, zoom_image.shape[1])
                ax_main.set_ylim(0, zoom_image.shape[0])
                cx_local = cx - x_min
                cy_local = cy - y_min
                for radius, color, ls in [
                    (ap_size, get_plot_color("aperture_marker"), "-"),
                    (annulusIN, get_plot_color("fit"), "--"),
                    (annulusOUT, get_plot_color("fit"), "--"),
                ]:
                    ax_main.add_patch(
                        Circle((cx_local, cy_local), radius, ec=color, fc="none", lw=0.5, ls=ls)
                    )
                continue

            from ..core.plotting_utils import get_plot_color, overlay_mask_hatch

            norm = ImageNormalize(vmin=vmin_shared, vmax=vmax_shared)
            cmap = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
            cmap = cmap.with_extremes(bad="none")
            zmask = ~np.isfinite(zoom_image)
            if plot_zero_as_nan:
                zmask |= (np.asarray(zoom_image, dtype=float) == 0.0)
            zoom_disp = np.ma.array(zoom_image, mask=zmask)

            ax_main.imshow(zoom_disp, origin="lower", norm=norm, cmap=cmap, aspect="equal")
            overlay_mask_hatch(ax_main, zmask)
            ax_main.set_xlim(0, zoom_image.shape[1])
            ax_main.set_ylim(0, zoom_image.shape[0])

            cx_local = cx - x_min
            cy_local = cy - y_min
            for radius, color, ls in [
                (ap_size, get_plot_color("aperture_marker"), "-"),
                (annulusIN, get_plot_color("fit"), "--"),
                (annulusOUT, get_plot_color("fit"), "--"),
            ]:
                ax_main.add_patch(
                    Circle(
                        (cx_local, cy_local),
                        radius,
                        ec=color,
                        fc="none",
                        lw=0.6 if color == get_plot_color("fit") else 0.5,
                        ls=ls,
                        zorder=5,
                    )
                )

            # Mark ALL other targets with crosshairs on this panel
            for _ti, (_tcx, _tcy) in enumerate(target_centers):
                if _ti == row_idx:
                    continue
                _tcx_local = _tcx - x_min
                _tcy_local = _tcy - y_min
                # Only mark if within the zoom region
                if 0 <= _tcx_local < zoom_image.shape[1] and 0 <= _tcy_local < zoom_image.shape[0]:
                    _r = fwhm / 2.0
                    ax_main.plot(
                        [_tcx_local - _r, _tcx_local + _r],
                        [_tcy_local, _tcy_local],
                        color=_target_colors[_ti], lw=1.0, alpha=0.8, zorder=10,
                    )
                    ax_main.plot(
                        [_tcx_local, _tcx_local],
                        [_tcy_local - _r, _tcy_local + _r],
                        color=_target_colors[_ti], lw=1.0, alpha=0.8, zorder=10,
                    )
                    _tname = target_names[_ti] if _ti < len(target_names) else f"T{_ti}"
                    ax_main.annotate(
                        _tname, (_tcx_local, _tcy_local + _r + 2),
                        color=_target_colors[_ti], fontsize=6, ha="center", zorder=11,
                    )

            kw = dict(ls=":", color="white", lw=0.5, alpha=0.7)
            ax_main.axvline(cx_local, **kw)
            ax_main.axhline(cy_local, **kw)
            ax_bottom.axvline(cx_local, **kw)
            ax_right.axhline(cy_local, **kw)

            finite = np.isfinite(zoom_image)
            if zoom_mask is not None:
                finite &= ~np.asarray(zoom_mask, dtype=bool)
            # Exclude mask-flagged pixels from the mean (matching the
            # finite-pixel error counts below).
            masked_image = np.where(finite, zoom_image, np.nan)
            hx = np.nanmean(masked_image, axis=0)
            hy = np.nanmean(masked_image, axis=1)
            err2 = np.nan_to_num(
                np.asarray(zoom_error, dtype=float),
                nan=0.0, posinf=0.0, neginf=0.0,
            ) ** 2
            err2 = np.where(finite, err2, 0.0)
            n_col = np.sum(finite, axis=0).astype(float)
            n_row = np.sum(finite, axis=1).astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                hx_err = np.sqrt(np.sum(err2, axis=0)) / np.where(n_col > 0, n_col, np.nan)
                hy_err = np.sqrt(np.sum(err2, axis=1)) / np.where(n_row > 0, n_row, np.nan)

            x_range = np.arange(0, zoom_image.shape[1])
            y_range = np.arange(0, zoom_image.shape[0])

            kw_step = dict(color="dodgerblue", where="mid", lw=0.5, marker=None, markersize=0)
            ax_bottom.step(x_range, hx, **kw_step)
            ax_bottom.fill_between(
                x_range, hx - hx_err, hx + hx_err,
                color="dodgerblue", alpha=0.5, step="mid",
            )
            ax_bottom.step(x_range, hx - hx_err, color="dodgerblue", lw=0.3, alpha=0.7, where="mid")
            ax_bottom.step(x_range, hx + hx_err, color="dodgerblue", lw=0.3, alpha=0.7, where="mid")

            n_y = len(y_range)
            if n_y > 0:
                y_edges_r = np.empty(2 * n_y)
                for i in range(n_y):
                    y_edges_r[2 * i] = i - 0.5 if i > 0 else 0
                    y_edges_r[2 * i + 1] = i + 0.5 if i < n_y - 1 else (n_y - 1)
                ax_right.plot(np.repeat(hy, 2), y_edges_r, color="dodgerblue", lw=0.5)
                ax_right.fill_betweenx(
                    y_range, hy - hy_err, hy + hy_err,
                    color="dodgerblue", alpha=0.5, step="mid"
                )
                ax_right.plot(np.repeat(hy - hy_err, 2), y_edges_r, color="dodgerblue", lw=0.3, alpha=0.7)
                ax_right.plot(np.repeat(hy + hy_err, 2), y_edges_r, color="dodgerblue", lw=0.3, alpha=0.7)

            try:
                ann = CircularAnnulus(
                    (cx, cy), r_in=float(annulusIN), r_out=float(annulusOUT)
                )
                ann_mask = ann.to_mask(method="center")
                bkg_pix = ann_mask.get_values(image)
                bkg_pix = bkg_pix[np.isfinite(bkg_pix)]
                if bkg_pix.size > 0:
                    bkg_level = float(np.median(bkg_pix))
                    kw_bkg = dict(color=get_plot_color("background_level"), lw=0.9, ls="--", alpha=0.95)
                    ax_bottom.axhline(bkg_level, **kw_bkg, marker=None)
                    ax_right.axvline(bkg_level, **kw_bkg, marker=None)
            except Exception:
                pass

            ax_bottom.set_xlabel("X position (pixels)")
            ax_bottom.set_ylabel("Flux [e$^-$]")
            # A horizontal xlabel under the narrow strip overflows it; the
            # unit label runs vertically on the strip's right edge instead.
            ax_right.set_ylabel("Flux [e$^-$]")
            ax_right.yaxis.set_label_position("right")
            ax_bottom.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
            ax_right.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=False))

            # Add legend to the first panel only
            if row_idx == 0:
                from matplotlib.lines import Line2D as _Line2D
                from matplotlib.patches import Patch as _Patch
                _legend_handles = [
                    _Patch(facecolor="none", edgecolor=get_plot_color("aperture_marker"), lw=0.5, label="Aperture"),
                    _Patch(facecolor="none", edgecolor=get_plot_color("fit"), lw=0.5, ls="--", label="Annulus"),
                ]
                for _ti, _tname in enumerate(target_names):
                    _mc = _target_colors[_ti] if _ti < len(_target_colors) else "#17A2B8"
                    _legend_handles.append(
                        _Line2D([0], [0], marker="x", color=_mc,
                                markersize=6, markeredgewidth=1.5,
                                linestyle="None", label=_tname)
                    )
                _n_leg = len(_legend_handles)
                _leg_ncol = 3 if _n_leg >= 8 else (2 if _n_leg >= 5 else 1)
                ax_main.legend(
                    handles=_legend_handles, loc="upper left",
                    frameon=False, fontsize=7, ncol=_leg_ncol,
                    labelcolor="white",
                )

        from ..core.plotting_utils import get_plot_color, get_plot_ext
        save_name = f"Aperture_Target_{base}{get_plot_ext(self.input_yaml)}"
        save_name = os.path.join(write_dir, save_name)
        autophot_sci_axes(fig)
        fig.savefig(save_name, bbox_inches="tight", dpi=150, facecolor=get_plot_color("figure_facecolor"))
        plt.close(fig)
        logger.info(
            "Saved multi-target aperture plot: %s (%d targets)",
            os.path.basename(save_name), n_targets,
        )

    # -----------------------------------------------------------------------
    # Diagnostic plot
    # -----------------------------------------------------------------------

    def _generate_plot(
        self,
        image,
        cutout_center,
        ap_size,
        annulusIN,
        annulusOUT,
        fwhm,
        saveTarget,
        index,
        error=None,
        mask=None,
    ):
        """
        Three-panel diagnostic: main image + right / bottom flux profiles.
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        plt.ioff()
        from ..core.plotting_utils import apply_autophot_mplstyle, get_plot_color, autophot_sci_axes
        apply_autophot_mplstyle()

        fpath = self.input_yaml["fpath"]
        write_dir = os.path.dirname(fpath)
        base = os.path.splitext(os.path.basename(fpath))[0]

        cx, cy = cutout_center

        # FIX 3 & 5: compute zoom bounds arithmetically, not from axes state
        zoom_size = 1.25 * (annulusOUT + fwhm)
        x_min = max(0, int(np.floor(cx - zoom_size)))
        x_max = min(image.shape[1], int(np.ceil(cx + zoom_size)))
        y_min = max(0, int(np.floor(cy - zoom_size)))
        y_max = min(image.shape[0], int(np.ceil(cy + zoom_size)))

        zoom_image = image[y_min:y_max, x_min:x_max]
        zoom_error = (
            error[y_min:y_max, x_min:x_max]
            if error is not None
            else np.zeros_like(zoom_image)
        )
        zoom_mask = (
            mask[y_min:y_max, x_min:x_max]
            if mask is not None
            else None
        )

        # Size the figure from the cutout aspect so the equal-aspect
        # image panel keeps square pixels; the divider carves the 20%
        # side/bottom profiles out of the main cell (cell = 1.2 * main
        # + pad), and the margins hold their tick labels.
        zoom_h_px, zoom_w_px = zoom_image.shape
        ax_h = 3.0
        ax_w = ax_h * (zoom_w_px / max(zoom_h_px, 1))
        pad_in = 0.15
        cell_w = 1.2 * ax_w + pad_in
        cell_h = 1.2 * ax_h + pad_in
        left_in, right_in = 0.70, 0.78
        bottom_in, top_in = 0.85, 0.55
        fig_w = left_in + cell_w + right_in
        fig_h = bottom_in + cell_h + top_in
        fig_w, fig_h = fit_to_pagewidth(fig_w, fig_h)
        fig = plt.figure(figsize=(fig_w, fig_h))
        ax_main = fig.add_axes(
            [
                left_in / fig_w,
                bottom_in / fig_h,
                cell_w / fig_w,
                cell_h / fig_h,
            ]
        )
        divider = make_axes_locatable(ax_main)
        ax_right = divider.append_axes("right", size="20%", pad=0.15, sharey=ax_main)
        ax_bottom = divider.append_axes("bottom", size="20%", pad=0.15, sharex=ax_main)

        ax_main.tick_params(axis="x", labelbottom=False)
        ax_right.tick_params(axis="y", labelleft=False)
        ax_right.yaxis.tick_right()
        ax_right.xaxis.tick_top()
        ax_main.xaxis.tick_top()
        ax_bottom.tick_params(axis="both", labelsize=8)
        ax_right.tick_params(axis="both", labelsize=8)
        ax_bottom.tick_params(axis="x", labelrotation=30)
        # Vertical labels on the 20%-wide strip: tilted ones pile up.
        ax_right.tick_params(axis="x", labelrotation=90)

        # Guard: skip profiles for tiny regions
        if zoom_image.shape[0] < 5 or zoom_image.shape[1] < 5:
            logger.warning(
                f"Zoom region too small for profile plotting: {zoom_image.shape}"
            )
            norm = ImageNormalize(zoom_image, interval=ZScaleInterval())
            cmap = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
            cmap = cmap.with_extremes(bad="none")
            # Use only hardware mask (NaN/inf pixels) for plotting - don't mask out zero-valued pixels
            zmask = ~np.isfinite(zoom_image)
            zoom_disp = np.ma.array(zoom_image, mask=zmask)
            # FIX 1: use cutout-local coordinates for simpler alignment
            ax_main.imshow(
                zoom_disp,
                origin="lower",
                norm=norm,
                cmap=cmap,
                aspect="equal",
            )
            from ..core.plotting_utils import get_plot_color, overlay_mask_hatch
            overlay_mask_hatch(ax_main, zmask)
            ax_main.set_xlim(0, zoom_image.shape[1])
            ax_main.set_ylim(0, zoom_image.shape[0])

            # Convert full-image coordinates to cutout-local coordinates
            cx_local = cx - x_min
            cy_local = cy - y_min

            for radius, color, ls in [
                (ap_size, get_plot_color("aperture_marker"), "-"),
                (annulusIN, get_plot_color("fit"), "--"),
                (annulusOUT, get_plot_color("fit"), "--"),
            ]:
                ax_main.add_patch(
                    Circle((cx_local, cy_local), radius, ec=color, fc="none", lw=0.5, ls=ls)
                )
            from matplotlib.patches import Patch
            fig.legend(
                handles=[
                    Patch(facecolor="none", edgecolor=get_plot_color("aperture_marker"), lw=0.8, label="Aperture"),
                    Patch(facecolor="none", edgecolor=get_plot_color("fit"), lw=0.8, ls="--", label="Annulus"),
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=2,
                fontsize=8,
                frameon=False,
            )
            target_label = base if index == 0 else f"{base}_{index}"
            label = target_label if saveTarget else index
            from ..core.plotting_utils import get_plot_color, get_plot_ext
            _ext = get_plot_ext(self.input_yaml)
            save_name = (
                f"Aperture_Target_{target_label}{_ext}" if saveTarget
                else f"Aperture_Source_{label}{_ext}"
            )
            save_name = os.path.join(write_dir, save_name)
            autophot_sci_axes(fig)
            fig.savefig(save_name, bbox_inches="tight", dpi=150, facecolor=get_plot_color("figure_facecolor"))
            plt.close(fig)
            return

        from ..core.plotting_utils import get_plot_color, overlay_mask_hatch

        norm = ImageNormalize(zoom_image, interval=ZScaleInterval())
        cmap = plt.get_cmap(get_plot_color("image_cmap_alt")).copy()
        cmap = cmap.with_extremes(bad="none")
        plot_zero_as_nan = bool(
            (self.input_yaml.get("plotting") or {}).get("plot_zero_as_nan", True)
        )
        zmask = ~np.isfinite(zoom_image)
        if plot_zero_as_nan:
            zmask |= (np.asarray(zoom_image, dtype=float) == 0.0)
        zoom_disp = np.ma.array(zoom_image, mask=zmask)

        # FIX 1: render zoom cutout without extent for simpler alignment
        ax_main.imshow(
            zoom_disp,
            origin="lower",
            norm=norm,
            cmap=cmap,
            aspect="equal",
        )
        overlay_mask_hatch(ax_main, zmask)
        ax_main.set_xlim(0, zoom_image.shape[1])
        ax_main.set_ylim(0, zoom_image.shape[0])

        # Convert full-image coordinates to cutout-local coordinates
        cx_local = cx - x_min
        cy_local = cy - y_min

        for radius, color, ls in [
            (ap_size, get_plot_color("aperture_marker"), "-"),
            (annulusIN, get_plot_color("fit"), "--"),
            (annulusOUT, get_plot_color("fit"), "--"),
        ]:
            ax_main.add_patch(
                Circle(
                    (cx_local, cy_local),
                    radius,
                    ec=color,
                    fc="none",
                    lw=0.6 if color == get_plot_color("fit") else 0.5,
                    ls=ls,
                    zorder=5,
                )
            )

        kw = dict(ls=":", color="white", lw=0.5, alpha=0.7)
        ax_main.axvline(cx_local, **kw)
        ax_main.axhline(cy_local, **kw)
        ax_bottom.axvline(cx_local, **kw)
        ax_right.axhline(cy_local, **kw)

        # Profiles: NaNs should remain NaNs in the image, but projections should
        # still be well-defined on finite pixels. Use finite counts per row/col
        # to compute mean profiles and propagate uncertainty consistently.
        finite = np.isfinite(zoom_image)
        if zoom_mask is not None:
            finite &= ~np.asarray(zoom_mask, dtype=bool)
        # Exclude mask-flagged pixels from the mean so they cannot bias the
        # profile (matching the finite-pixel error counts below).
        masked_image = np.where(finite, zoom_image, np.nan)
        hx = np.nanmean(masked_image, axis=0)
        hy = np.nanmean(masked_image, axis=1)

        # Variance of the mean profile: Var(mean) = sum(sigma_i^2) / N^2 for finite pixels.
        # Use the image finite mask so masked/no-data pixels do not dilute uncertainties.
        err2 = np.nan_to_num(
            np.asarray(zoom_error, dtype=float),
            nan=0.0, posinf=0.0, neginf=0.0,
        ) ** 2
        err2 = np.where(finite, err2, 0.0)
        n_col = np.sum(finite, axis=0).astype(float)
        n_row = np.sum(finite, axis=1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            hx_err = np.sqrt(np.sum(err2, axis=0)) / np.where(n_col > 0, n_col, np.nan)
            hy_err = np.sqrt(np.sum(err2, axis=1)) / np.where(n_row > 0, n_row, np.nan)

        # Coordinate arrays in cutout-local coordinates
        x_range = np.arange(0, zoom_image.shape[1])
        y_range = np.arange(0, zoom_image.shape[0])

        # Some matplotlib styles set a default marker for lines; explicitly
        # disable markers so projections remain clean.
        kw_step = dict(color="dodgerblue", where="mid", lw=0.5, marker=None, markersize=0)
        ax_bottom.step(x_range, hx, **kw_step)
        ax_bottom.fill_between(
            x_range, hx - hx_err, hx + hx_err,
            color="dodgerblue", alpha=0.5, step="mid",
        )
        ax_bottom.step(x_range, hx - hx_err, color="dodgerblue", lw=0.3, alpha=0.7, where="mid")
        ax_bottom.step(x_range, hx + hx_err, color="dodgerblue", lw=0.3, alpha=0.7, where="mid")

        # Right panel: step() and plot(drawstyle="steps-mid") step along the
        # x-axis (value), but we need stepping along y-axis (coordinate) to
        # match fill_betweenx(step="mid").  Manually construct horizontal step
        # edges so the profile and error envelope align with the fill.
        n_y = len(y_range)
        if n_y > 0:
            y_edges_r = np.empty(2 * n_y)
            for i in range(n_y):
                y_edges_r[2 * i] = i - 0.5 if i > 0 else 0
                y_edges_r[2 * i + 1] = i + 0.5 if i < n_y - 1 else (n_y - 1)
            ax_right.plot(np.repeat(hy, 2), y_edges_r, color="dodgerblue", lw=0.5)
            ax_right.fill_betweenx(
                y_range, hy - hy_err, hy + hy_err,
                color="dodgerblue", alpha=0.5, step="mid"
            )
            ax_right.plot(np.repeat(hy - hy_err, 2), y_edges_r, color="dodgerblue", lw=0.3, alpha=0.7)
            ax_right.plot(np.repeat(hy + hy_err, 2), y_edges_r, color="dodgerblue", lw=0.3, alpha=0.7)

        bias_applied = False
        try:
            ann = CircularAnnulus(
                (cx, cy), r_in=float(annulusIN), r_out=float(annulusOUT)
            )
            ann_mask = ann.to_mask(method="center")
            bkg_pix = ann_mask.get_values(image)
            bkg_pix = bkg_pix[np.isfinite(bkg_pix)]
            if bkg_pix.size > 0:
                bkg_level_raw = float(np.median(bkg_pix))
                enforce_nn = bool(
                    (self.input_yaml.get("photometry") or {}).get(
                        "enforce_nonnegative_local_background", False
                    )
                )
                bkg_level_used = (
                    max(bkg_level_raw, 0.0)
                    if (enforce_nn and np.isfinite(bkg_level_raw))
                    else bkg_level_raw
                )
                kw_bkg = dict(color=get_plot_color("background_level"), lw=0.9, ls="--", alpha=0.95)
                ax_bottom.axhline(bkg_level_used, **kw_bkg, marker=None)
                ax_right.axvline(bkg_level_used, **kw_bkg, marker=None)
                if enforce_nn and np.isfinite(bkg_level_raw) and bkg_level_raw < 0:
                    bias_applied = True
                    kw_bkg_raw = dict(color=get_plot_color("background_level"), lw=0.7, ls=":", alpha=0.8)
                    ax_bottom.axhline(bkg_level_raw, **kw_bkg_raw, marker=None)
                    ax_right.axvline(bkg_level_raw, **kw_bkg_raw, marker=None)
        except Exception:
            pass

        ax_bottom.set_xlabel("X position (pixels)")
        ax_main.set_ylabel("Y position (pixels)")
        ylabel = "Flux [e$^-$] + BIAS" if bias_applied else "Flux [e$^-$]"
        ax_bottom.set_ylabel(ylabel)
        # A horizontal xlabel under the narrow strip overflows it; the unit
        # label runs vertically on the strip's right edge instead.
        ax_right.set_ylabel(ylabel)
        ax_right.yaxis.set_label_position("right")
        ax_bottom.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
        ax_right.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=False))

        from matplotlib.patches import Patch
        fig.legend(
            handles=[
                Patch(facecolor="none", edgecolor=get_plot_color("aperture_marker"), lw=0.8, label="Aperture"),
                Patch(facecolor="none", edgecolor=get_plot_color("fit"), lw=0.8, ls="--", label="Annulus"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            fontsize=8,
            frameon=False,
        )

        target_label = base if index == 0 else f"{base}_{index}"
        label = target_label if saveTarget else index
        from ..core.plotting_utils import get_plot_color, get_plot_ext
        _ext = get_plot_ext(self.input_yaml)
        save_name = (
            f"Aperture_Target_{target_label}{_ext}" if saveTarget
            else f"Aperture_Source_{label}{_ext}"
        )
        save_name = os.path.join(write_dir, save_name)
        autophot_sci_axes(fig)
        fig.savefig(save_name, bbox_inches="tight", dpi=150, facecolor=get_plot_color("figure_facecolor"))
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def interpolate_nans(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Linearly interpolate (and extrapolate) NaN values in *y*.

        Parameters
        ----------
        x, y : array-like

        Returns
        -------
        y_interp : ndarray
        """
        x = np.asarray(x)
        y = np.asarray(y, dtype=float)

        nan_mask = np.isnan(y)
        # BUG FIX: original used `len(nan_indices) == 0` which checks the
        # *length* of the boolean array (always == len(y)), never the count
        # of True entries.  Fixed to `.any()`.
        if not nan_mask.any():
            return y
        # interp1d(kind="linear") requires at least two valid points.
        if int(np.count_nonzero(~nan_mask)) < 2:
            return y

        interp = interp1d(
            x[~nan_mask], y[~nan_mask], kind="linear", fill_value="extrapolate"
        )
        y_out = y.copy()
        y_out[nan_mask] = interp(x[nan_mask])
        return y_out

    # -----------------------------------------------------------------------
    # Optimum aperture radius
    # -----------------------------------------------------------------------

    def measure_optimum_radius(
        self,
        sources: pd.DataFrame,
        plot: bool = True,
        norm_factor: float = 0.8,
        aperture_norm_factor: float = 0.95,
        sigma: float = 5.0,
        background_rms: np.ndarray = None,
        max_radius: float = 3.5,
        stability_threshold: float = 0.2,
        max_tail_excess: float = 0.8,
        min_tail_flux: float = 0.8,
        fwhm_uncertainty: float = 0.5,
        n_jobs: int = None,
        crowded: bool = False,
        mask: np.ndarray = None,
    ):
        """
        Data-driven selection of the aperture radius.

        Two conventions are available via ``photometry.aperture_radius_method``:
        ``'ee'`` (default) delivers the radius at a fixed encircled-energy
        fraction of the median curve of growth; ``'snr'`` delivers the radius
        maximising the expected sky-limited S/N with the noise measured on
        blank apertures (see step 7).

        The default is an EE convention, not an S/N optimum: the delivered radius
        is where the median normalized curve of growth reaches
        ``aperture_norm_factor`` (default 0.95) of the flux inside
        ``max_radius`` (3.5 FWHM).  For a sky-limited point source the
        S/N-maximizing radius is smaller (~0.7-1 FWHM); the EE convention
        trades S/N for a small, stable aperture correction.  A per-frame
        diagnostic logs the S/N-optimal radius for a representative faint
        star.  The EE fractions are tunable via ``optimum_radius_ee_frac``
        and ``optimum_radius_vet_ee_frac``.

        Selection logic
        ---------------
        1. Per-source radii at ``norm_factor`` EE via CoG + SNR guard
           (vetting statistics only; not the delivered radius).
        2. Preliminary global radius = sigma-clipped median of per-source radii.
        3. Concentration gate: require a minimum enclosed-flux fraction at a
           fixed core radius (default 1.7 * FWHM) to reject very broad sources.
        3. Global stability (adaptive): primarily reject contaminated tails
           (profile > 1 + excess) beyond the preliminary global radius.
           Broad but monotonic profiles are retained.
        4. After final optimum_radius is set: apply a gentle final tail screen,
           then keep a minimum number/fraction of best-behaved stars.
           CoG is normalized 0->1 at aperture radius = max_radius (default 3.5 FWHM).
        5. Final global radius = sigma-clipped median of stable sources.
        6. Tail check w.r.t. final optimum (min_tail_flux / max_tail_excess).
        7. EE refinement: delivered radius = radius at *aperture_norm_factor*
           of the median profile (empirical PCHIP, or analytic Moffat
           inversion when ``optimum_radius_use_moffat_cog``).  When
           ``aperture_radius_method='snr'`` the delivered radius instead
           maximises E(r)/sigma(r) on the median profile with sigma(r)
           from blank apertures (``_aperture_noise_curve``), floored at
           ``aperture_snr_min_ee_frac`` EE and ``min_aperture_radius_fwhm``;
           falls back to the EE inversion when the noise curve fails.
        8. optimum_scale = ceil(optimum_radius * fwhm) + 0.5

        Returns
        -------
        (filtered_sources, optimum_radius, optimum_scale)
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        phot_cfg = self.input_yaml.get("photometry", {}) or {}

        def _cfg(key, default, lo, hi):
            """Validated photometry.* knob: fail fast on non-finite, clip to [lo, hi]."""
            v = float(phot_cfg.get(key, default))
            if not np.isfinite(v):
                raise ValueError(
                    f"photometry.{key} must be finite, got "
                    f"{phot_cfg.get(key)!r}"
                )
            return max(lo, min(hi, v))

        # Config overrides for the EE fractions and vetting tolerances; the
        # signature defaults only apply when no config key is present.
        norm_factor = _cfg("optimum_radius_vet_ee_frac", norm_factor, 0.3, 0.98)
        aperture_norm_factor = _cfg(
            "optimum_radius_ee_frac", aperture_norm_factor, 0.5, 0.995
        )
        max_radius = _cfg("optimum_radius_max_radius_fwhm", max_radius, 1.5, 10.0)
        sigma = _cfg("optimum_radius_sigma_clip", sigma, 1.0, 50.0)
        max_tail_excess = _cfg(
            "optimum_radius_max_tail_excess", max_tail_excess, 0.05, 5.0
        )
        min_tail_flux = _cfg(
            "optimum_radius_min_tail_flux", min_tail_flux, 0.0, 1.0
        )

        # Radius-selection convention: "ee" keeps the delivered radius at
        # optimum_radius_ee_frac of the median CoG (status quo); "snr"
        # maximises the expected signal-to-noise ratio E(r)/sigma(r) with
        # sigma(r) measured on blank apertures, falling back to EE if the
        # noise curve cannot be measured.
        radius_method = str(
            phot_cfg.get("aperture_radius_method", "ee")
        ).strip().lower()
        if radius_method not in ("ee", "snr"):
            logger.warning(
                "photometry.aperture_radius_method=%r is not one of "
                "('ee', 'snr'); using 'ee'.",
                phot_cfg.get("aperture_radius_method"),
            )
            radius_method = "ee"

        if not {"x_pix", "y_pix"}.issubset(sources.columns):
            raise ValueError(
                "sources must contain 'x_pix' and 'y_pix' columns."
            )

        # Crowded fields: use a fixed aperture radius of ~1.5 FWHM; a
        # data-driven radius search is unstable or fails outright in very
        # dense regions.  This radius is in FWHM units and can be overridden
        # by `photometry.crowded_optimum_radius_fwhm` in the config.
        if crowded:
            fixed_radius = _cfg("crowded_optimum_radius_fwhm", 1.5, 0.5, 5.0)
            fwhm = float(self.input_yaml["fwhm"])
            optimum_radius = fixed_radius
            optimum_scale = _scale_from_radius(fixed_radius, fwhm)
            logger.info(
                "Crowded field: skipping data-driven optimum-radius search; using fixed aperture radius of %.2f FWHM (%.2f pixels).",
                optimum_radius,
                optimum_radius * fwhm,
            )
            return sources, optimum_radius, optimum_scale

        # Sparse/normal fields: use data-driven optimisation with a slightly
        # larger default fallback radius.
        fallback_radius = 1.7
        optimum_radius = fallback_radius
        optimum_scale = _scale_from_radius(
            fallback_radius, self.input_yaml["fwhm"]
        )

        # ---- SNR pre-filter (slightly relaxed for crowded) ------------------------------------------------
        # Skip entirely when no SNR column is available (e.g. raw finder
        # tables passed from limits.py) rather than raising KeyError.
        snr_min = 3.0 if crowded else 5.0
        if "SNR" in sources.columns:
            sources = sources[(sources["SNR"] > snr_min) & (sources["SNR"] < 10000)].copy()
        else:
            logger.info("No SNR column; skipping optimum-radius SNR pre-filter.")
        sources.reset_index(inplace=True, drop=True)
        n_sources = len(sources)

        if n_sources == 0:
            logger.warning("No sources passed SNR cut. Using default radius/scale.")
            return sources, optimum_radius, optimum_scale

        fwhm = float(self.input_yaml["fwhm"])
        if not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError(f"Invalid FWHM={fwhm}; expected finite and >0.")
        radii_fwhm = np.arange(0.05, max_radius + 1e-9, 0.1)
        radii = radii_fwhm * fwhm
        logger.info(log_step(f"Optimum aperture: {n_sources} sources"))

        sources["optimum_radius"] = np.nan
        sources["mean_slope"] = np.nan
        sources["tail_max_dist_local"] = np.nan
        sources["tail_max_dist_global"] = np.nan
        sources["tail_excess_global"] = np.nan
        sources["stable_beyond_global"] = False
        sources["local_env_std"] = np.nan
        sources["enc_flux_core"] = np.nan
        sources["tail_outer_std"] = np.nan
        sources["tail_outer_slope"] = np.nan

        gain = resolve_gain_e_per_adu(None, self.input_yaml)
        if background_rms is not None:
            # Replace NaN values (chip gaps) with median of finite values.
            _bkg_rms = np.asarray(background_rms, dtype=float)
            if np.any(np.isnan(_bkg_rms)):
                _n_bad = int(np.count_nonzero(~np.isfinite(_bkg_rms)))
                _finite_median = float(np.nanmedian(_bkg_rms))
                _had_finite = np.isfinite(_finite_median) and _finite_median > 0
                if not _had_finite:
                    _finite_median = 1.0
                _bkg_rms = np.where(np.isfinite(_bkg_rms), _bkg_rms, _finite_median)
                _lvl = logging.WARNING if not _had_finite else logging.DEBUG
                logging.getLogger(__name__.rsplit(".", 1)[-1]).log(
                    _lvl,
                    "background_rms: filled %d/%d non-finite pixels with %.6g ADU%s.",
                    _n_bad,
                    int(_bkg_rms.size),
                    _finite_median,
                    "" if _had_finite else " (no finite pixels; fallback floor)",
                )
            _bkg_rms = np.abs(_bkg_rms)
            # Convert both data and bkg_error to electrons so total_error is in e-.
            # Matches the convention used in Aperture.measure() (image_e = image*gain,
            # bkg_error = background_rms_ADU * gain, effective_gain=1).
            _image_e_opt = np.where(
                np.isfinite(self.image), self.image * gain, np.nan
            )
            error = calc_total_error(
                _image_e_opt, _bkg_rms * gain, effective_gain=1
            )
            # The CoG workers run on self.image (ADU), so convert the error
            # map back to ADU: profile_error is normalised by a flux in ADU
            # units and must carry matching units for the SNR guard.
            error = error / gain
        else:
            error = None
        n_jobs = _resolve_n_jobs(n_jobs, half_cpus=False)
        use_moffat_cog = bool(phot_cfg.get("optimum_radius_use_moffat_cog", False))
        moffat_beta = float(
            phot_cfg.get(
                "optimum_radius_moffat_beta",
                phot_cfg.get("psf_init_moffat_beta", 4.765),
            )
        )
        if use_moffat_cog and (not np.isfinite(moffat_beta) or moffat_beta <= 1.0):
            # beta <= 1 makes the Moffat wings integral diverge; the worker
            # clamps silently, so warn here once per call rather than
            # per source inside the pool.
            logger.warning(
                "optimum_radius_moffat_beta=%.4g is invalid for a Moffat "
                "profile (requires beta > 1); per-source values are clamped "
                "to 1.01.",
                moffat_beta,
            )
        logger.info(
            "Optimum-radius CoG mode: %s (moffat_beta=%g)",
            "moffat" if use_moffat_cog else "empirical",
            moffat_beta,
        )

        # ---- Parallel CoG analysis -----------------------------------------
        # With n_jobs=1, run serially in-process: Pool(1) still pays the
        # fork plus a one-time pickle of the full image/error/mask through
        # the initializer, and with the cutout-based worker the serial loop
        # is cheap enough that IPC overhead dominates.
        if n_jobs == 1 or n_sources < NSOURCES:
            args_list = [
                (
                    idx,
                    row["x_pix"],
                    row["y_pix"],
                    fwhm,
                    radii,
                    self.image,
                    error,
                    norm_factor,
                    stability_threshold,
                    use_moffat_cog,
                    moffat_beta,
                    mask,
                )
                for idx, row in sources.iterrows()
            ]
            results = [_optimum_radius_worker(a) for a in args_list]
        else:
            # Broadcast image/error/radii once per worker; only (idx, x, y) is
            # pickled per task.
            chunksize = max(1, len(sources) // (4 * n_jobs))
            try:
                with Pool(
                    processes=n_jobs,
                    initializer=_optimum_radius_init_shared,
                    initargs=(
                        fwhm,
                        radii,
                        self.image,
                        error,
                        norm_factor,
                        stability_threshold,
                        use_moffat_cog,
                        moffat_beta,
                        mask,
                    ),
                ) as pool:
                    results = pool.map(
                        _optimum_radius_worker_shared,
                        [
                            (idx, row["x_pix"], row["y_pix"])
                            for idx, row in sources.iterrows()
                        ],
                        chunksize=chunksize,
                    )
            except Exception:
                logger.error(
                    "Optimum-radius worker pool failed "
                    "(n_jobs=%d, n_sources=%d)",
                    n_jobs,
                    len(sources),
                )
                raise

        # ---- Collect results -----------------------------------------------
        # KEY OPTIMISATION: profiles are already in `results`; no second Pool
        # needed for the plot pass.  Store them here for reuse.
        profiles_map: dict[int, np.ndarray] = {}
        for res in results:
            if res is None:
                continue
            idx = res["idx"]
            sources.at[idx, "optimum_radius"] = res["optimum_radius"]
            sources.at[idx, "mean_slope"] = res["mean_slope"]
            sources.at[idx, "tail_max_dist_local"] = res["tail_max_dist_local"]
            sources.at[idx, "local_env_std"] = res.get("local_env_std", np.nan)
            profiles_map[idx] = res["profile"]

        # ---- Preliminary global radius (no stability cut yet) --------------
        prelim_mask = np.isfinite(sources["optimum_radius"].values) & np.isfinite(
            sources["mean_slope"].values
        )
        if not prelim_mask.any():
            logger.warning("No valid sources for global radius. Using default.")
            return sources.iloc[[]], optimum_radius, optimum_scale

        prelim_r = sources.loc[prelim_mask, "optimum_radius"].to_numpy(float)
        prelim_s = sources.loc[prelim_mask, "mean_slope"].to_numpy(float)

        try:
            cr = sigma_clip(prelim_r, sigma=sigma, stdfunc=mad_std)
            cs = sigma_clip(prelim_s, sigma=sigma, stdfunc=mad_std)
            prelim_keep = ~np.asanyarray(cr.mask) & ~np.asanyarray(cs.mask)
        except Exception:
            prelim_keep = np.ones(len(prelim_r), dtype=bool)

        if not prelim_keep.any():
            logger.warning(
                "Preliminary sigma-clip rejected all sources. Using default."
            )
            return sources.iloc[[]], fallback_radius, optimum_scale

        global_optimum_pre = float(np.nanmedian(prelim_r[prelim_keep]))

        # ---- Global stability filter (tail w.r.t. preliminary radius) -------
        # Key change: avoid rejecting intrinsically broad stars just because
        # their profile is still <1 beyond the preliminary global radius.
        # Use one-sided tail-excess checks (contamination proxy), with adaptive
        # tolerances based on the current epoch's source distribution.
        beyond_global = (radii / fwhm) > global_optimum_pre
        finite_tail_excess = []
        for idx in range(len(sources)):
            prof = profiles_map.get(idx)
            if prof is None or not beyond_global.any():
                continue
            tail_region = prof[beyond_global]
            tmd = float(np.nanmax(np.abs(tail_region - 1.0)))
            tail_excess_global = float(max(0.0, np.nanmax(tail_region) - 1.0))
            sources.at[idx, "tail_max_dist_global"] = tmd
            sources.at[idx, "tail_excess_global"] = tail_excess_global
            if np.isfinite(tail_excess_global):
                finite_tail_excess.append(tail_excess_global)

        # Adaptive upper tolerance: if this epoch is noisier/crowded, avoid
        # over-pruning while still rejecting clear positive-tail contamination.
        if len(finite_tail_excess) > 0:
            tail_excess_arr = np.asarray(finite_tail_excess, float)
            adaptive_tail_excess = float(
                np.nanpercentile(tail_excess_arr, 90) + 0.05
            )
            tail_excess_limit = max(max_tail_excess, adaptive_tail_excess)
        else:
            tail_excess_limit = max_tail_excess
        if tail_excess_limit > max_tail_excess:
            # The tolerance followed the field's own contamination level, so
            # the excess vetting self-disabled - say so in the log rather
            # than letting the relaxed ensemble pass silently.
            logger.warning(
                "Optimum-radius tail-excess vetting relaxed to %.2f "
                "(configured %.2f): the field's CoG tails are broadly "
                "contaminated and the selected ensemble may carry residual "
                "neighbour light.",
                tail_excess_limit,
                max_tail_excess,
            )

        for idx in range(len(sources)):
            te = float(sources.at[idx, "tail_excess_global"])
            ms = float(sources.at[idx, "mean_slope"])
            # ms ~ -0.1 tolerance: a converged-but-noisy profile should not be
            # vetoed for a marginally non-positive inner slope; a genuinely
            # declining CoG (masking/oversubtraction) is still rejected.
            if np.isfinite(te) and np.isfinite(ms) and ms > -0.1 and te <= tail_excess_limit:
                sources.at[idx, "stable_beyond_global"] = True

        stable_mask = sources["stable_beyond_global"].values & np.isfinite(
            sources["optimum_radius"].values
        )
        # Concentration gate to reject very broad sources:
        # require a minimum enclosed-flux fraction within a fixed core radius.
        core_radius_fwhm = _cfg(
            "optimum_radius_core_radius_fwhm", 1.7, 0.5, float(max_radius)
        )
        core_flux_min = _cfg("optimum_radius_core_flux_min", 0.5, 0.05, 0.95)
        radii_fwhm_arr = radii / fwhm
        core_pass_mask = np.zeros(len(sources), dtype=bool)
        for idx in range(len(sources)):
            prof = profiles_map.get(idx)
            if prof is None:
                continue
            try:
                enc_core = float(
                    np.interp(
                        core_radius_fwhm,
                        radii_fwhm_arr,
                        np.asarray(prof, float),
                    )
                )
            except Exception:
                enc_core = np.nan
            sources.at[idx, "enc_flux_core"] = enc_core
            if np.isfinite(enc_core) and enc_core >= core_flux_min:
                core_pass_mask[idx] = True
        stable_mask &= core_pass_mask
        n_core_rej = int(np.count_nonzero(~core_pass_mask & np.isfinite(sources["optimum_radius"].values)))
        if n_core_rej > 0:
            logger.info(
                "Concentration gate rejected %d broad sources (enc_flux(%.2f*FWHM) < %.2f).",
                n_core_rej,
                core_radius_fwhm,
                core_flux_min,
            )

        # Ensure a minimum stable pool: rescue high-SNR, near-global-radius stars
        # when adaptive stability is still too strict.
        min_keep_abs = int(
            _cfg("optimum_radius_min_keep_abs", 8, 3, 10000)
        )
        min_keep_frac = _cfg("optimum_radius_min_keep_frac", 0.25, 0.05, 0.9)
        min_keep = min(n_sources, max(min_keep_abs, int(np.ceil(min_keep_frac * n_sources))))

        if np.count_nonzero(stable_mask) < min_keep:
            candidates = sources[
                np.isfinite(sources["optimum_radius"].values)
                & np.isfinite(sources["mean_slope"].values)
                & core_pass_mask
            ].copy()
            if not candidates.empty:
                # Prefer high SNR and radii close to preliminary global value.
                dr = np.abs(candidates["optimum_radius"].values - global_optimum_pre)
                snr_vals = np.asarray(candidates.get("SNR", pd.Series(np.ones(len(candidates)))), float)
                snr_rank = np.argsort(np.argsort(-snr_vals))
                dr_rank = np.argsort(np.argsort(dr))
                score = snr_rank + dr_rank
                candidates["_score"] = score
                rescue_idx = (
                    candidates.sort_values("_score")
                    .head(min_keep)
                    .index.values
                )
                stable_mask[rescue_idx] = True
                logger.info(
                    "Adaptive rescue kept %d sources for optimum-radius stability (target minimum=%d).",
                    int(np.count_nonzero(stable_mask)),
                    min_keep,
                )

        if not stable_mask.any():
            # Crowded fallback: use median of all preliminary radii (clipped) instead of failing
            if crowded and prelim_mask.any():
                r_clip = np.clip(prelim_r, 0.5, 2.0)
                fallback_from_data = float(np.nanmedian(r_clip))
                if np.isfinite(fallback_from_data):
                    logger.warning(
                        "No globally stable sources; using median of preliminary radii (crowded): %.2f FWHM",
                        fallback_from_data,
                    )
                    optimum_scale = _scale_from_radius(
                        fallback_from_data,
                        self.input_yaml["fwhm"],
                        min_scale=12,
                    )
                    return sources.iloc[[]], fallback_from_data, optimum_scale
            logger.warning("No globally stable sources. Using default.")
            return sources.iloc[[]], fallback_radius, optimum_scale

        # Use all globally stable sources (as many as possible) with a mild
        # sanity cut on radius; no additional behaviour-score culling.
        opt_r_arr = sources.loc[stable_mask, "optimum_radius"].to_numpy(float)
        slopes_arr = sources.loc[stable_mask, "mean_slope"].to_numpy(float)
        kept_indices = np.where(stable_mask)[0]
        profiles = np.array(
            [profiles_map[i] for i in kept_indices if i in profiles_map], dtype=float
        )

        # Keep only reasonable radii but otherwise retain the full stable set.
        min_r_ok = 0.5
        max_r_ok = max_radius
        if len(opt_r_arr) > 0:
            radius_ok = (opt_r_arr >= min_r_ok) & (opt_r_arr <= max_r_ok)
            if radius_ok.any():
                opt_r_arr = opt_r_arr[radius_ok]
                slopes_arr = slopes_arr[radius_ok]
                kept_indices = kept_indices[radius_ok]
                if profiles.size > 0:
                    profiles = profiles[radius_ok]

        logger.info(
            f"Using {len(kept_indices)} sources with stable profiles "
            f"for optimum-radius and PSF selection."
        )

        # ---- Final sigma-clipping ------------------------------------------
        # Gentle clip: only drop extreme radius outliers, keep almost all stable profiles.
        sigma_radius = max(sigma, 10.0)
        try:
            cr_f = sigma_clip(opt_r_arr, sigma=sigma_radius, stdfunc=mad_std)
            final_mask = ~np.asanyarray(cr_f.mask)
        except Exception:
            final_mask = np.ones(len(opt_r_arr), dtype=bool)

        if final_mask.any():
            final_indices = kept_indices[final_mask]
            filtered_sources = sources.iloc[final_indices].copy()
            optimum_radius = float(np.nanmedian(opt_r_arr[final_mask]))
        else:
            logger.warning(
                "Final sigma-clip rejected all stable sources. Using default."
            )
            return sources.iloc[[]], fallback_radius, optimum_scale

        if len(final_indices) < len(kept_indices):
            logger.info(
                "Radius sanity + gentle sigma-clip: %d -> %d sources.",
                len(kept_indices),
                len(final_indices),
            )

        # ---- Tail check w.r.t. final optimum radius -----------------------
        # Gentle final screen: prioritize rejecting positive-tail contamination.
        # Do not strongly penalize broad (still-rising) but otherwise smooth profiles.
        beyond_final = (radii / fwhm) > optimum_radius
        # Snapshot the post-clip pool: the rescue below may only restore
        # sources the noisy tail screen rejected, never sources the radius
        # clip already removed as outliers.
        pre_tail_indices = final_indices.copy()
        if beyond_final.any():
            tail_excess_vals = []
            tail_min_vals = []
            tail_by_idx = {}
            outer_start_fwhm = _cfg(
                "optimum_radius_outer_start_fwhm", 2.2, 0.5, float(max_radius)
            )
            outer_start_fwhm = max(optimum_radius + 0.1, outer_start_fwhm)
            # Keep a minimum tail span: nanstd/gradient on fewer than ~5
            # bins is noise, not a flatness measurement.
            outer_start_fwhm = min(outer_start_fwhm, max_radius - 0.5)
            outer_radii_mask = (radii / fwhm) >= outer_start_fwhm
            for i in final_indices:
                prof = profiles_map.get(i)
                if prof is None:
                    continue
                tail = prof[beyond_final]
                t_min = float(np.nanmin(tail))
                t_excess = float(max(0.0, np.nanmax(tail) - 1.0))
                if np.any(outer_radii_mask):
                    outer_prof = np.asarray(prof[outer_radii_mask], float)
                    outer_r = np.asarray((radii / fwhm)[outer_radii_mask], float)
                    outer_std = float(np.nanstd(outer_prof))
                    if len(outer_prof) > 1 and np.isfinite(outer_prof).all():
                        outer_slope = float(
                            np.nanmean(np.gradient(outer_prof, outer_r))
                        )
                    else:
                        outer_slope = np.nan
                else:
                    outer_std = np.nan
                    outer_slope = np.nan
                sources.at[i, "tail_outer_std"] = outer_std
                sources.at[i, "tail_outer_slope"] = outer_slope
                tail_by_idx[i] = (t_min, t_excess, outer_std, outer_slope)
                if np.isfinite(t_excess):
                    tail_excess_vals.append(t_excess)
                if np.isfinite(t_min):
                    tail_min_vals.append(t_min)

            tail_excess_limit_final = max_tail_excess
            if len(tail_excess_vals) > 0:
                tail_excess_limit_final = max(
                    max_tail_excess,
                    float(np.nanpercentile(np.asarray(tail_excess_vals, float), 90) + 0.05),
                )
            min_tail_flux_final = min_tail_flux
            if len(tail_min_vals) > 0:
                # Keep this permissive to avoid excluding broad stars.
                adaptive_min_tail = float(np.nanpercentile(np.asarray(tail_min_vals, float), 5) - 0.1)
                min_tail_flux_final = min(min_tail_flux, adaptive_min_tail)
            if (
                tail_excess_limit_final > max_tail_excess
                or min_tail_flux_final < min_tail_flux
            ):
                logger.warning(
                    "Final tail-screen tolerances relaxed to the field "
                    "distribution (tail_excess %.2f > %.2f, min_tail_flux "
                    "%.2f < %.2f): CoG vetting is partially self-disabled "
                    "on this field.",
                    tail_excess_limit_final,
                    max_tail_excess,
                    min_tail_flux_final,
                    min_tail_flux,
                )
            # Outer tail should be flat/negligible (no bright source contamination).
            outer_std_max = _cfg("optimum_radius_outer_std_max", 0.05, 0.005, 1.0)
            outer_slope_abs_max = _cfg(
                "optimum_radius_outer_slope_abs_max", 0.03, 0.001, 1.0
            )
            # Undersampled data: the normalised CoG is derived from only a
            # handful of pixels per radius step, so outer-tail statistics are
            # intrinsically noisier; relax the flatness tolerances to avoid
            # discarding genuine stars on a noise-dominated diagnostic.
            _us_thr = _cfg("undersampled_fwhm_threshold", 2.5, 0.5, 50.0)
            if float(fwhm) <= _us_thr:
                _tail_relax = _cfg(
                    "optimum_radius_undersampled_tail_relax", 2.5, 1.0, 10.0
                )
                outer_std_max *= _tail_relax
                outer_slope_abs_max *= _tail_relax
                tail_excess_limit_final += 0.5 * (_tail_relax - 1.0)

            n_pre_tail_screen = len(final_indices)
            still_ok = []
            for i in final_indices:
                if i not in tail_by_idx:
                    still_ok.append(i)
                    continue
                t_min, t_excess, outer_std, outer_slope = tail_by_idx[i]
                outer_ok = (
                    np.isfinite(outer_std)
                    and outer_std <= outer_std_max
                    and np.isfinite(outer_slope)
                    and np.abs(outer_slope) <= outer_slope_abs_max
                )
                if (
                    np.isfinite(t_min)
                    and t_min >= min_tail_flux_final
                    and np.isfinite(t_excess)
                    and t_excess <= tail_excess_limit_final
                    and outer_ok
                ):
                    still_ok.append(i)
            if len(still_ok) < len(final_indices):
                logger.info(
                    "Final tail screen: %d -> %d sources "
                    "(outer_std<=%.3f, |outer_slope|<=%.3f, "
                    "tail_excess<=%.2f, min_tail_flux>=%.2f).",
                    n_pre_tail_screen,
                    len(still_ok),
                    outer_std_max,
                    outer_slope_abs_max,
                    tail_excess_limit_final,
                    min_tail_flux_final,
                )
                final_indices = np.array(still_ok, dtype=int)
                filtered_sources = sources.iloc[final_indices].copy()
                if len(final_indices) > 0:
                    optimum_radius = float(
                        np.nanmedian(
                            sources.loc[final_indices, "optimum_radius"].values
                        )
                    )
                # Enforce minimum retention after final tail screen.
                # Rescue only tail-screen rejects: re-admitting radius-clip
                # outliers here would silently undo the outlier rejection
                # (observed: a broad galaxy-like profile re-entered a 5-star
                # pool when min_keep equalled the pool size).
                if len(final_indices) < min_keep:
                    fallback_candidates = sources.loc[
                        pre_tail_indices[
                            np.isin(
                                pre_tail_indices, np.where(core_pass_mask)[0]
                            )
                        ]
                    ].copy()
                    if not fallback_candidates.empty:
                        snr_vals = np.asarray(
                            fallback_candidates.get(
                                "SNR", pd.Series(np.ones(len(fallback_candidates)))
                            ),
                            float,
                        )
                        dr = np.abs(
                            fallback_candidates["optimum_radius"].values - optimum_radius
                        )
                        rank = np.argsort(np.argsort(-snr_vals)) + np.argsort(
                            np.argsort(dr)
                        )
                        fallback_candidates["_rank"] = rank
                        rescued = (
                            fallback_candidates.sort_values("_rank")
                            .head(min_keep)
                            .index.values
                        )
                        final_indices = np.asarray(rescued, dtype=int)
                        filtered_sources = sources.iloc[final_indices].copy()
                        optimum_radius = float(
                            np.nanmedian(
                                sources.loc[final_indices, "optimum_radius"].values
                            )
                        )
                        logger.info(
                            "Final tail screen was over-restrictive; rescued to %d sources.",
                            len(final_indices),
                        )

        # ---- Optional EE model refinement ----------------------------------
        fine_r, fine_profile, mean_profile = None, None, None
        good_profiles = np.array(
            [profiles_map[i] for i in final_indices if i in profiles_map], dtype=float
        )
        if len(final_indices) > 0 and good_profiles.size > 0:
            try:
                if good_profiles.ndim == 2 and good_profiles.shape[0] > 0:
                    mean_profile = np.nanmedian(good_profiles, axis=0)

                    # Use non-parametric smoothed median profile instead of
                    # parametric model for better representation of the true
                    # curve of growth (handles complex PSF shapes: core + wings).
                    from scipy.interpolate import PchipInterpolator

                    # Fine grid for smooth plotting
                    fine_r = np.linspace(0, radii[-1], 500)

                    # Resample the median profile with PCHIP: unlike an
                    # unconstrained cubic spline it cannot ring or overshoot
                    # between the CoG sample points, so the EE crossing is
                    # found on the data, not on spline artefacts.  The clip +
                    # running maximum then enforce the physical [0,1],
                    # non-decreasing curve.
                    try:
                        ok_bins = np.isfinite(mean_profile) & np.isfinite(radii)
                        if np.count_nonzero(ok_bins) >= 3:
                            fine_profile = PchipInterpolator(
                                radii[ok_bins], mean_profile[ok_bins]
                            )(fine_r)
                            fine_profile = np.clip(fine_profile, 0.0, 1.0)
                            fine_profile = np.maximum.accumulate(fine_profile)
                        else:
                            fine_profile = np.clip(
                                np.interp(fine_r, radii, mean_profile), 0.0, 1.0
                            )
                            fine_profile = np.maximum.accumulate(fine_profile)
                    except Exception:
                        # Fallback to linear interpolation
                        fine_profile = np.interp(fine_r, radii, mean_profile)
                        fine_profile = np.clip(fine_profile, 0.0, 1.0)
                        fine_profile = np.maximum.accumulate(fine_profile)
                    
                    # Refine optimum radius from smoothed profile.  np.interp
                    # silently returns fine_r[-1] if the profile never reaches
                    # aperture_norm_factor -- detect that and warn.
                    r_target_pix = np.nan
                    if radius_method == "snr":
                        _ref_flux = phot_cfg.get(
                            "aperture_snr_reference_flux", None
                        )
                        reference_flux_e = None
                        if _ref_flux is not None:
                            reference_flux_e = float(_ref_flux)
                            if (
                                not np.isfinite(reference_flux_e)
                                or reference_flux_e <= 0
                            ):
                                logger.warning(
                                    "photometry.aperture_snr_reference_flux=%r "
                                    "is not positive; ignoring.",
                                    _ref_flux,
                                )
                                reference_flux_e = None
                        r_target_pix = _snr_optimal_radius_pix(
                            np.where(
                                np.isfinite(self.image),
                                self.image * gain,
                                np.nan,
                            ),
                            gain,
                            fine_r,
                            fine_profile,
                            radii,
                            fwhm,
                            mask,
                            sources[["x_pix", "y_pix"]].to_numpy(float),
                            background_rms,
                            float(phot_cfg.get("annulus_gap_fwhm", 0.75)),
                            float(phot_cfg.get("annulus_width_fwhm", 2.0)),
                            _cfg("aperture_snr_min_ee_frac", 0.6, 0.3, 0.95),
                            _cfg("min_aperture_radius_fwhm", 0.75, 0.0, 3.0),
                            _cfg("aperture_snr_blank_trials", 200, 20, 5000),
                            _cfg("aperture_snr_min_blank", 40, 10, 1000),
                            reference_flux_e,
                            aperture_norm_factor,
                            int(self.input_yaml.get("rng_seed") or 0),
                            logger,
                        )
                        if not (
                            np.isfinite(r_target_pix) and r_target_pix > 0
                        ):
                            logger.warning(
                                "S/N-optimal radius selection failed; "
                                "reverting to EE-%.0f%% selection.",
                                100.0 * aperture_norm_factor,
                            )
                    if not (np.isfinite(r_target_pix) and r_target_pix > 0):
                        if use_moffat_cog:
                            # Invert the analytic Moffat EE at the delivered
                            # fraction so the Moffat path is internally
                            # consistent: the empirical per-star radii are
                            # vetting statistics only and must not leak into the
                            # delivered radius under this flag.
                            _b = max(float(moffat_beta), 1.01)
                            _alpha = float(fwhm) / (
                                2.0 * np.sqrt(2.0 ** (1.0 / _b) - 1.0)
                            )
                            _ee = float(
                                np.clip(aperture_norm_factor, 1e-6, 1 - 1e-6)
                            )
                            with np.errstate(over="ignore", invalid="ignore"):
                                r_target_pix = _alpha * np.sqrt(
                                    (1.0 - _ee) ** (1.0 / (1.0 - _b)) - 1.0
                                )
                        else:
                            r_target_pix = np.interp(
                                aperture_norm_factor, fine_profile, fine_r
                            )
                            if (
                                fine_profile is not None
                                and float(np.nanmax(fine_profile)) < aperture_norm_factor
                            ):
                                logger.warning(
                                    "Median CoG never reaches %.0f%% encircled flux "
                                    "(max=%.3f); optimum radius saturated at the search "
                                    "limit (%.2f FWHM).",
                                    100.0 * aperture_norm_factor,
                                    float(np.nanmax(fine_profile)),
                                    float(radii[-1] / fwhm),
                                )
                    if np.isfinite(r_target_pix) and r_target_pix > 0:
                        optimum_radius = float(r_target_pix / fwhm)
            except Exception as exc:
                log_warning_from_exception(logger, "EE model fit failed", exc)

        # ---- S/N diagnostic -------------------------------------------------
        # The delivered radius is an EE convention, not an S/N optimum.  Put
        # the trade on record: report where the sky-limited S/N maximum sits
        # for a representative faint field star (25th-percentile flux) and
        # what fraction of peak S/N the delivered radius keeps.  Needs the
        # propagated error map and per-source fluxes; skipped quietly when
        # either is unavailable.
        try:
            if (
                radius_method != "snr"
                and mean_profile is not None
                and background_rms is not None
                and "flux_AP" in sources.columns
            ):
                _expt = float(self.input_yaml.get("exposure_time") or np.nan)
                _sky_e = (
                    float(np.nanmedian(np.asarray(background_rms, dtype=float)))
                    * gain
                )
                _f = np.asarray(sources["flux_AP"], dtype=float)
                _f = _f[np.isfinite(_f) & (_f > 0)]
                if (
                    np.isfinite(_expt)
                    and _expt > 0
                    and np.isfinite(_sky_e)
                    and _sky_e > 0
                    and _f.size >= 3
                ):
                    # flux_AP is an e-/s rate; convert to electrons.
                    _f_e = float(np.nanpercentile(_f, 25)) * _expt
                    _r_px = np.asarray(radii, dtype=float)
                    _e_r = np.asarray(mean_profile, dtype=float)
                    _ok = np.isfinite(_e_r) & np.isfinite(_r_px) & (_r_px > 0)
                    if _ok.sum() >= 5:
                        _e_r = np.maximum.accumulate(_e_r[_ok])
                        _r_px = _r_px[_ok]
                        _area = np.pi * _r_px**2
                        # Annulus-estimator noise follows the measure()
                        # convention: SE(bkg)*area with ~4x aperture area
                        # of annulus pixels.
                        _n_ann = np.maximum(4.0 * _area, 10.0)
                        _ann_var = (
                            1.2533 * _sky_e * _area / np.sqrt(_n_ann)
                        ) ** 2
                        _var = _e_r * _f_e + _area * _sky_e**2 + _ann_var
                        _snr = _e_r * _f_e / np.sqrt(np.maximum(_var, 1e-30))
                        _i_opt = int(np.nanargmax(_snr))
                        _snr_del = float(
                            np.interp(optimum_radius * fwhm, _r_px, _snr)
                        )
                        _ratio = _snr_del / max(float(_snr[_i_opt]), 1e-30)
                        logger.info(
                            "Aperture S/N check (25th-percentile field star, "
                            "sky-limited): S/N-optimal radius %.2f FWHM "
                            "(EE %.0f%%) vs delivered %.2f FWHM "
                            "(keeps %.0f%% of peak S/N).",
                            float(_r_px[_i_opt] / fwhm),
                            100.0 * float(_e_r[_i_opt]),
                            float(optimum_radius),
                            100.0 * _ratio,
                        )
        except Exception as exc:
            logger.debug("Aperture S/N diagnostic failed: %s", exc)

        # ---- Optimum scale -------------------------------------------------
        # optimum_radius is in FWHM units; convert to pixels before adding a
        # +2*FWHM margin so PSF-star cutouts retain surrounding context.
        # The +0.5 keeps the half-integer convention used by every other
        # optimum_scale return in this function (callers pass it through
        # odd() to obtain the odd cutout size).
        optimum_scale = _scale_from_radius(
            optimum_radius, fwhm, min_scale=12, pad=2.0
        )

        # ---- Plotting (reuses profiles already in profiles_map) ------------
        if plot:
            # No second Pool - profiles were computed in the analysis pass.
            from ..core.plotting_utils import apply_autophot_mplstyle, autophot_sci_axes
            try:
                apply_autophot_mplstyle()
            except Exception:
                pass

            from ..core.plotting_utils import get_plot_color, get_plot_ext, safe_tight_layout
            save_loc = os.path.join(
                self.input_yaml["write_dir"],
                f'Optimum_Aperture_{self.input_yaml["base"]}{get_plot_ext(self.input_yaml)}',
            )
            fig = plt.figure(figsize=set_size(340, 1.5))
            gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
            ax1 = fig.add_subplot(gs[0])
            ax2 = fig.add_subplot(gs[1], sharex=ax1)

            kept_set = set(final_indices.tolist())
            # Plot all profiles; grey-out rejected ones.
            for idx, prof in profiles_map.items():
                in_kept = idx in kept_set
                if in_kept:
                    ax1.plot(radii / fwhm, prof, color=get_plot_color("hist_primary"), alpha=0.6, lw=0.8)
                else:
                    ax1.plot(radii / fwhm, prof, color=get_plot_color("error_bar"), alpha=0.3, lw=0.5)

            if fine_r is not None:
                ax1.plot(fine_r / fwhm, fine_profile, ls="--", color="black")

            ax1.axvline(
                global_optimum_pre, color="black", ls=":",
            )
            ax1.axvline(optimum_radius, color="black", ls="--",
            )
            # Vertical text labels on the lines, placed at bottom of upper plot
            ax1.text(
                global_optimum_pre, 0.02,
                r"$f_{{enc}}={:.0f}\%$".format(norm_factor * 100),
                rotation=90, va="bottom", ha="right", fontsize=7,
                color="black",
            )
            ax1.text(
                optimum_radius, 0.02,
                (
                    r"$f_{{enc}}={:.0f}\%$".format(aperture_norm_factor * 100)
                    if radius_method == "ee"
                    else "S/N opt"
                ),
                rotation=90, va="bottom", ha="right", fontsize=7,
                color="black",
            )
            ax1.set_ylabel("Normalized Flux")
            plt.setp(ax1.get_xticklabels(), visible=False)

            per_source = (
                sources.loc[list(kept_set), "optimum_radius"].values
                if kept_set
                else np.array([])
            )
            other = sources.loc[
                [i for i in range(len(sources)) if i not in kept_set], "optimum_radius"
            ].values
            all_radii = np.concatenate(
                [np.atleast_1d(per_source), np.atleast_1d(other)]
            )
            all_radii = all_radii[np.isfinite(all_radii)]

            if len(all_radii) > 0:
                # Freedman-Diaconis rule for bin edges (shared between selected/rejected).
                # Constrain to [0, max_radius] since radii are in FWHM units here.
                all_clip = all_radii[(all_radii >= 0.0) & (all_radii <= float(max_radius))]
                if all_clip.size == 0:
                    all_clip = all_radii
                try:
                    bins = np.histogram_bin_edges(all_clip, bins="fd")
                except Exception:
                    # Fallback: simple heuristic that behaves well for small n
                    n_bins = min(25, max(8, int(np.ceil(len(all_radii) / 4))))
                    r_min, r_max = float(np.nanmin(all_radii)), float(np.nanmax(all_radii))
                    r_range = max(r_max - r_min, 0.1)
                    bins = np.linspace(
                        max(0, r_min - 0.02 * r_range),
                        min(max_radius, r_max + 0.02 * r_range),
                        n_bins + 1,
                    )
                n_selected = int(np.count_nonzero(np.isfinite(per_source)))
                n_rejected = int(np.count_nonzero(np.isfinite(other)))
                if len(per_source) > 0:
                    ax2.hist(
                        per_source,
                        bins=bins,
                        facecolor=get_plot_color("hist_primary"),
                        alpha=0.85,
                        label=f"Selected (N={n_selected})",
                        zorder=1,
                    )
                if len(other) > 0:
                    ax2.hist(
                        other,
                        bins=bins,
                        facecolor=get_plot_color("error_bar"),
                        alpha=0.5,
                        label=f"Rejected (N={n_rejected})",
                        zorder=0,
                    )
                ax2.axvline(optimum_radius, color="black", ls="--", label="Final")
                ax2.legend(loc="upper right", frameon=False, fontsize=8)

            ax2.set_xlabel("Aperture Radius [FWHM]")
            ax2.set_ylabel("Count")
            ax1.set_ylim(-0.05, 1.05)
            ax1.set_xlim(-0.05, max_radius + 0.05)

            safe_tight_layout(fig)

            autophot_sci_axes(fig)
            fig.savefig(save_loc, bbox_inches="tight", dpi=150, facecolor=get_plot_color("figure_facecolor"))
            plt.close(fig)

        logger.info(
            f"Returning {len(filtered_sources)} sources, "
            f"optimum radius: {optimum_radius:.2f} * FWHM, "
            f"scale: {optimum_scale}"
        )
        return filtered_sources, optimum_radius, optimum_scale

    # -----------------------------------------------------------------------
    # Aperture correction
    # -----------------------------------------------------------------------

    def compute_aperture_correction(
        self,
        image: np.ndarray,
        sources: pd.DataFrame,
        n_samples: int = 25,
        fwhm: float = None,
        ap_size: float = None,
        max_radius: float = 5.0,
        background_rms: np.ndarray = None,
        plot: bool = True,
        mask: np.ndarray = None,
    ):
        """
        Compute the aperture correction (ap_size -> inf) via Curve of Growth.

        Parameters
        ----------
        image          : 2-D ndarray
        sources        : DataFrame with 'x_pix', 'y_pix', 'flux_AP'
        n_samples      : bright stars to include
        fwhm           : PSF FWHM in pixels (required)
        ap_size        : science aperture radius in pixels (required)
        max_radius     : CoG extent in FWHM units
        background_rms : optional 2-D RMS map
        plot           : save histogram PDF

        Returns
        -------
        (correction, correction_err) : (float, float)  [mag]
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        write_dir = self.input_yaml["write_dir"]
        base_name = self.input_yaml["base"]

        if len(sources) < 5:
            logger.warning("Too few sources [%s] for aperture correction.", len(sources))
            return np.nan, np.nan

        if not {"x_pix", "y_pix", "flux_AP"}.issubset(sources.columns):
            raise ValueError(
                "sources must contain 'x_pix', 'y_pix', and 'flux_AP' columns."
            )

        if fwhm is None or ap_size is None:
            raise ValueError("fwhm and ap_size are required.")
        fwhm = float(fwhm)
        ap_size = float(ap_size)
        if not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError(f"Invalid fwhm={fwhm}; expected finite and >0.")
        if not np.isfinite(ap_size) or ap_size <= 0:
            raise ValueError(f"Invalid ap_size={ap_size}; expected finite and >0.")

        gain = resolve_gain_e_per_adu(None, self.input_yaml)
        phot_cfg = self.input_yaml.get("photometry", {}) or {}
        max_radius = float(
            phot_cfg.get("aperture_correction_max_radius_fwhm", max_radius)
        )
        n_samples = int(
            phot_cfg.get("aperture_correction_n_samples", n_samples)
        )
        radii = np.arange(0.05, max_radius, 0.1) * fwhm
        # Annulus geometry used for the per-star local-sky subtraction, made
        # identical to Aperture.measure() so the measured EE fraction refers
        # to the delivered (annulus-subtracted) flux scale, not raw sums.
        # measure() widens sparse annuli to annulus_min_pixels; the same
        # rule applies here.
        crowded_field = bool(phot_cfg.get("crowded_field", False))
        if crowded_field:
            _gap_f = float(phot_cfg.get("annulus_gap_fwhm", 0.5))
            _wid_f = float(phot_cfg.get("annulus_width_fwhm", 1.5))
        else:
            _gap_f = float(phot_cfg.get("annulus_gap_fwhm", 0.75))
            _wid_f = float(phot_cfg.get("annulus_width_fwhm", 2.0))
        _ann_in = float(np.ceil(ap_size + _gap_f * fwhm))
        _ann_out = float(np.ceil(_ann_in + _wid_f * fwhm))
        _ann_min_pix = int(phot_cfg.get("annulus_min_pixels", 20))
        if np.pi * (_ann_out**2 - _ann_in**2) < _ann_min_pix:
            _ann_out = float(
                np.ceil(np.sqrt(_ann_in**2 + _ann_min_pix / np.pi) + 1)
            )
        _enforce_nn = bool(
            phot_cfg.get("enforce_nonnegative_local_background", False)
        )
        if background_rms is not None:
            # Replace NaN values (chip gaps) with median of finite values.
            _bkg_rms = np.asarray(background_rms, dtype=float)
            if np.any(np.isnan(_bkg_rms)):
                _n_bad = int(np.count_nonzero(~np.isfinite(_bkg_rms)))
                _finite_median = float(np.nanmedian(_bkg_rms))
                _had_finite = np.isfinite(_finite_median) and _finite_median > 0
                if not _had_finite:
                    _finite_median = 1.0
                _bkg_rms = np.where(np.isfinite(_bkg_rms), _bkg_rms, _finite_median)
                _lvl = logging.WARNING if not _had_finite else logging.DEBUG
                logging.getLogger(__name__.rsplit(".", 1)[-1]).log(
                    _lvl,
                    "background_rms: filled %d/%d non-finite pixels with %.6g ADU%s.",
                    _n_bad,
                    int(_bkg_rms.size),
                    _finite_median,
                    "" if _had_finite else " (no finite pixels; fallback floor)",
                )
            _bkg_rms = np.abs(_bkg_rms)
            # Convert both data and bkg_error to electrons (matches Aperture.measure convention).
            _image_e_ac = np.where(
                np.isfinite(image), image * gain, np.nan
            )
            error = calc_total_error(
                _image_e_ac, _bkg_rms * gain, effective_gain=1
            )
            # CurveOfGrowth runs on `image` (ADU) below; keep the error map
            # in matching units.
            error = error / gain
        else:
            error = None

        # Quality gate before ranking by flux: the brightest stars are
        # disproportionately likely to be saturated, blended, or flagged -
        # exactly the ones that bias the correction toward zero.  Gates are
        # conditional on the columns being present (IsolatedSources carries
        # them post-measure; raw tables may not).
        quality = sources.copy()
        if "fail_reason" in quality.columns:
            quality = quality[quality["fail_reason"].fillna("") == ""]
        if "SNR" in quality.columns:
            quality = quality[quality["SNR"] > 20]
        if "stable_beyond_global" in quality.columns:
            quality = quality[quality["stable_beyond_global"].fillna(True)]
        sat_level = self.input_yaml.get("saturate")
        # maxPixel is in e-/s; saturate is in ADU - convert before comparing.
        if (
            sat_level is not None
            and np.isfinite(sat_level)
            and "maxPixel" in quality.columns
        ):
            _exptime = self.input_yaml.get("exposure_time")
            if _exptime is not None and np.isfinite(_exptime) and _exptime > 0:
                peak_adu = quality["maxPixel"] * float(_exptime) / gain
                quality = quality[
                    ~np.isfinite(peak_adu) | (peak_adu < 0.9 * float(sat_level))
                ]
        if len(quality) < 5:
            logger.warning(
                "Quality filtering left only %d sources for aperture "
                "correction; falling back to unfiltered bright-star list.",
                len(quality),
            )
            quality = sources

        selected = quality.sort_values("flux_AP", ascending=False).head(n_samples)
        if len(selected) < max(5, n_samples // 2):
            logger.warning(
                "Aperture correction computed from only %d/%d requested stars "
                "after quality cuts.",
                len(selected),
                n_samples,
            )

        corrections = []
        corr_errs = []
        n_out_of_range = 0
        for _, row in selected.iterrows():
            try:
                sub_image, sub_error, sub_mask, xycen = _cog_cutout(
                    image,
                    error,
                    mask,
                    row["x_pix"],
                    row["y_pix"],
                    float(radii[-1]),
                )
                # Subtract the local annulus median exactly as
                # Aperture.measure() does, so the EE fraction refers to the
                # delivered (annulus-subtracted) flux scale.  Wing light
                # inside the annulus inflates the sky median; folding that
                # into the CoG keeps the correction consistent with the
                # fluxes it bridges.  Falls back to the raw cutout when the
                # annulus is unusable.
                try:
                    _ann = CircularAnnulus(xycen, _ann_in, _ann_out)
                    _am = _ann.to_mask(method="center")
                    _avals = np.asarray(
                        _am.cutout(sub_image), dtype=float
                    )
                    if sub_mask is not None:
                        _mvals = np.asarray(
                            _am.cutout(sub_mask), dtype=float
                        )
                        _avals[_mvals.astype(bool)] = np.nan
                    _avals = _avals[np.isfinite(_avals) & (_avals != 0.0)]
                    if _avals.size >= 10:
                        _clip = sigma_clip(
                            _avals, sigma=4.0, maxiters=3, masked=False
                        )
                        if _clip.size >= 10:
                            _avals = _clip
                        _bkg = float(np.median(_avals))
                        if _enforce_nn:
                            _bkg = max(_bkg, 0.0)
                        sub_image = sub_image - _bkg
                except Exception:
                    pass
                cog = CurveOfGrowth(
                    sub_image,
                    xycen,
                    radii,
                    error=sub_error,
                    mask=sub_mask,
                    method="subpixel",
                )
                cog.normalize()
                # np.interp silently clamps to the profile endpoints when
                # ap_size falls outside the measured radii (e.g. ap_size >
                # max_radius*fwhm -> frac=1 -> correction=0).  Guard instead.
                if not (cog.radii[0] <= ap_size <= cog.radii[-1]):
                    n_out_of_range += 1
                    continue
                # A CoG is physically non-decreasing; enforce monotonicity on
                # the finite bins so a noise dip or masked bin at ap_size
                # cannot perturb the enclosed fraction for this star.
                _fin = np.isfinite(cog.profile)
                if _fin.sum() < 2:
                    continue
                _pmono = np.maximum.accumulate(cog.profile[_fin])
                frac = np.interp(ap_size, cog.radii[_fin], _pmono)
                if 0 < frac <= 1:
                    corrections.append(-2.5 * np.log10(1.0 / frac))
                    # Per-star correction error from the normalized profile
                    # error at the science radius (only meaningful when an
                    # error map was supplied to the CoG).
                    frac_err = (
                        float(
                            np.interp(
                                ap_size,
                                cog.radii[_fin],
                                np.asarray(cog.profile_error)[_fin],
                            )
                        )
                        if error is not None
                        else np.nan
                    )
                    corr_errs.append(
                        (2.5 / np.log(10.0)) * frac_err / frac
                        if np.isfinite(frac_err) and frac_err > 0
                        else np.nan
                    )
            except Exception as exc:
                log_warning_from_exception(logger, "Skipping star", exc)

        if not corrections:
            if n_out_of_range:
                logger.warning(
                    "ap_size=%.2f px lies outside the CoG radius grid "
                    "[%.2f, %.2f] px for %d/%d sampled sources; check "
                    "ap_size against max_radius*fwhm.",
                    ap_size,
                    float(radii[0]),
                    float(radii[-1]),
                    n_out_of_range,
                    len(selected),
                )
            logger.warning("No valid aperture corrections computed.")
            return np.nan, np.nan

        corrections = np.asarray(corrections, dtype=float)

        # Sigma-clip outliers.
        clipped = sigma_clip(
            corrections,
            sigma=3,
            masked=True,
            cenfunc=np.nanmedian,
            stdfunc=mad_std,
        )
        corrections = corrections[~clipped.mask]
        if corrections.size == 0:
            logger.warning("Aperture-correction sigma-clip rejected all stars.")
            return np.nan, np.nan
        correction = float(np.nanmedian(corrections))
        # Use the standard error of the median (SE = 1.858 * MAD / sqrt(N)),
        # not the population std.  The correction is a median estimate, so its
        # uncertainty scales as 1/sqrt(N), not as the scatter itself.
        # Using std overestimates the error when many sources are available
        # (e.g. 25 sources: std ~ 0.05 mag, SE ~ 0.01 mag).
        _n_corr = len(corrections)
        corr_errs = np.asarray(corr_errs, dtype=float)
        # Median per-star correction error: the part of the star-to-star
        # scatter explained by measurement noise.
        expected_noise = (
            float(np.nanmedian(corr_errs))
            if np.isfinite(corr_errs).any()
            else np.nan
        )
        intrinsic_scatter = np.nan
        if _n_corr >= 2:
            _mad_corr = float(median_abs_deviation(corrections, nan_policy="omit"))
            robust_scatter = 1.4826 * _mad_corr
            # Scatter beyond measurement noise is a true star-to-star
            # variation of the correction (PSF shape changes across the
            # field, residual neighbour light).  It does not shrink with
            # the number of stars and is a systematic floor every
            # corrected magnitude inherits; the measurement-noise part
            # still averages down as 1/sqrt(N).
            intrinsic_scatter = (
                float(
                    np.sqrt(max(robust_scatter**2 - expected_noise**2, 0.0))
                )
                if np.isfinite(expected_noise)
                else np.nan
            )
            if np.isfinite(expected_noise) and np.isfinite(intrinsic_scatter):
                correction_err = float(
                    np.hypot(
                        expected_noise / np.sqrt(_n_corr), intrinsic_scatter
                    )
                )
            else:
                # Use the standard error of the median
                # (SE = 1.858 * MAD / sqrt(N)), not the population std.
                correction_err = float(1.858 * _mad_corr / np.sqrt(_n_corr))
            # An identical-corrections ensemble (MAD=0) reports zero error;
            # floor at the quantization level of the CoG grid rather than
            # claiming infinite precision.
            correction_err = max(correction_err, 0.001)
        else:
            # A single star gives no scatter estimate at all - report NaN,
            # not nanstd() = 0.0, which claims a perfectly known correction.
            correction_err = np.nan
            logger.warning(
                "Aperture correction from a single star; error unknown."
            )
        logger.info(
            "Aperture correction: %.3f +/- %.3f (N=%d%s)",
            correction,
            correction_err,
            _n_corr,
            (
                f", intrinsic scatter {intrinsic_scatter:.3f} mag"
                if np.isfinite(intrinsic_scatter)
                else ", SE of median"
            ),
        )

        if plot:
            plt.ioff()
            from ..core.plotting_utils import apply_autophot_mplstyle, get_plot_color, get_plot_ext, safe_tight_layout, autophot_sci_axes
            apply_autophot_mplstyle()
            fig, ax = plt.subplots(figsize=set_size(540, aspect=1.2))
            try:
                be = np.histogram_bin_edges(corrections, bins="fd")
            except Exception:
                be = 15
            ax.hist(corrections, bins=be, alpha=0.7, color=get_plot_color('hist_primary'), edgecolor="black")
            ax.axvline(
                correction, color=get_plot_color("target"), ls="--", label=f"Median: {correction:.3f}"
            )
            ax.set_xlabel("Aperture Correction [mag]")
            ax.set_ylabel("Number of Sources")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      frameon=False, fontsize=8)
            safe_tight_layout(fig)
            png_path = os.path.join(
                write_dir,
                f"Aperture_Correction_{base_name}{get_plot_ext(self.input_yaml)}",
            )
            autophot_sci_axes(fig)
            fig.savefig(
                png_path,
                bbox_inches="tight",
                dpi=150,
                facecolor=get_plot_color("figure_facecolor"),
            )
            plt.close(fig)

        return correction, correction_err
