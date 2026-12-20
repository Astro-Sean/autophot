#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Limiting-magnitude estimation utilities.

Supports background-based limiting estimates and injection/recovery
experiments that inject PSF sources into science cutouts and measure the
detection threshold.
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import os
import sys
import time
import copy
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import pandas as pd


@contextmanager
def _pool_or_serial(n_jobs: int, initializer=None, initargs=()):
    """Yield a ProcessPoolExecutor when n_jobs > 1, else None (serial; avoids fork on HPC).

    ``initializer``/``initargs`` let each worker receive large shared state
    (image cutout, ePSF model, config, RMS map) once at startup instead of
    pickling it into every task.
    """
    if n_jobs <= 1:
        yield None
        return
    with ProcessPoolExecutor(
        max_workers=n_jobs, initializer=initializer, initargs=initargs
    ) as pool:
        yield pool


# Shared per-worker state for injection trials (see _pool_or_serial initargs).
_INJ_CTX: dict = {}


def _injection_init_shared(
    cutout, oversampling, epsf_model, input_yaml, background_rms,
    snr_limit, beta_n, recovery_method, mf_ctx=None,
):
    """ProcessPoolExecutor initializer: stash trial-invariant state per worker."""
    _INJ_CTX.update(
        cutout=cutout,
        oversampling=oversampling,
        epsf_model=epsf_model,
        input_yaml=input_yaml,
        background_rms=background_rms,
        snr_limit=snr_limit,
        beta_n=beta_n,
        recovery_method=recovery_method,
        mf_ctx=mf_ctx,
    )


def _injection_worker_shared(pos_and_flux):
    """Pool entry point: (x, y, F_amp[, expected_flux, seed]) per task."""
    x_inj, y_inj, F_amp = pos_and_flux[:3]
    extra = tuple(pos_and_flux[3:])
    args = (
        x_inj,
        y_inj,
        F_amp,
        _INJ_CTX["cutout"],
        _INJ_CTX["oversampling"],
        _INJ_CTX["epsf_model"],
        _INJ_CTX["input_yaml"],
        _INJ_CTX["background_rms"],
        _INJ_CTX["snr_limit"],
        _INJ_CTX["beta_n"],
        _INJ_CTX["recovery_method"],
    ) + extra
    # Pad the optional (expected_flux, seed) tail so the shared MF-map
    # context lands at its fixed slot -- defaults reproduce the
    # missing-field semantics of _injection_worker.
    if len(args) <= 13:
        if len(args) < 13:
            _pad = (float(F_amp), None)
            args = args + _pad[len(args) - 11 : 2]
        args = args + (_INJ_CTX.get("mf_ctx"),)
    return _injection_worker(args)


def _wls_psf_flux(data, psf1, var, min_pix: int = 10):
    """
    Weighted least-squares fit of ``data ~= flux * psf1 + bkg``.

    Returns (flux, flux_err, reduced_chi2); (nan, nan, nan) on failure or
    too few valid pixels.  The reduced chi2 lets the shared detection gate
    apply the same fit-quality veto the production pipeline uses.
    """
    ok = np.isfinite(data) & np.isfinite(psf1) & np.isfinite(var) & (var > 0)
    n_ok = int(np.count_nonzero(ok))
    if n_ok < min_pix:
        return np.nan, np.nan, np.nan
    w = 1.0 / var[ok]
    a = np.vstack([psf1[ok].ravel(), np.ones(n_ok)])  # (2, N)
    aw = a * w
    m = aw @ a.T  # 2x2
    b = aw @ data[ok].ravel()  # 2,
    # Pseudo-inverse for numerical stability with ill-conditioned matrices
    try:
        cov = np.linalg.pinv(m)
    except Exception:
        return np.nan, np.nan, np.nan
    if not np.all(np.isfinite(cov)):
        return np.nan, np.nan, np.nan
    theta = cov @ b  # (flux, bkg)
    chi2 = np.nan
    dof = n_ok - 2
    if dof > 0:
        resid = data[ok].ravel() - (theta[0] * psf1[ok].ravel() + theta[1])
        chi2 = float(np.sum(w * resid * resid) / dof)
    return float(theta[0]), float(np.sqrt(max(cov[0, 0], 0.0))), chi2


def _logistic_completeness_mle(mags, detected, m_guess=None):
    """
    Fit a logistic completeness curve ``P(det|m) = 1/(1+exp((m - m50)/s))``
    to per-trial Bernoulli outcomes by maximum likelihood.

    Parameters
    ----------
    mags     : (N,) injected instrumental magnitudes (per-trial, not per-bin)
    detected : (N,) bool/0-1 detection outcomes
    m_guess  : optional seed for m50 (defaults to median of `mags`)

    Returns
    -------
    (m50, s) : float, float -- NaN on failure or degenerate input
    """
    x = np.asarray(mags, dtype=float)
    y = np.asarray(detected, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    n_det = float(np.sum(y))
    if x.size < 10 or n_det == 0.0 or n_det == float(x.size):
        return np.nan, np.nan
    if m_guess is None or not np.isfinite(m_guess):
        m_guess = float(np.median(x))

    def nll(theta):
        m50, log_s = theta
        s = np.exp(log_s)
        if not (np.isfinite(s) and s > 0):
            return np.inf
        z = np.clip((x - m50) / s, -60.0, 60.0)
        p = np.clip(1.0 / (1.0 + np.exp(z)), 1e-9, 1.0 - 1e-9)
        return float(-np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    try:
        from scipy.optimize import minimize

        # Bounds keep noisy/sparse data from pushing m50 outside the sampled
        # range or collapsing/inflating the transition width -- a converged
        # but unconstrained fit can land magnitudes away from the data.
        x_lo, x_hi = float(np.min(x)), float(np.max(x))
        bounds = [
            (x_lo - 1.0, x_hi + 1.0),
            (np.log(0.01), np.log(5.0)),
        ]
        best = None
        for s0 in (0.1, 0.3, 1.0):
            r = minimize(
                nll, np.array([float(m_guess), np.log(s0)]),
                method="L-BFGS-B",
                bounds=bounds,
            )
            if r.success and np.all(np.isfinite(r.x)) and (
                best is None or r.fun < best.fun
            ):
                best = r
        if best is None:
            return np.nan, np.nan
        m50, s = float(best.x[0]), float(np.exp(best.x[1]))
        # Reject fits whose crossing lies outside the sampled magnitudes or
        # whose width is implausibly flat/steep for this data.
        if not (x_lo <= m50 <= x_hi):
            return np.nan, np.nan
        return m50, s
    except Exception:
        return np.nan, np.nan


def _logistic_m_at_target(m50: float, s: float, p_target: float) -> float:
    """Magnitude at which logistic completeness equals *p_target*."""
    p = float(np.clip(p_target, 1e-6, 1.0 - 1e-6))
    return float(m50) + float(s) * float(np.log((1.0 - p) / p))


@lru_cache(maxsize=512)
def _flux_for_mag_cached(m: float, counts_ref: float, exposure_time: float) -> float:
    """
    ePSF ``flux`` parameter for instrumental magnitude *m* (cached).

    ``counts_ref`` **must be in e-**: the unit-flux PSF render integrated on
    the recovery method's flux scale (total integral for PSF/EMCEE recovery,
    aperture sum for AP recovery), after multiplying ADU by gain.  The ePSF
    model is built from ADU images, so its raw integrals are in ADU; the
    caller is responsible for multiplying by gain before passing here.

    ``m`` uses the same e-/s convention as ``mag(flux)`` for that method.
    The returned value is the dimensionless PSF flux scale factor such that
    the injected PSF carries exactly ``10^(-0.4*m) * exposure_time`` e- on the
    reference scale (total model flux, or aperture flux, respectively).
    """
    flux_e_per_s = 10.0 ** (-0.4 * m)
    ref_e_in_frame = flux_e_per_s * float(exposure_time)
    if counts_ref <= 0 or not np.isfinite(counts_ref):
        return np.nan
    return ref_e_in_frame / float(counts_ref)


def _combine_limit_errors(err_boot, err_other):
    """Quadrature-combine the site-bootstrap and solver limiting-mag errors.

    Either term may be non-finite (e.g. a logistic/emcee fallback leaves the
    bisection error NaN).  A valid term must never be discarded by an invalid
    one, so each is treated independently; NaN is returned only when both are
    unusable.
    """
    _b = float(err_boot) if np.isfinite(err_boot) else np.nan
    _o = float(err_other) if np.isfinite(err_other) else np.nan
    if np.isfinite(_b) and np.isfinite(_o):
        return float(np.sqrt(_b**2 + _o**2))
    if np.isfinite(_b):
        return _b
    return _o


def _ap_diff_resid(input_yaml: dict) -> float:
    """Residual aperture correction for rescaled diff apertures (mag).

    main.py stores ``aperture_correction_diff_resid`` when the AP radius is
    rescaled to the diff PSF (ZOGY geometric-mean / ForceConv=SCI); AP
    recovery measures through that rescaled aperture, so inst->apparent
    conversions on the diff carry the signed residual.  0.0 when absent.
    (EMCEE recovery is on the PSF total-flux scale and needs no residual;
    EMCEE display annotations that read the aperture flux_AP column do.)
    """
    try:
        v = float((input_yaml or {}).get("aperture_correction_diff_resid", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) else 0.0


# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from astropy.nddata import Cutout2D
from astropy.visualization import ZScaleInterval
from photutils.detection import DAOStarFinder
from photutils.aperture import (
    AperturePhotometry,
    CircularAperture,
    CircularAnnulus,
)

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from ..core.functions import (
    set_size,
    fit_to_pagewidth,
    mag,
    points_in_circum,
    beta_aperture,
    ascii_kv,
    log_result,
    STATUS,
    biweight_sky_sigma,
)
from ..core.detection import decide_detection
from ..core.log_format import table as _log_table
from ..photometry.aperture import (
    Aperture,
    resolve_exposure_time_seconds,
    resolve_gain_e_per_adu,
)
from ..core.plotting_utils import apply_autophot_mplstyle, get_marker_size, get_plot_ext, overlay_mask_hatch, safe_tight_layout, PLOT_COLORS, autophot_sci_axes


def _effective_exposure_seconds(input_yaml: dict) -> float:
    """Exposure time [s]; same rules as ``Aperture.measure`` (required, no default)."""
    return resolve_exposure_time_seconds(None, input_yaml)


def _downsample_psf_flux_conserving(psf_os: np.ndarray, oversampling: int) -> np.ndarray:
    """
    Flux-conserving binning of an oversampled PSF onto detector pixels.

    Same convention as ``Limits._downsample_psf`` (block sum over oversample
    cells).  Used so ePSF oversampling matches photutils / pipeline PSF models.
    """
    osamp = int(oversampling)
    if osamp <= 1:
        return np.asarray(psf_os, dtype=float)
    H_os, W_os = psf_os.shape
    H = H_os // osamp
    W = W_os // osamp
    return (
        psf_os[: H * osamp, : W * osamp]
        .reshape(H, osamp, W, osamp)
        .sum(axis=(1, 3))
    )


def _render_epsf_on_cutout(
    epsf_model,
    height: int,
    width: int,
    x_0: float,
    y_0: float,
    flux: float,
) -> np.ndarray:
    """
    Render the ePSF onto a full ``(height, width)`` detector grid.

    Injected pixels are the model evaluated at detector-pixel centres.
    That is the effective-PSF convention: an ePSF is constructed so that
    ``e(pixel centre)`` equals the observed pixel value, and the pixel
    response is already inside the model.  Integrating the model over each
    pixel would apply the pixel response a second time and inject stars
    measurably broader than real ones (peak ~14% low at effective
    FWHM 1.5 px), while every production fit path (photutils PSFPhotometry,
    the WLS recovery, MCMCFitter) point-samples the model at pixel centres.
    Trials and fits must share one convention or the completeness curve is
    measured against a star shape that does not exist.
    """
    H, W = int(height), int(width)
    gridy, gridx = np.indices((H, W))
    return np.asarray(
        epsf_model.evaluate(
            x=gridx,
            y=gridy,
            flux=float(flux),
            x_0=float(x_0),
            y_0=float(y_0),
        ),
        dtype=float,
    )


def _analytic_psf_for_injection(fwhm: float, oversampling: int | None = None):
    """Build an analytic Moffat ``ImagePSF`` for injection/recovery trials.

    Used when no empirical ePSF model is available (ePSF build failure or too
    few PSF stars): the injection still needs a PSF-shaped stamp even when the
    recovery method is aperture-only.  The input FWHM is an effective width
    (it already includes the detector pixel response), so the continuous
    Moffat is point-sampled on the oversampled grid; convolving with the
    pixel response again would make injected sources systematically wider
    than real ones.  Same Moffat beta and grid conventions as the analytic
    stamps in ``psf.py``, so the model is a drop-in replacement wherever an
    ePSF is expected.

    Parameters
    ----------
    fwhm        : image FWHM in native pixels
    oversampling: ePSF oversampling factor; ``None`` picks 4 for
                  undersampled data (FWHM < 2.5 px), 2 for marginally
                  sampled (FWHM < 4 px), else 1.
    """
    from photutils.psf import ImagePSF

    fwhm = float(fwhm)
    if not np.isfinite(fwhm) or fwhm <= 0:
        return None
    if oversampling is None:
        osamp = 4 if fwhm < 2.5 else (2 if fwhm < 4.0 else 1)
    else:
        osamp = max(1, int(oversampling))
    beta = 4.765
    # gamma in native pixels; grid offsets convert via / osamp.
    gamma = float(fwhm) / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    size_native = int(np.ceil(10.0 * fwhm)) | 1  # odd, >= ~10*FWHM footprint
    size_native = max(size_native, 15)
    n = osamp * size_native
    ctr = (n - 1) / 2.0
    yy, xx = np.indices((n, n))
    rr = np.hypot((xx - ctr) / osamp, (yy - ctr) / osamp)
    kernel_data = (1.0 + (rr / max(float(gamma), 1e-6)) ** 2) ** (-beta)
    total = float(np.nansum(kernel_data))
    if np.isfinite(total) and total > 0:
        kernel_data = kernel_data / total
    # photutils ePSF convention: data sums to prod(oversampling) so that
    # ``evaluate(flux=F)`` renders a source of total flux F.  A unit-sum
    # array would inject stars osamp^2 too faint.
    kernel_data = kernel_data * float(osamp) ** 2
    return ImagePSF(
        data=kernel_data, x_0=ctr, y_0=ctr, oversampling=osamp
    )


# Sigma multiplier passed to ``beta_aperture`` for injection trials and related
# completeness (same n as Connolly-style aperture significance). Keep in sync
# with any code that recomputes aperture beta to match injection (e.g. main.py).
BETA_APERTURE_SIGMA_N = 3.0


def _compute_p_det(df: pd.DataFrame, beta_n: float) -> pd.Series:
    """
    Compute detection probability (beta) for each site.

    Expects ``flux_AP`` and ``noiseSky`` in matching *per-second* units
    (e-/s and e-/s per pixel) as from ``Aperture.measure()``.
    """
    flux_ap = np.asarray(df["flux_AP"].values, dtype=float)
    noise = np.asarray(df["noiseSky"].values, dtype=float)
    area = np.asarray(df["area"].values, dtype=float)
    valid = (
        np.isfinite(flux_ap) & (flux_ap > 0)
        & np.isfinite(noise) & (noise > 0)
        & np.isfinite(area) & (area > 0)
    )
    result = np.zeros(len(df), dtype=float)
    if valid.any():
        result[valid] = beta_aperture(
            n=beta_n,
            flux_aperture=flux_ap[valid],
            sigma=noise[valid],
            npix=area[valid],
            noise_factor=(
                np.asarray(df["noise_factor"].values, dtype=float)[valid]
                if "noise_factor" in df.columns
                else 1.0
            ),
        )
    return pd.Series(result, index=df.index)


# ===========================================================================
# Module-level worker functions
# ===========================================================================
# Workers must live at module scope so pickle (used by multiprocessing) can
# find them by name.  Instance methods cannot be pickled on all platforms.


def _fake_aperture_worker(args):
    """
    Draw *n_trials* random fake apertures from unmasked background pixels and
    return their summed flux.

    Parameters
    ----------
    args : tuple
        (cutout_e, includ_zip, aperture_area, n_trials, seed)
        cutout_e      - gain-scaled cutout (2-D ndarray)
        includ_zip    - (N, 2) array of valid (row, col) background pixel coords
        aperture_area - number of pixels per synthetic aperture
        n_trials      - number of apertures to draw in this chunk
        seed          - RNG seed for reproducibility
    """
    cutout_e, includ_zip, aperture_area, n_trials, seed = args
    rng = np.random.default_rng(seed)
    # Sample pixel indices with replacement so every trial is independent.
    idx = rng.integers(
        0, len(includ_zip), size=(n_trials, aperture_area), endpoint=False
    )
    return np.nansum(cutout_e[includ_zip[idx, 0], includ_zip[idx, 1]], axis=1)


def _recovered_detection_flags(
    flux,
    err,
    F_amp,
    snr_thresh,
    lim_cfg,
    *,
    phot_cfg=None,
    gates=None,
    do_aperture_only=False,
):
    """
    Recompute the ``_injection_worker`` detection gate for scaled errors.

    The worker's gate is ``decide_detection`` (the production selection
    function) plus positivity/error-validity (and the optional flux-ratio)
    cuts.  Given the per-trial recovered fluxes, errors, and gate extras,
    this rebuilds the flag under ``err * scale`` without rerunning
    photometry -- e.g. err scaled by the empirical calibration factor so the
    injection gate matches the calibrated S/N used by the real detection
    flag.

    ``gates`` is the per-trial list of gate extras returned by
    ``_injection_worker`` (``snr``, ``snr_ap``, ``flux_psf``, ``flux_ap``,
    ``chi2``, ``flux_err_stat``, ``flux_err_sys``).  When ``gates`` or
    ``phot_cfg`` is None the legacy S/N-only gate is applied (kept for
    callers that never stored extras).
    """
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(
            np.isfinite(flux) & np.isfinite(err) & (err > 0),
            flux / err,
            np.nan,
        )
    ok = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if bool(lim_cfg.get("recovery_require_positive_flux", True)):
        ok = ok & (flux > 0)
    ratio = lim_cfg.get("recovery_max_flux_ratio", 0.0)
    try:
        ratio = float(ratio)
    except (TypeError, ValueError):
        ratio = 0.0
    if ratio > 0 and np.isfinite(F_amp) and float(F_amp) > 0:
        ok = ok & (np.abs(flux) <= ratio * abs(float(F_amp)))
    use_absolute_snr = bool(lim_cfg.get("recovery_use_absolute_snr", False))

    if phot_cfg is None or gates is None:
        # Legacy gate: S/N threshold only (no decide_detection fields).
        if use_absolute_snr:
            snr_gate = np.abs(snr) >= float(snr_thresh)
        else:
            snr_gate = np.isfinite(snr) & (snr >= float(snr_thresh))
        return np.asarray(ok & snr_gate, dtype=bool)

    # Full gate: mirror the worker's decide_detection call with the S/N
    # recomputed under the scaled error.  The AP-rescue S/N uses the
    # method-consistent scaling: for aperture recovery the aperture error
    # carries the same scale factor; for PSF recovery the uncal factor
    # applies only to the PSF columns, so the aperture S/N stays raw.
    flags = np.zeros(len(flux), dtype=bool)
    for i in range(len(flux)):
        if not ok[i]:
            continue
        g = gates[i]
        if not isinstance(g, dict):
            continue
        snr_i = snr[i]
        if use_absolute_snr:
            snr_i = np.abs(snr_i)
        snr_ap_i = snr_i if do_aperture_only else g.get("snr_ap", np.nan)
        det_out = {
            "snr": snr_i,
            "snr_ap": snr_ap_i,
            "flux_psf": g.get("flux_psf", np.nan),
            "flux_ap": g.get("flux_ap", np.nan),
            "reduced_chi2": g.get("chi2", np.nan),
        }
        # MF-map statistics stored by the worker: the map legs of
        # decide_detection see the same fields as the fresh trial.
        for _mk in (
            "mf_map_snr",
            "mf_map_pfalse",
            "mf_map_nvalid",
            "mf_map_neff",
            "mf_map_zcal",
            "mf_map_pfalse_lo",
            "mf_map_pfalse_hi",
        ):
            if _mk in g:
                det_out[_mk] = g[_mk]
        inverted = not bool(lim_cfg.get("recovery_require_positive_flux", True))
        try:
            flags[i] = bool(
                decide_detection(
                    det_out,
                    phot_cfg,
                    float(snr_thresh),
                    bool(do_aperture_only),
                    inverted,
                )
            )
        except Exception:
            flags[i] = False
    return np.asarray(flags, dtype=bool)


def _scale_error_with_systematics(total_err, stat_err, scale: float):
    """Scale only the exercised statistical component of a mixed error.

    ``total_err`` may already contain systematic terms (for example an
    uncorrected subtraction flux scale).  ``stat_err`` is the component the
    injection trial actually exercised.  The returned error is

        sqrt((stat_err * scale)^2 + max(total_err^2 - stat_err^2, 0)).

    This preserves the systematic term instead of multiplying it by the
    statistical calibration factor.
    """
    total = np.asarray(total_err, dtype=float)
    stat = np.asarray(stat_err, dtype=float)
    sys_var = np.clip(total**2 - stat**2, 0.0, None)
    out = np.sqrt(stat**2 * float(scale) ** 2 + sys_var)
    return np.where(np.isfinite(total) & np.isfinite(stat), out, total)


def _recovery_systematic_flux_err(input_yaml: dict, flux: float) -> float:
    """Systematic flux error the real detection SNR carries.

    The injected-trial S/N gate must answer the same question the
    detection decision asks of a real source.  main.py folds the SFFT
    kernel-model fraction, the flux-scale discrepancy, and the LPI
    background-infill floor into the measured flux errors; without the
    same terms the recovered S/N is optimistic and the reported
    limiting magnitude is deeper than a real source could reach.
    """
    if not np.isfinite(flux):
        return np.nan
    frac = 0.0
    for key in ("psf_kernel_model_err_frac", "flux_scale_discrep_frac"):
        try:
            frac = np.hypot(
                frac, max(float(input_yaml.get(key, 0.0) or 0.0), 0.0)
            )
        except (TypeError, ValueError):
            continue
    sys_err = abs(float(flux)) * frac
    try:
        lpi_err = float(input_yaml.get("_lpi_extra_flux_err_for_limits", np.nan))
    except (TypeError, ValueError):
        lpi_err = np.nan
    if np.isfinite(lpi_err) and lpi_err > 0:
        sys_err = np.hypot(sys_err, lpi_err)
    return float(sys_err)


def _analytic_depth_at_target(
    cutout,
    cx,
    cy,
    epsf_model,
    background_rms,
    input_yaml,
    snr_limit,
    recovery_method,
    counts_ref,
    exposure_time,
    aperture_radius_pix=None,
    err_scale: float = 1.0,
):
    """Analytic (noise-model) depth at the target position.

    Solves ``F* = snr_limit * sigma(F*)`` with the same variance model the
    injection recovery gate uses: ``background_rms`` + source Poisson
    (gain) + the empirical noise factor + the systematic error budget
    (``_recovery_systematic_flux_err``).  For PSF/EMCEE the statistic is
    the fixed-centroid flux+background WLS estimator; for AP it is the
    aperture sum with the measured ``flux_AP_err`` at this pixel.
    ``err_scale`` multiplies the statistical terms so the bound describes
    the calibrated S/N gate when the empirical uncertainty factor was
    applied to trials.  This is the zero-Monte-Carlo bound the injection
    experiment should reproduce when trials are faithful -- a large gap
    flags trial/production mismatch rather than real depth.  Returns the
    limiting instrumental magnitude (float) or NaN.
    """
    try:
        method = (
            str(recovery_method).strip().upper()
            if recovery_method is not None
            else "AP"
        )
        phot_cfg = input_yaml.get("photometry") or {}
        fwhm_px = float(input_yaml.get("fwhm", 3.0))
        t = float(snr_limit) if snr_limit is not None else 3.0
        if not (np.isfinite(t) and t > 0):
            return np.nan
        try:
            gain = float(resolve_gain_e_per_adu(None, input_yaml))
        except (TypeError, ValueError):
            gain = np.nan
        gain = gain if np.isfinite(gain) and gain > 0 else np.nan
        exptime = float(exposure_time) if exposure_time is not None else np.nan
        if not (np.isfinite(exptime) and exptime > 0):
            return np.nan
        es = float(err_scale)
        if not (np.isfinite(es) and es > 0):
            es = 1.0

        # Noise factor + aperture error at the target pixel, from the same
        # Aperture.measure operator the trials use.
        ap = Aperture(input_yaml=input_yaml, image=np.asarray(cutout, dtype=float))
        mres = ap.measure(
            sources=pd.DataFrame(
                {"x_pix": [float(cx)], "y_pix": [float(cy)]}
            ),
            plot=False,
            background_rms=background_rms,
            verbose=0,
        )
        nf = (
            float(mres["noise_factor"].iloc[0])
            if "noise_factor" in mres.columns
            else 1.0
        )
        if not (np.isfinite(nf) and nf > 1.0):
            nf = 1.0

        def _sig_sys(f):
            try:
                s = _recovery_systematic_flux_err(input_yaml, f)
            except Exception:
                s = np.nan
            return s if np.isfinite(s) and s > 0 else 0.0

        if method == "AP":
            # Aperture statistic: measured sky+annulus error at F ~ 0, plus
            # the source Poisson term F * EE / exptime (e-/s units) inflated
            # by the empirical noise factor.
            ap_err0 = float(mres["flux_AP_err"].iloc[0])
            if not (np.isfinite(ap_err0) and ap_err0 > 0):
                return np.nan
            try:
                _ar = (
                    float(aperture_radius_pix)
                    if aperture_radius_pix is not None
                    else float(np.sqrt(float(mres["area"].iloc[0]) / np.pi))
                )
                psf_unit = _render_epsf_on_cutout(
                    epsf_model,
                    int(cutout.shape[0]),
                    int(cutout.shape[1]),
                    float(cx),
                    float(cy),
                    1.0,
                )
                yy, xx = np.indices(psf_unit.shape)
                _ap_mask = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2 <= _ar * _ar
                _tot = float(np.nansum(psf_unit))
                ee = (
                    float(np.nansum(psf_unit[_ap_mask])) / _tot
                    if _tot > 0
                    else 1.0
                )
                ee = float(np.clip(ee, 0.05, 1.0))
            except Exception:
                ee = 1.0
            # Iterate F = t * sigma(F); the Poisson term is small for
            # faint, sky-dominated sources so this converges in 2-3 steps.
            f = t * ap_err0
            for _ in range(8):
                var = (
                    (ap_err0 * es) ** 2
                    + (f * ee / exptime) * (nf * es) ** 2
                    + _sig_sys(f) ** 2
                )
                f_new = t * float(np.sqrt(var))
                if not np.isfinite(f_new) or f_new <= 0:
                    return np.nan
                if abs(f_new - f) <= 1e-4 * f_new:
                    f = f_new
                    break
                f = f_new
            if not (np.isfinite(f) and f > 0):
                return np.nan
            return float(mag(f))

        # PSF/EMCEE statistic: fixed-centroid WLS on the stamp the worker
        # uses.  Var(flux) for the 2-param [psf, const] fit is
        # (M^-1)_00 = Sum(w) / det(M), M = Sum w [[p^2, p], [p, 1]].
        scale = float(phot_cfg.get("psf_fit_shape_vfaint_scale_fwhm", 2.0))
        half = int(np.ceil(max(3.0, scale * fwhm_px)))
        ny, nx = np.asarray(cutout).shape
        x1 = max(0, int(np.floor(cx)) - half)
        x2 = min(nx, int(np.floor(cx)) + half + 2)
        y1 = max(0, int(np.floor(cy)) - half)
        y2 = min(ny, int(np.floor(cy)) + half + 2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return np.nan
        psf1 = _render_epsf_on_cutout(
            epsf_model, y2 - y1, x2 - x1, float(cx - x1), float(cy - y1), 1.0
        )
        stamp_data = np.asarray(cutout[y1:y2, x1:x2], dtype=float)
        if background_rms is not None:
            rms = np.asarray(background_rms[y1:y2, x1:x2], dtype=float)
            var0 = np.maximum(rms * rms, 0.0)
        else:
            sig = biweight_sky_sigma(stamp_data)
            if not np.isfinite(sig) or sig <= 0:
                sig = (
                    float(np.nanstd(stamp_data))
                    if np.isfinite(stamp_data).any()
                    else np.nan
                )
            var0 = np.full_like(psf1, max(sig * sig, 0.0), dtype=float)

        def _wls_sig(f):
            var = var0.copy()
            if np.isfinite(gain):
                # Poisson term on the would-be observed pixel (control +
                # injected model), matching the fits' calc_total_error
                # convention clip(observed, 0)/gain.  A model-only term
                # under-counts at real-flux sites and, with the Scorr-bkg
                # map (which has clip(control,0)/gain removed), would
                # report a shallower sigma than the fits.
                var = var + np.clip(stamp_data + f * psf1, 0.0, None) / gain
            ok = np.isfinite(var) & np.isfinite(psf1) & (var > 0)
            if int(np.count_nonzero(ok)) < 10:
                return np.nan
            w = 1.0 / var[ok]
            p = psf1[ok].ravel()
            sw = float(np.sum(w))
            swp = float(np.sum(w * p))
            swpp = float(np.sum(w * p * p))
            det = swpp * sw - swp * swp
            if not (np.isfinite(det) and det > 0):
                return np.nan
            return float(np.sqrt(sw / det))

        sig0 = _wls_sig(0.0)
        f = t * sig0 if np.isfinite(sig0) else np.nan
        if not np.isfinite(f) or f <= 0:
            return np.nan
        for _ in range(8):
            sig_f = _wls_sig(f)
            if not np.isfinite(sig_f):
                return np.nan
            f_new = t * float(np.hypot(sig_f * nf * es, _sig_sys(f)))
            if not np.isfinite(f_new) or f_new <= 0:
                return np.nan
            if abs(f_new - f) <= 1e-4 * f_new:
                f = f_new
                break
            f = f_new
        # Model-amplitude units -> total flux rate (e-/s) for the
        # instrumental-magnitude convention.
        f_rate = f * float(counts_ref) / exptime
        if not (np.isfinite(f_rate) and f_rate > 0):
            return np.nan
        return float(mag(f_rate))
    except Exception:
        return np.nan


def _trial_mf_stats(
    z_frame,
    stamp,
    stamp_offset,
    rms,
    kernel,
    x_eval,
    y_eval,
    *,
    r_in,
    r_out,
    mask=None,
    stamp_mask=None,
    edge=0,
    min_valid=50,
    scan_radius=0.0,
    resel_area=1.0,
    factor=None,
):
    """Matched-filter scan-map statistics for one injection trial.

    The MF scan statistic is linear in the data: the trial image is
    ``frame + stamp``, so the trial significance map is
    ``z_frame + z_stamp``.  ``z_stamp`` is the injected stamp's own
    matched-filter map, evaluated on the enlarged map cutout by the same
    ``matched_filter_snr_map`` used in production -- identical kernel
    normalisation, inverse-variance weighting, and reduced-support
    handling -- so the stamp's kernel-smeared wings enter the null
    annulus exactly as a real source's would.  When the frame map carried
    the coherent astrometric-noise term, ``factor`` (its
    sqrt(den2/noise2) de-weight map on the same enlarged cutout) rescales
    the stamp's z contribution so trials sample the same statistic --
    ``z_frame`` itself is left untouched because the de-weight is already
    inside it.

    Parameters
    ----------
    z_frame      : (Ny, Nx) enlarged cutout of the frame's MF map.
    stamp        : (ny, nx) injected stamp in *image-cutout* pixel
                   coordinates (``psf_img``; zero at masked pixels).
    stamp_offset : (dx, dy) shift mapping image-cutout pixels onto the
                   map-cutout grid (integer-valued in practice: both
                   cutouts share the same full-frame centre).
    rms          : enlarged RMS cutout matching ``z_frame``, a positive
                   scalar fallback, or None (no weights -> no stats).
    kernel       : raw matched-filter kernel (sum-normalised internally,
                   as ``matched_filter_snr_map`` does).
    x_eval, y_eval : evaluation position in *map-cutout* coordinates
                   (the position the trial flux was recovered at).
    r_in, r_out, mask, edge, min_valid, scan_radius, resel_area :
        forwarded to ``map_target_stats`` with production semantics.
    stamp_mask   : the stamp map's bad-pixel support when it covers the
                   map cutout -- the hardware/invalid mask only (no
                   source exclusions), matching the production ``mask=``
                   argument to ``matched_filter_snr_map``.
    factor       : (Ny, Nx) map of the frame's astrometric de-weight
                   factor, or None (stamp contributes at full weight).  A
                   shape mismatch is a caller bug - raises ValueError.

    Returns
    -------
    dict or None
        The ``map_target_stats`` result, or None when the stamp's z
        contribution cannot be formed (degenerate kernel, missing/shape-
        mismatched weights, stamp outside the map cutout).
    """
    from ..photometry.mf_map import map_target_stats, matched_filter_snr_map

    zf = np.asarray(z_frame, dtype=np.float64)
    st = np.asarray(stamp, dtype=np.float64)
    if zf.ndim != 2 or st.ndim != 2:
        return None
    ny_m, nx_m = zf.shape
    dx_i = int(round(float(stamp_offset[0])))
    dy_i = int(round(float(stamp_offset[1])))
    y0 = max(0, dy_i)
    x0 = max(0, dx_i)
    y1 = min(ny_m, dy_i + st.shape[0])
    x1 = min(nx_m, dx_i + st.shape[1])
    if y1 <= y0 or x1 <= x0:
        return None
    placed = np.zeros_like(zf)
    sub = st[y0 - dy_i : y1 - dy_i, x0 - dx_i : x1 - dx_i]
    placed[y0:y1, x0:x1] = np.where(np.isfinite(sub), sub, 0.0)
    if rms is None:
        return None
    s = np.asarray(rms, dtype=np.float64)
    if s.ndim == 0:
        sig = float(s)
        if not (np.isfinite(sig) and sig > 0):
            return None
        s_use = sig
    elif s.shape != zf.shape:
        return None
    else:
        s_use = s
    # The stamp's own map uses the same hardware/invalid support mask as
    # production when available, so masked pixels do not contribute stamp
    # signal that the frame map could never see there.
    _stamp_mask = None
    if stamp_mask is not None and np.shape(stamp_mask) == zf.shape:
        _stamp_mask = np.asarray(stamp_mask, dtype=bool)
    z_stamp, _amp_stamp, _kh_stamp = matched_filter_snr_map(
        placed, s_use, kernel, mask=_stamp_mask
    )
    zs = np.asarray(z_stamp, dtype=np.float64)
    if factor is not None:
        _fc = np.asarray(factor, dtype=np.float64)
        if _fc.shape != zf.shape:
            raise ValueError(
                f"factor shape {_fc.shape} != map shape {zf.shape}"
            )
        zs = zs * np.where(np.isfinite(_fc), _fc, 0.0)
    z_trial = zf + zs
    return map_target_stats(
        z_trial,
        x_eval,
        y_eval,
        r_in=r_in,
        r_out=r_out,
        mask=mask,
        edge=edge,
        min_valid=min_valid,
        scan_radius=scan_radius,
        resel_area=resel_area,
    )


# Rejection reasons a trial can return in the gate-extras slot as
# ``{"_reject": <reason>}`` so consumers can separate "the site itself is
# unusable" from "the photometry ran but produced nothing".  The site
# reasons mean the position lies on masked/invalid pixels; "fit_failed"
# means the method fit ran and returned a non-finite result.
_INJ_REJECT_FLAG = "_reject"
_INJ_SITE_REJECT_REASONS = frozenset(
    {"invalid_psf_support", "invalid_stamp", "no_noise"}
)


def _psf_support_invalid_fraction(psf_img, invalid):
    """Fraction of the ePSF's significant support on invalid pixels.

    The support is where ``|psf_img|`` exceeds 1% of its peak, not the
    whole cutout -- a cutout can have few invalid pixels overall but all
    concentrated under the PSF.  ``invalid`` is the boolean invalid-pixel
    map of the cutout the PSF was rendered on.
    """
    psf_abs = np.abs(psf_img)
    psf_peak = (
        float(np.nanmax(psf_abs)) if np.any(np.isfinite(psf_abs)) else 0.0
    )
    if psf_peak > 0:
        psf_support = psf_abs > (0.01 * psf_peak)
        psf_support &= np.isfinite(psf_abs)
        n_support = int(np.count_nonzero(psf_support))
        if n_support > 0:
            return (
                int(np.count_nonzero(psf_support & invalid)) / n_support
            )
        return 1.0
    return float(np.sum(invalid)) / float(invalid.size)


def _injection_worker(args):
    """
    Inject a scaled PSF at a jittered position and attempt recovery.

    Parameters
    ----------
    args : tuple
        (x_inj, y_inj, F_amp, cutout, oversampling,
         epsf_model, input_yaml, background_rms,
         snr_limit, beta_n, recovery_method)
        Optionally followed by (expected_recovered_flux, seed, mf_ctx):
        ``expected_recovered_flux`` is the recovered quantity the flux-ratio
        gate compares against (the model amplitude for PSF/EMCEE, the
        aperture rate in e-/s for AP); ``seed`` drives the per-task source
        Poisson draw and keeps trials reproducible.  ``mf_ctx`` is the
        trial-invariant matched-filter map context dict built by
        ``get_injected_limit`` (enlarged z-map/RMS/mask cutouts, kernel,
        image->map coordinate offsets, annulus/scans parameters); when
        present the trial also exercises the shared gate's matched-filter
        map rescue leg and map-FAP veto (see ``_trial_mf_stats``).

    Returns
    -------
    (detection_flag, beta_p, recovered_flux, recovered_flux_err, error,
     gate_extras)
        ``error`` is None for normal outcomes (including legitimate site
        rejections) and a short ``"Type: message"`` string when an unexpected
        exception aborted the trial -- so systematic failures are visible to
        the caller instead of masquerading as non-detections.  Trials
        rejected before the detection gate return ``gate_extras`` as
        ``{_INJ_REJECT_FLAG: <reason>}`` instead of the usual gate fields:
        site reasons in ``_INJ_SITE_REJECT_REASONS`` mark unusable
        positions (masked/invalid pixels) rather than fitter failures.
    """
    (
        x_inj,
        y_inj,
        F_amp,
        cutout,
        oversampling,
        epsf_model,
        input_yaml,
        background_rms,
        snr_limit,
        beta_n,
        recovery_method,
    ) = args[:11]
    # Trailing optional fields: expected recovered flux (unit-consistent
    # gate reference), a per-task RNG seed for the source Poisson draw,
    # and the shared MF-map context (None when no frame map exists).
    expected_flux = float(args[11]) if len(args) > 11 else float(F_amp)
    seed = args[12] if len(args) > 12 else None
    mf_ctx = args[13] if len(args) > 13 else None
    if not isinstance(mf_ctx, dict):
        mf_ctx = None

    try:
        ny, nx = cutout.shape
        psf_img = _render_epsf_on_cutout(
            epsf_model, ny, nx, x_inj, y_inj, F_amp
        )
        # Preserve no-data regions (NaNs) end-to-end.
        # - Never inject flux into invalid pixels.
        # - Never replace NaNs with finite fill values (keeps diagnostics honest
        #   and avoids bias near chip gaps / bands).
        invalid = ~np.isfinite(cutout)
        if np.any(invalid):
            # Reject site if >10% of the PSF's significant support falls on
            # invalid pixels -- recovery would be biased by missing flux.
            invalid_fraction = _psf_support_invalid_fraction(psf_img, invalid)
            if invalid_fraction > 0.1:
                return (
                    False,
                    0.0,
                    np.nan,
                    np.nan,
                    None,
                    {_INJ_REJECT_FLAG: "invalid_psf_support"},
                )
            psf_img = np.asarray(psf_img, dtype=float)
            psf_img[invalid] = 0.0

        lim_cfg_inj = input_yaml.get("limiting_magnitude") or {}

        # Optional PSF-mismatch stress test: convolve the injected stamp
        # with a Gaussian of sigma = frac * FWHM so the "true" star differs
        # from the ePSF the recovery template assumes.  Matched-template
        # injection/recovery cannot see the completeness loss real stars
        # suffer from ePSF error (build scatter, spatial variation,
        # regularization); a nonzero frac measures that loss instead of
        # assuming it away.  Default 0 keeps the idealized matched-template
        # semantics.
        _mism_frac = float(
            lim_cfg_inj.get("inject_psf_mismatch_fwhm_frac", 0.0) or 0.0
        )
        if (
            np.isfinite(_mism_frac)
            and _mism_frac > 0
            and float(np.nansum(psf_img)) > 0
        ):
            from scipy.ndimage import gaussian_filter

            _sig_m = _mism_frac * float(input_yaml.get("fwhm", 3.0))
            _pre_sum = float(np.nansum(psf_img))
            psf_img = gaussian_filter(psf_img, sigma=_sig_m, mode="constant")
            _post_sum = float(np.nansum(psf_img))
            if np.isfinite(_post_sum) and _post_sum > 0:
                psf_img = psf_img * (_pre_sum / _post_sum)
            if np.any(invalid):
                psf_img = np.asarray(psf_img, dtype=float)
                psf_img[invalid] = 0.0

        # Realize the injected source's own shot noise: without it the
        # completeness transition is artificially sharp because only the
        # sky noise fluctuates.  The increment keeps the expected value
        # (poisson(lam) - lam has zero mean), so the deterministic amp
        # calibration is preserved while bright-source trials scatter
        # correctly.  Seeded per task for reproducibility.
        if bool(lim_cfg_inj.get("inject_source_poisson_noise", True)):
            try:
                gain_inj = float(resolve_gain_e_per_adu(None, input_yaml))
            except (TypeError, ValueError):
                gain_inj = np.nan
            if np.isfinite(gain_inj) and gain_inj > 0:
                rng_inj = np.random.default_rng(seed)
                psf_e = np.clip(psf_img * gain_inj, 0.0, None)
                psf_img = psf_img + (rng_inj.poisson(psf_e) - psf_e) / gain_inj

        new_img = cutout + psf_img
        if np.any(invalid):
            new_img = np.asarray(new_img, dtype=float)
            new_img[invalid] = np.nan

        # All-NaN image: nothing to measure.
        n_finite = int(np.count_nonzero(np.isfinite(new_img)))
        if n_finite == 0:
            return (
                False,
                0.0,
                np.nan,
                np.nan,
                None,
                {_INJ_REJECT_FLAG: "invalid_stamp"},
            )

        # Compute beta using the canonical aperture-based formalism (n=3) so
        # beta thresholds remain comparable across runs/methods.
        ap = Aperture(input_yaml=input_yaml, image=new_img)
        trial_df = pd.DataFrame({"x_pix": [x_inj], "y_pix": [y_inj]})
        mres = ap.measure(
            sources=trial_df, plot=False, background_rms=background_rms, verbose=0
        )

        # noiseSky is per-pixel RMS; beta_aperture multiplies by sqrt(npix)
        # internally. Beta is diagnostic only -- the detection gate is S/N.
        noise_sky = float(mres["noiseSky"].iloc[0])
        flux_ap = float(mres["flux_AP"].iloc[0])
        area_px = float(mres["area"].iloc[0])

        if not (np.isfinite(noise_sky) and noise_sky > 0):
            return (
                False,
                0.0,
                np.nan,
                np.nan,
                None,
                {_INJ_REJECT_FLAG: "no_noise"},
            )

        beta_p = beta_aperture(
            n=beta_n,
            flux_aperture=flux_ap,
            sigma=noise_sky,
            npix=area_px,
            noise_factor=(
                float(mres["noise_factor"].iloc[0])
                if "noise_factor" in mres.columns
                else 1.0
            ),
        )

        # Recovery decision is S/N-only. Beta is still returned for optional
        # diagnostics/plots and backwards compatibility with existing outputs.
        method = str(recovery_method).strip().upper() if recovery_method is not None else "AP"
        snr_val = np.nan
        flux_hat = np.nan
        flux_err = np.nan
        chi2_hat = np.nan
        # Position the flux is recovered at (image-cutout coords): the
        # injected position unless a centroid search/MCMC refit moves it.
        # The MF-map trial statistics are evaluated at this position.
        rec_x = float(x_inj)
        rec_y = float(y_inj)
        # Aperture S/N and the empirical correlated-noise factor from the
        # same Aperture.measure call that gates AP recovery: the shared
        # detection gate needs the real AP fields (not aliases of the PSF
        # values) so its consistency/fallback checks can actually fire.
        snr_ap = float(mres["SNR"].iloc[0]) if "SNR" in mres.columns else np.nan
        noise_factor_ap = (
            float(mres["noise_factor"].iloc[0])
            if "noise_factor" in mres.columns
            else 1.0
        )
        if not (np.isfinite(noise_factor_ap) and noise_factor_ap > 1.0):
            noise_factor_ap = 1.0
        if method == "PSF":
            try:
                # Fast PSF-flux estimate using weighted least squares on a local stamp.
                phot_cfg = input_yaml.get("photometry") or {}
                fwhm_px = float(input_yaml.get("fwhm", 3.0))
                scale = float(phot_cfg.get("psf_fit_shape_vfaint_scale_fwhm", 2.0))
                half = int(np.ceil(max(3.0, scale * fwhm_px)))

                ny, nx = new_img.shape
                x0i = float(x_inj)
                y0i = float(y_inj)
                x1 = max(0, int(np.floor(x0i)) - half)
                x2 = min(nx, int(np.floor(x0i)) + half + 2)
                y1 = max(0, int(np.floor(y0i)) - half)
                y2 = min(ny, int(np.floor(y0i)) + half + 2)

                data = np.asarray(new_img[y1:y2, x1:x2], dtype=float)
                # The fit template is the CLEAN ePSF re-rendered at the
                # injected position -- never the injected stamp itself.
                # inject_source_poisson_noise realizes the source's own
                # shot noise inside psf_img, so a template cut from that
                # stamp is correlated with the data: the fit partially
                # absorbs the very noise it is being tested against,
                # inflating the recovered S/N by ~5-25% near the gate and
                # reporting a deeper-than-real limit.  A real PSF fit never
                # gets to fit the photon lumps.
                psf1 = _render_epsf_on_cutout(
                    epsf_model,
                    y2 - y1,
                    x2 - x1,
                    float(x0i - x1),
                    float(y0i - y1),
                    1.0,
                )
                # Fit PSF flux plus a constant background: data ~= flux*psf1 + bkg.
                # Absorbs any local mean shift (including a uniform bias) without
                # forcing background=0 or trusting an annulus estimate.
                # Variance model (same image units as `data`):
                #   var ~= background_rms^2 + source_poisson + readnoise^2
                # Understating var would make the recovered S/N optimistic.
                if background_rms is not None:
                    rms = np.asarray(background_rms[y1:y2, x1:x2], dtype=float)
                    var = np.maximum(rms * rms, 0.0)
                else:
                    sig = biweight_sky_sigma(data)
                    if not np.isfinite(sig) or sig <= 0:
                        sig = (
                            float(np.nanstd(data))
                            if np.isfinite(data).any()
                            else np.nan
                        )
                    var = np.full_like(data, max(sig * sig, 0.0), dtype=float)

                # Optional Poisson + read-noise contributions (conservative defaults).
                lim_cfg = input_yaml.get("limiting_magnitude") or {}
                include_poisson = bool(lim_cfg.get("psf_snr_include_poisson", True))
                include_readnoise = bool(lim_cfg.get("psf_snr_include_readnoise", True))

                gain_e_per_adu = float(resolve_gain_e_per_adu(None, input_yaml))
                gain_e_per_adu = gain_e_per_adu if np.isfinite(gain_e_per_adu) and gain_e_per_adu > 0 else np.nan

                if include_poisson and np.isfinite(gain_e_per_adu) and gain_e_per_adu > 0:
                    # Poisson term on the realized stamp (control + injected
                    # star + realized shot noise), matching the fits'
                    # calc_total_error convention clip(observed, 0)/gain --
                    # the same term the MCMC path re-adds on the stamp via
                    # _recompute_noise_variance.  A model-only term
                    # under-counts at real-flux sites and, with the
                    # Scorr-bkg map (which has clip(control,0)/gain removed),
                    # makes trials systematically easier than delivered fits.
                    var = var + np.clip(data, 0.0, None) / gain_e_per_adu

                # Read noise is already included in background_rms (from
                # the Background2D biweight-scale RMS) and in the fallback
                # nanstd.  Do NOT add it again -- that double-counts it
                # (same fix as BUG 131 in psf.py and aperture.py).
                _ = bool(lim_cfg.get("psf_snr_include_readnoise", True))  # kept for config compat

                var = np.maximum(var, 1e-30)

                flux_hat, flux_err, chi2_hat = _wls_psf_flux(data, psf1, var)
                if np.isfinite(flux_err) and flux_err > 0:
                    # Use signed S/N: a negative flux_hat (source on sky hole)
                    # must NOT pass the detection threshold >= snr_limit > 0.
                    snr_val = float(flux_hat) / flux_err

                # Optional free-centroid recovery: re-fit the flux on a small
                # grid of centroid offsets and keep the best (max signed) S/N.
                # This approximates a blind *detection* limit rather than forced
                # photometry at the exact injected position -- the found-peak S/N
                # is what a real detection pipeline would measure.  Disabled by
                # default (forced-photometry semantics, faster, and matches the
                # known-position upper-limit definition).
                if bool(lim_cfg.get("recovery_fit_centroid", False)):
                    search_r = float(lim_cfg.get("recovery_centroid_search_px", 1.0))
                    search_step = float(lim_cfg.get("recovery_centroid_search_step", 0.5))
                    search_r = max(0.0, min(search_r, 5.0))
                    search_step = max(0.25, min(search_step, search_r if search_r > 0 else 1.0))
                    if search_r > 0:
                        offs = np.arange(-search_r, search_r + 0.5 * search_step,
                                         search_step)
                        best_snr = snr_val if np.isfinite(snr_val) else -np.inf
                        best_dx = 0.0
                        best_dy = 0.0
                        for dx in offs:
                            for dy in offs:
                                try:
                                    psf1_d = _render_epsf_on_cutout(
                                        epsf_model, y2 - y1, x2 - x1,
                                        float(x0i + dx - x1),
                                        float(y0i + dy - y1),
                                        1.0,
                                    )
                                    fh, fe, c2 = _wls_psf_flux(data, psf1_d, var)
                                    if np.isfinite(fe) and fe > 0 and np.isfinite(fh):
                                        s_d = fh / fe
                                        if s_d > best_snr:
                                            best_snr = s_d
                                            best_dx = float(dx)
                                            best_dy = float(dy)
                                            flux_hat, flux_err = fh, fe
                                            chi2_hat = c2
                                except Exception:
                                    continue
                        if np.isfinite(best_snr):
                            snr_val = best_snr
                            rec_x = x0i + best_dx
                            rec_y = y0i + best_dy
                # Correlated-noise correction: the WLS variance assumes
                # independent pixels.  The pipeline's empirical noise factor
                # (measured from empty-aperture scatter on this image) already
                # corrects the AP path via Aperture.measure; without it the
                # PSF trial S/N is optimistic on resampled/subtracted images.
                if np.isfinite(flux_err) and flux_err > 0 and noise_factor_ap > 1.0:
                    flux_err = float(flux_err) * noise_factor_ap
                    if np.isfinite(flux_hat):
                        snr_val = float(flux_hat) / flux_err
                # Mirror the production error scaling (psf.py): the formal
                # error is multiplied by sqrt(max(reduced_chi2, 1)) clipped
                # to [1, 10] before the detection S/N is formed.  Without it
                # the trial gate is optimistic exactly where the fit
                # mismatch is already visible in chi2.
                if (
                    np.isfinite(chi2_hat)
                    and np.isfinite(flux_err)
                    and flux_err > 0
                ):
                    _chi2_sc = float(
                        np.clip(np.sqrt(max(chi2_hat, 1.0)), 1.0, 10.0)
                    )
                    if _chi2_sc > 1.0:
                        flux_err = float(flux_err) * _chi2_sc
                        if np.isfinite(flux_hat):
                            snr_val = float(flux_hat) / flux_err
            except Exception:
                snr_val = np.nan
                flux_err = np.nan
        elif method == "EMCEE":
            # Slow PSF photometry recovery via the same MCMCFitter as the main
            # PSF pipeline. Run serial (n_jobs=1) at the get_injected_limit
            # level: trials are expensive and models may not pickle cleanly.
            try:
                from ..photometry.psf import MCMCFitter

                phot_cfg = input_yaml.get("photometry") or {}
                fwhm_px = float(input_yaml.get("fwhm", 3.0))
                scale = float(phot_cfg.get("psf_fit_shape_vfaint_scale_fwhm", 2.0))
                half = int(np.ceil(max(6.0, scale * fwhm_px)))

                ny, nx = new_img.shape
                x0i = float(x_inj)
                y0i = float(y_inj)
                x1 = max(0, int(np.floor(x0i)) - half)
                x2 = min(nx, int(np.floor(x0i)) + half + 2)
                y1 = max(0, int(np.floor(y0i)) - half)
                y2 = min(ny, int(np.floor(y0i)) + half + 2)

                stamp = np.asarray(new_img[y1:y2, x1:x2], dtype=float)
                # Stamp-local coordinates; model is shifted to match below.
                gx, gy = np.meshgrid(np.arange(stamp.shape[1]), np.arange(stamp.shape[0]))

                # Do not force background=0: background offsets are already
                # handled by the Aperture-based local background treatment and
                # absorbed into the PSF flux posterior.

                rms_stamp = None
                if background_rms is not None:
                    rms_stamp = np.asarray(background_rms[y1:y2, x1:x2], dtype=float)
                    rms_stamp = np.abs(rms_stamp)

                model = epsf_model.copy()
                # Stamp-local injection position.
                model.x_0.value = float(x0i - x1)  # stamp-local
                model.y_0.value = float(y0i - y1)  # stamp-local
                model.flux.value = float(F_amp)

                # Centroid bound; tight because the injection position is known.
                raw_delta = phot_cfg.get("emcee_delta", None)
                delta_px = float(raw_delta) if raw_delta is not None else 1.0

                fitter = MCMCFitter(
                    nwalkers=int(phot_cfg.get("emcee_nwalkers", 20)),
                    nsteps=int(phot_cfg.get("emcee_nsteps", 5000)),
                    delta=float(delta_px),
                    burnin_frac=float(phot_cfg.get("emcee_burnin_frac", 0.3)),
                    thin=int(phot_cfg.get("emcee_thin", 10)),
                    adaptive_tau_target=int(phot_cfg.get("emcee_adaptive_tau_target", 50)),
                    min_autocorr_N=int(phot_cfg.get("emcee_min_autocorr_N", 100)),
                    batch_steps=int(phot_cfg.get("emcee_batch_steps", 100)),
                    jitter_scale=float(phot_cfg.get("emcee_jitter_scale", 0.01)),
                    use_nddata_uncertainty=True,
                    gain=float(resolve_gain_e_per_adu(None, input_yaml)),
                    readnoise=float(input_yaml.get("read_noise", 0.0)),
                    background_rms=rms_stamp,
                )

                fitted = fitter(
                    model,
                    gx,
                    gy,
                    stamp,
                    use_nddata_uncertainty=True,
                )

                try:
                    pnames = list(fitted.param_names)
                    i_flux = pnames.index("flux")
                    flux_hat = float(fitted.parameters[i_flux])
                    flux_err = float(getattr(fitted, "stds", np.full_like(fitted.parameters, np.nan))[i_flux])
                    # Fitted centroid (stamp-local -> image-cutout coords)
                    # when the model carries position parameters.
                    if "x_0" in pnames and "y_0" in pnames:
                        _fx0 = float(fitted.parameters[pnames.index("x_0")])
                        _fy0 = float(fitted.parameters[pnames.index("y_0")])
                        if np.isfinite(_fx0) and np.isfinite(_fy0):
                            rec_x = float(x1) + _fx0
                            rec_y = float(y1) + _fy0
                    # Same correlated-noise correction as the PSF path: the
                    # posterior width assumes independent pixel noise.
                    if (
                        np.isfinite(flux_err)
                        and flux_err > 0
                        and noise_factor_ap > 1.0
                    ):
                        flux_err = float(flux_err) * noise_factor_ap
                    # Reduced chi2 on the stamp: production scales the formal
                    # error by clip(sqrt(max(chi2,1)), 1, 10) and the shared
                    # detection gate vets on chi2 - both are missing without
                    # this.  Evaluate the fitted model and reduce
                    # sum(resid^2/var)/dof over finite pixels.
                    try:
                        _mod = np.asarray(fitted(gx, gy), float)
                        _resid = stamp - _mod
                        _vv = (
                            rms_stamp**2
                            if rms_stamp is not None
                            else np.full(stamp.shape, np.nanvar(stamp))
                        )
                        # Match the WLS-path variance model: sky/read noise
                        # plus the source Poisson term in image units.
                        _g = resolve_gain_e_per_adu(None, input_yaml)
                        if np.isfinite(_g) and _g > 0:
                            _vv = _vv + np.maximum(_mod, 0.0) / float(_g)
                        _okc = (
                            np.isfinite(_resid)
                            & np.isfinite(_vv)
                            & (_vv > 0)
                        )
                        _dof = int(np.count_nonzero(_okc)) - len(
                            fitted.parameters
                        )
                        if _dof > 0 and int(np.count_nonzero(_okc)) >= 10:
                            chi2_hat = float(
                                np.sum(_resid[_okc] ** 2 / _vv[_ok]) / _dof
                            )
                            _chi2_sc = float(
                                np.clip(np.sqrt(max(chi2_hat, 1.0)), 1.0, 10.0)
                            )
                            if (
                                _chi2_sc > 1.0
                                and np.isfinite(flux_err)
                                and flux_err > 0
                            ):
                                flux_err = float(flux_err) * _chi2_sc
                    except Exception:
                        pass
                    if np.isfinite(flux_hat) and np.isfinite(flux_err) and flux_err > 0:
                        snr_val = float(flux_hat) / flux_err  # signed, consistent with PSF path
                except Exception:
                    snr_val = np.nan
                    flux_err = np.nan
            except Exception:
                snr_val = np.nan
                flux_err = np.nan

        # For PSF / EMCEE methods we require method-consistent S/N.
        # Do not silently fall back to AP S/N here, which can make limits too deep.
        if method in ("PSF", "EMCEE"):
            recovered_flux = flux_hat if np.isfinite(flux_hat) else np.nan
            recovered_flux_err = flux_err if np.isfinite(flux_err) else np.nan
            if not np.isfinite(snr_val):
                # WLS/MCMC fit failed (e.g. too few valid stamp pixels, or a
                # site near a chip gap where the PSF stamp is bigger than the
                # aperture disk used for site filtering). Conservative
                # non-detection; ideally such sites are rejected upstream.
                return (
                    False,
                    beta_p,
                    recovered_flux,
                    recovered_flux_err,
                    None,
                    {_INJ_REJECT_FLAG: "fit_failed"},
                )
        else:
            # AP recovery: aperture S/N is the method-consistent detection statistic.
            if not np.isfinite(snr_val):
                try:
                    snr_val = float(mres["SNR"].iloc[0])
                except Exception:
                    return (
                        False,
                        beta_p,
                        np.nan,
                        np.nan,
                        None,
                        {_INJ_REJECT_FLAG: "fit_failed"},
                    )
            recovered_flux = float(mres["flux_AP"].iloc[0])
            try:
                recovered_flux_err = float(mres["flux_AP_err"].iloc[0])
            except Exception:
                recovered_flux_err = np.nan

        effective_snr_limit = float(snr_limit) if snr_limit is not None else 3.0

        # --- Detection criterion for positive-source injection-recovery ---
        #
        # Only positive sources are injected (F_amp > 0), so a detection
        # requires a positive recovered flux with S/N >= threshold. A
        # negative flux with high |S/N| is an opposite-sign noise
        # fluctuation, not a detection. Keep the positive-flux requirement
        # enabled for science and difference images alike.
        #
        # recovery_use_absolute_snr controls only the S/N sign convention
        # (signed vs |SNR|); it is independent of the flux-sign requirement.
        lim_cfg_det = input_yaml.get("limiting_magnitude") or {}

        # Mirror the systematic error budget the real target carries
        # (kernel-model fraction, flux-scale discrepancy, LPI floor).  Without
        # it injected trials clear the S/N gate more easily than a real source
        # of the same brightness and the limit reads deeper than the pipeline
        # can actually detect.
        _recovered_flux_err_stat = recovered_flux_err
        _sys_err = _recovery_systematic_flux_err(input_yaml, recovered_flux)
        if (
            np.isfinite(_sys_err)
            and _sys_err > 0
            and np.isfinite(recovered_flux_err)
            and recovered_flux_err > 0
        ):
            recovered_flux_err = float(np.hypot(recovered_flux_err, _sys_err))
            if np.isfinite(recovered_flux):
                snr_val = float(recovered_flux) / recovered_flux_err

        # The same budget applies to the aperture S/N used by the shared
        # gate: production folds it into flux_AP_err, so the AP-rescue and
        # flux-consistency branches inside decide_detection must see the
        # systematic-inclusive S/N here too.  Skipping it would let trials
        # rescue sources the real pipeline rejects (overly deep limit).
        try:
            _fae = (
                float(mres["flux_AP_err"].iloc[0])
                if "flux_AP_err" in mres.columns
                else np.nan
            )
            _sys_ap = _recovery_systematic_flux_err(input_yaml, flux_ap)
            if (
                np.isfinite(flux_ap)
                and np.isfinite(_fae)
                and _fae > 0
                and np.isfinite(_sys_ap)
                and _sys_ap > 0
            ):
                snr_ap = float(flux_ap) / float(np.hypot(_fae, _sys_ap))
        except Exception as _ap_sys_exc:
            # If the AP systematic fold fails, the AP-rescue gate sees a
            # smaller error than production applies -> optimistic rescues.
            # Log rather than swallow so the asymmetry is diagnosable.
            logger.debug(
                "AP systematic-error fold skipped for injected trial: %s",
                _ap_sys_exc,
            )

        use_absolute_snr = bool(lim_cfg_det.get("recovery_use_absolute_snr", False))
        require_positive_flux = bool(
            lim_cfg_det.get("recovery_require_positive_flux", True)
        )

        # 1-2. S/N and flux gates: evaluated by the SAME selection function
        #    the production pipeline applies to the real target
        #    (autophot/core/detection.py), so the measured completeness
        #    answers the same question the light curve is subject to and
        #    the two implementations cannot drift apart.  The fields are the
        #    REAL per-method measurements: the aperture S/N and aperture
        #    flux come from the Aperture.measure call above, the PSF flux
        #    from the WLS/MCMC fit, and the fit quality from the WLS
        #    residuals - so the chi2 veto, the PSF/AP sign-consistency
        #    check, and the AP-SNR rescue branch inside decide_detection
        #    can actually fire in trials instead of being short-circuited
        #    by aliased fields.  When the frame carries an MF significance
        #    map (mf_ctx set below) the map rescue leg and map-FAP veto
        #    fire in trials too; branches that need products a trial
        #    still cannot produce (the box mf_snr/prob_detect rescue leg,
        #    the blank-site empirical FAP, centroid separation) cannot.
        #    The net direction of that residual gap is bounded, not
        #    guaranteed conservative (the FAP veto removes marginal
        #    production detections the trial would count).  Negative-
        #    injection experiments (recovery_require_positive_flux=false)
        #    map onto the inverted-fit sign convention, which skips the
        #    positive-flux criterion.
        _do_ap_only = method == "AP"
        det_output = {
            "snr": np.abs(snr_val) if use_absolute_snr else snr_val,
            "snr_ap": np.abs(snr_ap) if use_absolute_snr else snr_ap,
            "flux_psf": flux_hat if method in ("PSF", "EMCEE") else np.nan,
            "flux_ap": flux_ap,
            "reduced_chi2": chi2_hat,
        }
        # Matched-filter scan-map statistics.  When get_injected_limit was
        # given the frame's MF significance map, the trial reproduces the
        # production map measurement so the shared gate's matched-filter
        # map rescue leg (mf_map_zcal/mf_map_snr + mf_map_pfalse_hi) and
        # map-FAP veto (mf_map_pfalse_lo) can actually fire instead of
        # being structurally dead.  The scan statistic is linear in the
        # data: z_trial = z_frame + z_stamp, evaluated at the position the
        # flux was recovered at (injection site, or the centroid-search /
        # MCMC refit position).  Any failure leaves the fields absent --
        # matching production rows with no map, where the legs cannot fire.
        if mf_ctx is not None:
            try:
                _mf_rms_t = mf_ctx.get("rms")
                if _mf_rms_t is None:
                    # No enlarged RMS cutout: fall back to the median rms
                    # near the injection site (the same role the WLS
                    # variance fallback plays when no map exists).
                    _sig_loc = np.nan
                    if background_rms is not None:
                        _bh, _bw = np.asarray(background_rms).shape
                        _hb = 10
                        _xs = slice(
                            max(0, int(np.floor(x_inj)) - _hb),
                            min(_bw, int(np.floor(x_inj)) + _hb + 1),
                        )
                        _ys = slice(
                            max(0, int(np.floor(y_inj)) - _hb),
                            min(_bh, int(np.floor(y_inj)) + _hb + 1),
                        )
                        _loc = np.asarray(
                            background_rms[_ys, _xs], dtype=float
                        )
                        _loc = _loc[np.isfinite(_loc) & (_loc > 0)]
                        if _loc.size:
                            _sig_loc = float(np.median(_loc))
                    if not (np.isfinite(_sig_loc) and _sig_loc > 0):
                        _sig_loc = biweight_sky_sigma(new_img)
                    if not (np.isfinite(_sig_loc) and _sig_loc > 0):
                        _sig_loc = float(np.nanstd(new_img))
                    _mf_rms_t = _sig_loc
                _mf_stat = _trial_mf_stats(
                    mf_ctx["z_frame"],
                    psf_img,
                    (mf_ctx["dx"], mf_ctx["dy"]),
                    _mf_rms_t,
                    mf_ctx["kernel"],
                    rec_x + float(mf_ctx["dx"]),
                    rec_y + float(mf_ctx["dy"]),
                    r_in=mf_ctx["r_in"],
                    r_out=mf_ctx["r_out"],
                    mask=mf_ctx.get("mask"),
                    stamp_mask=mf_ctx.get("stamp_mask"),
                    edge=int(mf_ctx.get("edge", 0) or 0),
                    min_valid=int(mf_ctx.get("min_valid", 50) or 50),
                    scan_radius=float(mf_ctx.get("scan_radius", 0.0) or 0.0),
                    resel_area=float(mf_ctx.get("resel_area", 1.0) or 1.0),
                    factor=mf_ctx.get("factor"),
                )
                if _mf_stat is not None:
                    det_output["mf_map_snr"] = float(_mf_stat["value"])
                    det_output["mf_map_pfalse"] = float(_mf_stat["p_false"])
                    det_output["mf_map_nvalid"] = int(_mf_stat["n_valid"])
                    det_output["mf_map_neff"] = float(_mf_stat["n_eff"])
                    det_output["mf_map_zcal"] = float(_mf_stat["z_cal"])
                    det_output["mf_map_pfalse_lo"] = float(
                        _mf_stat["pfalse_lo"]
                    )
                    det_output["mf_map_pfalse_hi"] = float(
                        _mf_stat["pfalse_hi"]
                    )
            except Exception as _mf_exc:
                logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                    "MF-map trial statistics failed: %s", _mf_exc
                )
        det_shared = decide_detection(
            det_output,
            input_yaml.get("photometry") or {},
            effective_snr_limit,
            _do_ap_only,
            not require_positive_flux,
        )
        # Explicit finite/positive flux requirement: the shared gate only
        # *rejects* finite negative flux, it does not require finite flux
        # at all, and for inverted-sign trials it skips the sign check.
        det_flux = np.isfinite(recovered_flux)
        if require_positive_flux and det_flux:
            det_flux = recovered_flux > 0

        # 3. Flux-error gate: the error must be finite and positive.
        #    Without a valid error, the SNR is meaningless.
        det_flux_err = (
            np.isfinite(recovered_flux_err) and recovered_flux_err > 0
        )

        # 4. Optional flux-consistency gate: reject when the recovered flux
        #    far exceeds the injected flux (cosmic ray or unmasked source in
        #    the aperture). Off by default (ratio=0); enabling it biases the
        #    measured limit near threshold.
        max_flux_ratio = float(lim_cfg_det.get("recovery_max_flux_ratio", 0.0))
        det_flux_consistent = True
        if (
            max_flux_ratio > 0
            and np.isfinite(recovered_flux)
            and np.isfinite(expected_flux)
            and expected_flux > 0
        ):
            det_flux_consistent = abs(recovered_flux) <= max_flux_ratio * abs(expected_flux)

        detected = det_shared and det_flux and det_flux_err and det_flux_consistent
        # Gate extras let callers rebuild this flag under a rescaled error
        # (calibrated-S/N gate, alternate S/N thresholds) without rerunning
        # photometry, via _recovered_detection_flags.
        gate_extras = {
            "snr": det_output["snr"],
            "snr_ap": det_output["snr_ap"],
            "flux_psf": det_output["flux_psf"],
            "flux_ap": det_output["flux_ap"],
            "flux_err_stat": _recovered_flux_err_stat,
            "flux_err_sys": _sys_err,
            "chi2": det_output["reduced_chi2"],
        }
        # Carry the MF-map statistics so re-gating under a rescaled error
        # (_recovered_detection_flags) sees the same map legs the fresh
        # decide_detection call did.
        for _mk in (
            "mf_map_snr",
            "mf_map_pfalse",
            "mf_map_nvalid",
            "mf_map_neff",
            "mf_map_zcal",
            "mf_map_pfalse_lo",
            "mf_map_pfalse_hi",
        ):
            if _mk in det_output:
                gate_extras[_mk] = det_output[_mk]
        return detected, beta_p, recovered_flux, recovered_flux_err, None, gate_extras

    except Exception as exc:
        # Surface the error instead of failing silently -- a systematic failure
        # (e.g. a photutils API change) otherwise reads as 0% completeness.
        return False, 0.0, np.nan, np.nan, f"{type(exc).__name__}: {exc}", None


# ===========================================================================
# limits class
# ===========================================================================


class Limits:
    """
    Compute limiting magnitudes for a single astronomical image frame using:

    * PSF injection / recovery           (getInjectedLimit)
    """

    def __init__(self, input_yaml: dict, catalog=None):
        """
        Parameters
        ----------
        input_yaml : dict
            Pipeline configuration loaded from YAML.  Expected keys include
            ``fwhm``, ``scale``, ``gain``, ``exposure_time``, ``target_x_pix``,
            ``target_y_pix``, ``photometry.aperture_radius``,
            ``limiting_magnitude.inject_source_location``, ``fpath``.
        catalog : pd.DataFrame, optional
            Source catalog for plotting comparison in injection recovery.
        """
        self.input_yaml = input_yaml
        self.catalog = catalog

        # Most recent injection/recovery uncertainty calibration
        # ({"result": UncertaintyCalibrationResult, "method": str} or None).
        self.last_uncal = None

        # Set by the pipeline when the target fit was weighted by the
        # propagated difference variance (Scorr denominator); uncertainty
        # factors below 1 are untested for that case and refused.
        self.target_uses_scorr_variance = False

        # Optional RNG seed for reproducible limiting-magnitude experiments.
        seed = self.input_yaml.get("rng_seed", None)
        self._rng = (
            np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        )

    @property
    def uncertainty_factor_clip(self):
        """Share the accepted factor range between trial gates and output errors."""
        cfg = self.input_yaml.get('limiting_magnitude') or {}
        low, high = map(float, cfg.get('uncal_factor_clip', [0.5, 2.0]))
        return low, high

    # -----------------------------------------------------------------------
    # Cutout helper
    # -----------------------------------------------------------------------

    def get_cutout(
        self, image: np.ndarray, position=None, *, scale_override: float | None = None
    ) -> tuple:
        """
        Extract a square cutout centred on the target (or supplied) position.

        The half-size of the cutout is ``ceil(inject_source_location * fwhm + scale)``.
        If ``scale_override`` is provided, it is used instead of ``input_yaml['scale']``.

        Parameters
        ----------
        image : ndarray  - full science frame
        position : (x, y) tuple, optional
            Pixel coordinates for the cutout centre.  Defaults to
            ``target_x_pix`` / ``target_y_pix`` from config.

        Returns
        -------
        tuple of (ndarray or None, float, float)
            ``(cutout, cx, cy)`` where ``cx, cy`` is the requested position
            in cutout-local pixel coordinates (``Cutout2D.position_cutout``,
            handles partial cutouts).  On failure the array is None and the
            coordinates are NaN.
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        try:
            if position is None:
                tx = self.input_yaml["target_x_pix"]
                ty = self.input_yaml["target_y_pix"]
            else:
                tx, ty = position
            if not (np.isfinite(tx) and np.isfinite(ty)):
                logger.warning(
                    "getCutout: target position (%.2f, %.2f) is not finite; skipping cutout.",
                    tx,
                    ty,
                )
                return None

            fwhm = float(self.input_yaml.get("fwhm", 3.0))
            scale = (
                float(scale_override)
                if scale_override is not None
                else float(self.input_yaml.get("scale", 0.0))
            )
            location_fwhm_mult = float(
                (self.input_yaml.get("limiting_magnitude") or {}).get(
                    "inject_source_location", 3.0
                )
            )

            half = int(np.ceil(location_fwhm_mult * fwhm + scale))
            # If `image` is already a cutout (e.g. the shared target cutout),
            # the configured full-frame scale can request a region larger than
            # the provided array. Clamp so Cutout2D never expands beyond bounds.
            try:
                ny, nx = int(image.shape[0]), int(image.shape[1])
                max_half = int(max(1, min(ny, nx) // 2 - 1))
                half = int(min(max_half, max(1, half)))
            except Exception:
                half = int(max(1, half))
            # Allow partial cutouts when the requested box exceeds the image bounds.
            # This matters when callers pass an already-extracted local cutout into
            # limiting-magnitude routines (target_cutout); in that case full-frame
            # scale parameters can request a larger region than the provided array.
            cutout_obj = Cutout2D(
                image,
                position=(tx, ty),
                size=(2 * half, 2 * half),
                mode="partial",
                fill_value=np.nan,
            )
            data = cutout_obj.data.copy()
            # True position of (tx, ty) in cutout-local pixel coordinates.
            # position_cutout is (x, y) = (col, row) in cutout frame.
            true_cx = float(cutout_obj.position_cutout[0])
            true_cy = float(cutout_obj.position_cutout[1])
            return data, true_cx, true_cy

        except Exception as exc:
            logger.debug("getCutout failed: %s", exc)
            return None, np.nan, np.nan

    # -----------------------------------------------------------------------
    # PSF helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _downsample_psf(psf_os: np.ndarray, oversampling: int) -> np.ndarray:
        """
        Flux-conserving downsampling of an oversampled PSF.

        Delegates to module-level ``_downsample_psf_flux_conserving`` (single
        implementation used by injection rendering and diagnostics).
        """
        return _downsample_psf_flux_conserving(psf_os, oversampling)

    # -----------------------------------------------------------------------
    # PSF injection / recovery limiting magnitude
    # -----------------------------------------------------------------------

    def get_injected_limit(
        self,
        full_image: np.ndarray,
        position,
        epsf_model=None,
        initialGuess: float = -5.0,
        detection_limit: float | None = None,
        detection_cutoff: float | None = None,
        plot: bool = True,
        background_rms: np.ndarray = None,
        subtraction_ready: bool = False,
        zeropoint: float = None,
        n_jobs: int = None,
        image_zeropoint: dict = None,
        _return_details: bool = False,
        avoid_positions=None,
        fitted_position=None,
        mask=None,
        target_is_nondetection: bool | None = None,
        primed_trials: dict | None = None,
        primed_target: dict | None = None,
        preset_uncal: dict | None = None,
        target_flux: float | None = None,
        target_flux_err: float | None = None,
        target_snr: float | None = None,
        mf_map=None,
        mf_map_kernel=None,
        mf_map_resel_area: float = 1.0,
        mf_map_edge: int = 0,
        mf_map_factor=None,
        mf_map_mask=None,
        mf_map_sigma=None,
    ) -> float:
        """
        Bracket-and-bisect search for the limiting magnitude by injecting
        artificial PSF sources and measuring their recoverability.

        A *single* ProcessPoolExecutor is created for the entire search and
        reused by the nested ``run_trials_at_mag`` helper - avoiding the
        ~40-60 Pool creations that the original code performed.

        Parameters
        ----------
        full_image      : full 2-D science image (pre-subtraction)
        position        : (x, y) target pixel coords used to centre the cutout
        epsf_model      : photutils ePSF model
        initialGuess    : starting instrumental magnitude for the bracket
        detection_limit : optional S/N detection threshold. If null, defaults to S/N >= 3.0.
        detection_cutoff: legacy beta threshold (unused; retained for backwards compatibility)
        plot            : save diagnostic completeness PDF
        background_rms  : full-frame RMS map (optional)
        subtraction_ready: unused placeholder
        zeropoint       : adds an apparent-magnitude axis to the plot
        n_jobs          : worker processes; None defaults to 1 (serial)
        avoid_positions : additional full-frame ``(x, y)`` transient positions
                          that injected sources must not overlap
        fitted_position : optional full-frame ``(x, y)`` of the PSF-fitted
                          target position; diagnostic-plot marker only. The
                          cutout stays centred on ``position``.
        mask            : optional full-frame boolean exclusion mask
                          (True = contaminated pixel, e.g. detected-source
                          footprints).  Injection sites whose aperture disk
                          overlaps a masked pixel are rejected, so trials
                          are never placed on real bright flux.
        target_is_nondetection : optional bool from the caller.  When the
                          target's measured S/N is below the detection gate
                          (a non-detection), the exact target position is a
                          legitimate injection site: the pixel carries only
                          sky and noise, so injecting there measures depth
                          AT the requested position rather than only in the
                          surrounding annulus.  None leaves the decision to
                          ``limiting_magnitude.inject_at_target``; a True
                          value also requires the config to allow it.
        primed_trials   : optional {mag_key: (expected_flux, fluxes, errs,
                          gates, stat_errs)} trial products from a previous
                          call on the same image/PSF/config.  Cached
                          magnitudes are re-gated under this call's S/N
                          threshold without rerunning photometry (used by
                          the multi-S/N path so different thresholds share
                          one site draw).  ``stat_errs`` is the
                          pre-systematic error ledger; 4-tuples without it
                          fall back to scaling the full error.
        primed_target   : same as ``primed_trials`` but for the
                          target-position trial stream.
        preset_uncal    : optional {"result": UncertaintyCalibrationResult,
                          "method": str} from a previous call on the same
                          image/PSF/config (the primary S/N run in the
                          multi-S/N driver).  The empirical uncertainty
                          factor is a property of the image error model,
                          not of the S/N threshold, but primed runs reuse
                          the primary's trials and can no longer measure it
                          themselves.  When given (and passing the same
                          clip/shrink gates), this call applies that factor
                          to its detection gate so every threshold limit
                          shares one error convention; None re-measures
                          from this call's own trials.
        target_flux     : optional measured flux already sitting at the
                          target pixel (e-/s on the photometric scale --
                          the pipeline's own flux_PSF or flux_AP).  When
                          the target stream runs, its crossing measures
                          *additional* flux needed to trip the gate
                          (gate*sigma - residual); adding this residual
                          back gives the total-flux bound the catalog
                          wants.  None falls back to the zero-flux
                          control median, then to the raw crossing.
        target_flux_err : optional 1-sigma error on ``target_flux``
                          propagated into the adopted error of the
                          total-flux bound.
        target_snr      : optional measured S/N at the target pixel used
                          for the residual-dominated diagnostic flag.
        mf_map          : optional full-frame matched-filter significance
                          map (``matched_filter_snr_map`` output on this
                          image).  When given, each trial reconstructs
                          the map statistics (z_frame + z_stamp) so the
                          shared detection gate's matched-filter map
                          legs are exercised during completeness
                          measurement; None keeps the legacy behaviour.
        mf_map_kernel   : the detection template the map was built with
                          (unit-sum normalised internally); required for
                          the stamp's z contribution.
        mf_map_resel_area : kernel noise-equivalent area (``kernel_resel_area``)
                          used for the null's effective-trials correction.
        mf_map_edge     : kernel half-size border margin of the map.
        mf_map_factor   : optional full-frame astrometric de-weight map
                          (``astrometric_out['factor']`` from
                          ``matched_filter_snr_map``).  When the frame map
                          carried the coherent astrometric term, the
                          injected stamp's z contribution is scaled by
                          this factor so trials sample the same
                          statistic; None means unit factor.
        mf_map_mask     : optional full-frame hardware/invalid mask (the
                          same ``mask=`` passed to
                          ``matched_filter_snr_map`` for the frame map --
                          no source exclusions); the stamp map's support
                          is cut out of it so trials share production
                          support.  None leaves the stamp unmasked.
        mf_map_sigma    : optional full-frame per-pixel noise map -- the
                          exact ``sigma`` handed to
                          ``matched_filter_snr_map`` for the frame map.
                          The stamp's z contribution must be weighted by
                          the same scale as z_frame for
                          ``z_trial = z_frame + z_stamp`` to be
                          meaningful; None falls back to the trial
                          ``background_rms`` map (only correct when the
                          frame map used that map too).

        Returns
        -------
        float - limiting instrumental magnitude, or np.nan on failure
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        start_time = time.time()
        self.last_uncal = None

        # Provenance of the PSF the injection stamps are drawn with: when no
        # empirical ePSF was built, an analytic Moffat substitutes and the
        # measured limit is produced under a different PSF than the target
        # photometry - this must be visible in the output record, not only
        # in the log.
        injection_psf_kind = "epsf"

        try:
            lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
            # Beta-limit support is retained for backwards compatibility, but limiting
            # magnitude detection is now S/N-only (see _injection_worker).
            if detection_cutoff is None:
                detection_cutoff = float(lim_cfg.get("beta_limit", 0.5))
            # Validate the S/N detection gate: it must be a finite, positive
            # number -- a NaN or non-positive threshold would trivially "detect"
            # (or never detect) every trial and corrupt the limit.
            if detection_limit is None:
                # Direct callers: honor limiting_magnitude.detection_limit so
                # the config key is not silently ignored (main.py resolves
                # it against photometry.detection_limit and passes the arg).
                detection_limit = lim_cfg.get("detection_limit", None)
            try:
                effective_snr_limit = (
                    float(detection_limit) if detection_limit is not None else 3.0
                )
            except (TypeError, ValueError):
                effective_snr_limit = np.nan
            if not (np.isfinite(effective_snr_limit) and effective_snr_limit > 0):
                logger.warning(
                    "Invalid detection_limit=%r; using S/N >= 3.0", detection_limit
                )
                effective_snr_limit = 3.0

            # =================================================================
            # Validation
            # =================================================================
            # background_rms is indexed with full-frame coordinates by
            # _extract_cutouts; a shape mismatch would silently slice a
            # misaligned noise map and corrupt the trial S/N gate.
            if background_rms is not None:
                if np.shape(background_rms) != np.shape(full_image):
                    raise ValueError(
                        "background_rms must match full_image shape; got "
                        f"{np.shape(background_rms)} vs {np.shape(full_image)}"
                    )
            if mask is not None:
                if np.shape(mask) == np.shape(full_image):
                    mask = np.asarray(mask, dtype=bool)
                else:
                    logger.warning(
                        "Ignoring site mask with shape %s; expected %s.",
                        np.shape(mask), np.shape(full_image),
                    )
                    mask = None
            if epsf_model is None:
                # Injection needs a PSF-shaped stamp even for aperture-only
                # recovery; substitute an analytic Moffat at the measured
                # image FWHM when no empirical ePSF was built.
                _fwhm_inj = float(self.input_yaml.get("fwhm", 3.0))
                injection_psf_kind = "analytic_moffat"
                epsf_model = _analytic_psf_for_injection(_fwhm_inj)
                if epsf_model is None:
                    logger.info("No PSF model - skipping limiting magnitude")
                    if _return_details:
                        return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": 0.5, "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                    return np.nan
                logger.info(
                    "No ePSF model; using analytic Moffat PSF (FWHM=%.2f px) "
                    "for injection/recovery.",
                    _fwhm_inj,
                )

            # Track whether the caller supplied a usable initial guess; -5.0 is
            # only a fallback value, not a "use auto-guess" sentinel (a user can
            # legitimately pass -5.0 explicitly).
            try:
                user_supplied_guess = (
                    initialGuess is not None and np.isfinite(float(initialGuess))
                )
            except (TypeError, ValueError):
                user_supplied_guess = False
            if not user_supplied_guess:
                initialGuess = -5.0

            # =================================================================
            # Extract cutouts (science + RMS)
            # =================================================================
            lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
            growth_factor = float(lim_cfg.get("scale_growth_factor", 1.5))
            growth_max = int(lim_cfg.get("scale_growth_max_px", 600))

            base_scale = float(self.input_yaml.get("scale", 0))
            scale_used = base_scale

            # Minimum half-size: injection radius + aperture_radius + annulus_width + 5px margin.
            # annulus_width is typically 1.5 * aperture_radius from Aperture defaults.
            phot_cfg_pre = self.input_yaml.get("photometry", {})
            fwhm_pre = float(self.input_yaml.get("fwhm", 3.0))
            ap_r_pre = float(phot_cfg_pre.get("aperture_radius", fwhm_pre))
            r_base_pre = float((self.input_yaml.get("limiting_magnitude") or {}).get(
                "inject_source_location", 3.0)) * fwhm_pre
            annulus_w_pre = float(phot_cfg_pre.get("annulus_width", 1.5 * ap_r_pre))
            min_half_needed = r_base_pre + ap_r_pre + annulus_w_pre + 5.0
            location_fwhm_mult_pre = float((self.input_yaml.get("limiting_magnitude") or {}).get(
                "inject_source_location", 3.0))
            current_half = float(np.ceil(location_fwhm_mult_pre * fwhm_pre + base_scale))
            if current_half < min_half_needed:
                scale_used = max(base_scale, min_half_needed - location_fwhm_mult_pre * fwhm_pre)

            # Snapshot full-frame inputs for the cutout closure below.
            _orig_frame = np.asarray(full_image, dtype=float)  # full science frame
            _orig_position = [float(position[0]), float(position[1])]  # full-frame coords (target position)
            _orig_background_rms = background_rms  # full-frame RMS map
            _orig_mask = mask  # full-frame site-exclusion mask

            _avoid_positions_full = []
            if avoid_positions is not None:
                try:
                    _avoid_iter = np.asarray(avoid_positions, dtype=float).reshape(-1, 2)
                except (TypeError, ValueError):
                    _avoid_iter = []
                    logger.warning(
                        "Ignoring invalid limit avoid_positions=%r", avoid_positions
                    )
                for _ax, _ay in _avoid_iter:
                    if not (np.isfinite(_ax) and np.isfinite(_ay)):
                        continue
                    # The primary already has its own exclusion; adding a
                    # duplicate centre would only duplicate plot markers.
                    if np.hypot(
                        float(_ax) - _orig_position[0],
                        float(_ay) - _orig_position[1],
                    ) <= 0.5:
                        continue
                    _avoid_positions_full.append((float(_ax), float(_ay)))

            # Fitted target position for the diagnostic plot only; the cutout
            # must stay centred on the requested position.
            _fitted_position_full = None
            if fitted_position is not None:
                try:
                    _fp = np.asarray(fitted_position, dtype=float).reshape(-1)
                except (TypeError, ValueError):
                    _fp = np.empty(0)
                if (
                    _fp.size >= 2
                    and np.isfinite(_fp[0])
                    and np.isfinite(_fp[1])
                    and np.hypot(
                        float(_fp[0]) - _orig_position[0],
                        float(_fp[1]) - _orig_position[1],
                    )
                    > 0.5
                ):
                    _fitted_position_full = (float(_fp[0]), float(_fp[1]))

            def _extract_cutouts(scale_px: float):
                result = self.get_cutout(
                    image=_orig_frame, position=_orig_position, scale_override=scale_px
                )
                if result is None:
                    return None, None, None, np.nan, np.nan
                img, cx, cy = result
                rms = None
                if _orig_background_rms is not None:
                    rms_result = self.get_cutout(
                        image=_orig_background_rms,
                        position=_orig_position,
                        scale_override=scale_px,
                    )
                    if rms_result is not None:
                        rms = np.abs(np.asarray(rms_result[0], dtype=float))
                msk = None
                if _orig_mask is not None:
                    msk_result = self.get_cutout(
                        image=_orig_mask,
                        position=_orig_position,
                        scale_override=scale_px,
                    )
                    if msk_result is not None:
                        msk = np.asarray(msk_result[0], dtype=bool)
                return img, rms, msk, cx, cy

            # Cutouts are always extracted internally from the full frame.
            cutout_img, cutout_rms, cutout_mask, cutout_cx, cutout_cy = _extract_cutouts(scale_used)
            if cutout_img is None and growth_factor > 1:
                # Try a slightly larger cutout if the initial one fails.
                for _ in range(2):
                    scale_used = min(
                        float(growth_max),
                        max(scale_used + 1.0, scale_used * growth_factor),
                    )
                    cutout_img, cutout_rms, cutout_mask, cutout_cx, cutout_cy = _extract_cutouts(scale_used)
                    if cutout_img is not None:
                        break

            if cutout_img is None or not np.isfinite(cutout_cx) or not np.isfinite(cutout_cy):
                logger.warning("getCutout returned None or invalid centre; aborting")
                if _return_details:
                    return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": 0.5, "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                return np.nan

            cutout = cutout_img
            background_rms = cutout_rms

            # Target is at the true centre returned by get_cutout (accounts for partial cutouts)
            H, W = cutout.shape

            def _avoid_positions_cutout() -> list:
                """Map full-frame transient exclusions onto this cutout."""
                ox = _orig_position[0] - float(cutout_cx)
                oy = _orig_position[1] - float(cutout_cy)
                return [
                    (float(px - ox), float(py - oy))
                    for px, py in _avoid_positions_full
                ]

            def _fitted_position_cutout():
                """Map the fitted target position onto this cutout."""
                if _fitted_position_full is None:
                    return None
                ox = _orig_position[0] - float(cutout_cx)
                oy = _orig_position[1] - float(cutout_cy)
                return (
                    float(_fitted_position_full[0] - ox),
                    float(_fitted_position_full[1] - oy),
                )

            # A configured aperture_radius equal to the FWHM is the fallback
            # sentinel; the optimum-radius measurement runs further below.
            fwhm = float(self.input_yaml.get("fwhm", 3.0))
            phot_cfg = self.input_yaml.get("photometry", {})
            configured_radius = float(phot_cfg.get("aperture_radius", fwhm))

            # Use local copy of config to avoid mutating shared state
            local_input_yaml = copy.deepcopy(self.input_yaml)
            # Canonical exposure and gain for every Aperture call and for flux_for_mag
            # (must match ``Aperture.measure`` resolution on this frame).
            _exp_canon = _effective_exposure_seconds(local_input_yaml)
            _gain_canon = resolve_gain_e_per_adu(None, local_input_yaml)
            local_input_yaml["exposure_time"] = _exp_canon
            local_input_yaml["gain"] = _gain_canon
            
            # On difference images the local annulus median can legitimately be
            # negative; flooring it to 0 biases flux positive and makes every
            # site look like a source (|S/N| > 3 everywhere). Keep the
            # empirical noise: do not floor negative local backgrounds here.
            lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
            phot_cfg_local = local_input_yaml.get("photometry") or {}
            floor_local_bkg = bool(
                lim_cfg.get("enforce_nonnegative_local_background_for_injection", False)
            )
            phot_cfg_local["enforce_nonnegative_local_background"] = bool(floor_local_bkg)
            local_input_yaml["photometry"] = phot_cfg_local
            
            def _exclude_target_overlap(df: pd.DataFrame,
                                         target_cx: float,
                                         target_cy: float,
                                         exclusion_r: float) -> pd.DataFrame:
                return _exclude_positions_overlap(
                    df, [(target_cx, target_cy)], exclusion_r
                )

            def _exclude_positions_overlap(
                df: pd.DataFrame,
                positions,
                exclusion_r: float,
            ) -> pd.DataFrame:
                """
                Remove sites whose aperture could overlap any transient
                aperture in ``positions``.

                exclusion_r = aperture_radius (transient) + aperture_radius (injected)
                              + fwhm (PSF wing buffer)
                """
                if len(df) == 0 or positions is None:
                    return df
                pos = np.asarray(positions, dtype=float).reshape(-1, 2)
                pos = pos[np.isfinite(pos).all(axis=1)]
                if pos.size == 0:
                    return df
                dx = df["x_pix"].to_numpy(float)[:, None] - pos[None, :, 0]
                dy = df["y_pix"].to_numpy(float)[:, None] - pos[None, :, 1]
                dist = np.sqrt(dx**2 + dy**2)
                return df[np.min(dist, axis=1) >= exclusion_r].copy()

            def _filter_edge_clearance(df: pd.DataFrame,
                                      cutout_w: float,
                                      cutout_h: float,
                                      margin: float) -> pd.DataFrame:
                """Remove sites too close to cutout edges."""
                if len(df) == 0:
                    return df
                mask = (
                    (df["x_pix"] >= margin) &
                    (df["x_pix"] <= cutout_w - margin) &
                    (df["y_pix"] >= margin) &
                    (df["y_pix"] <= cutout_h - margin)
                )
                return df[mask].copy()

            def _filter_aperture_validity(
                df: pd.DataFrame,
                image: np.ndarray,
                *,
                aperture_radius_pix: float,
            ) -> pd.DataFrame:
                """
                Keep sites whose *aperture footprint* has no invalid pixels.

                Policy:
                - Reject if the aperture circle intersects NaN/Inf pixels.
                - Optionally reject exact zeros (common SWarp no-coverage fill).
                """
                if df is None or len(df) == 0:
                    return df
                if image is None or np.ndim(image) != 2:
                    return df
                Hn, Wn = int(image.shape[0]), int(image.shape[1])
                r = float(max(1.0, aperture_radius_pix))
                r_int = int(np.ceil(r))
                imgf = np.asarray(image, dtype=float)
                avoid_zero_pixels = bool(lim_cfg.get("inject_avoid_zero_pixels", True))

                keep = np.zeros(len(df), dtype=bool)
                xs = np.asarray(df["x_pix"], dtype=float)
                ys = np.asarray(df["y_pix"], dtype=float)
                for i, (x, y) in enumerate(zip(xs, ys)):
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    xi = int(np.round(x))
                    yi = int(np.round(y))
                    if xi < 0 or yi < 0 or xi >= Wn or yi >= Hn:
                        continue
                    x0 = max(0, xi - r_int)
                    x1 = min(Wn, xi + r_int + 1)
                    y0 = max(0, yi - r_int)
                    y1 = min(Hn, yi + r_int + 1)
                    stamp = imgf[y0:y1, x0:x1]
                    if stamp.size == 0:
                        continue
                    yy, xx = np.indices(stamp.shape)
                    cx0 = float(x) - float(x0)
                    cy0 = float(y) - float(y0)
                    in_ap = (xx - cx0) ** 2 + (yy - cy0) ** 2 <= r**2
                    vals = stamp[in_ap]
                    if vals.size == 0:
                        continue
                    ok = np.isfinite(vals)
                    if avoid_zero_pixels:
                        ok &= (vals != 0.0)
                    if bool(np.all(ok)):
                        keep[i] = True
                return df[keep].copy()

            def _filter_annulus_finite_support(
                df: pd.DataFrame,
                image: np.ndarray,
                *,
                annulus_in_pix: float,
                annulus_out_pix: float,
            ) -> pd.DataFrame:
                """
                Allow NaNs in the annulus, but require enough finite pixels to
                estimate local background/noise.
                """
                if df is None or len(df) == 0:
                    return df
                if image is None or np.ndim(image) != 2:
                    return df
                imgf = np.asarray(image, dtype=float)
                avoid_zero_pixels = bool(lim_cfg.get("inject_avoid_zero_pixels", True))

                # Minimum fraction of annulus pixels that must be finite/nonzero
                # (default 0.5, matching historical behaviour and aperture.py).
                min_frac = float(lim_cfg.get("inject_min_finite_annulus_frac", 0.5))
                min_frac = float(max(0.0, min(1.0, min_frac)))
                min_pix = int(lim_cfg.get("inject_min_finite_annulus_pix", 10))
                min_pix = int(max(0, min_pix))

                keep = np.zeros(len(df), dtype=bool)
                for i, (x, y) in enumerate(zip(df["x_pix"].to_numpy(float), df["y_pix"].to_numpy(float))):
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    ann = CircularAnnulus(
                        (float(x), float(y)),
                        r_in=float(annulus_in_pix),
                        r_out=float(annulus_out_pix),
                    )
                    try:
                        vals = ann.to_mask(method="center").get_values(imgf)
                    except Exception:
                        continue
                    if vals is None:
                        continue
                    vals = np.asarray(vals, dtype=float)
                    total = int(vals.size)
                    if total <= 0:
                        continue
                    # Annulus may contain NaNs; require a minimum usable count.
                    ok = np.isfinite(vals)
                    if avoid_zero_pixels:
                        ok &= (vals != 0.0)
                    n_ok = int(np.count_nonzero(ok))
                    if n_ok >= min_pix and (n_ok / float(total)) >= min_frac:
                        keep[i] = True
                return df[keep].copy()

            def _filter_masked_sites(
                df: pd.DataFrame,
                mask2d: np.ndarray | None,
                *,
                aperture_radius_pix: float,
            ) -> pd.DataFrame:
                """
                Reject sites whose aperture disk overlaps a masked pixel.

                Deterministic complement to _filter_pixel_statistics: a
                detected-source footprint (host galaxy, bright neighbour)
                may be smooth enough to pass the variance/mean tests yet
                still leave real flux under the injected source.  The
                annulus is not vetoed - neighbour wings there are the
                honest local background a source at that site would face.
                """
                if df is None or len(df) == 0 or mask2d is None:
                    return df
                m = np.asarray(mask2d, dtype=bool)
                if m.ndim != 2:
                    return df
                Hm, Wm = m.shape
                r = float(max(1.0, aperture_radius_pix))
                keep = np.zeros(len(df), dtype=bool)
                for i, (x, y) in enumerate(
                    zip(df["x_pix"].to_numpy(float), df["y_pix"].to_numpy(float))
                ):
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    x0 = max(0, int(np.floor(x - r)))
                    x1 = min(Wm, int(np.ceil(x + r)) + 1)
                    y0 = max(0, int(np.floor(y - r)))
                    y1 = min(Hm, int(np.ceil(y + r)) + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    disk = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
                    if not np.any(m[y0:y1, x0:x1] & disk):
                        keep[i] = True
                return df[keep].copy()

            def _filter_bright_neighbours(
                df: pd.DataFrame,
                image: np.ndarray,
                mask2d: np.ndarray | None,
                *,
                aperture_radius_pix: float,
                annulus_in_pix: float,
                annulus_out_pix: float,
                fwhm_pix: float,
                min_keep: int = 0,
            ) -> pd.DataFrame:
                """
                Reject sites contaminated by a nearby bright source.

                The masked-site and pixel-statistics filters only see the
                aperture disk and its own pixels, so they miss two cases
                that bias the recovered flux high on every trial:

                1. Wing proximity - a detected star's PSF wings extend
                past its masked footprint.  The wing's declining profile
                is higher inside the aperture than in the background
                annulus, so local background subtraction leaves a
                positive residual and both AP and PSF recovery
                over-measure.  Uses a Euclidean distance transform of the
                masked map: the aperture edge must clear every bright
                footprint by ``inject_bright_wing_fwhm`` FWHM.  Mask
                components smaller than ``inject_bright_min_cluster_pix``
                connected pixels are ignored first, so isolated defect
                pixels (already handled by the NaN/aperture checks) do not
                veto whole neighbourhoods.

                2. Compact neighbours the source mask missed - a real
                source inside the aperture plus
                ``inject_neighbour_guard_fwhm`` FWHM guard ring shows a
                peak exceeding ``inject_neighbour_peak_sigma`` times the
                local annulus sigma above the annulus median.

                If the veto would leave fewer than ``min_keep`` candidates
                (``inject_bright_min_keep`` overrides), the least
                contaminated sites are restored first so a crowded field
                degrades to a warning instead of an empty completeness
                fit.
                """
                if df is None or len(df) == 0:
                    return df
                if image is None or np.ndim(image) != 2:
                    return df

                n_before = int(len(df))
                wing_fwhm = float(
                    lim_cfg.get("inject_bright_wing_fwhm", 3.0)
                )
                peak_sigma = float(
                    lim_cfg.get("inject_neighbour_peak_sigma", 6.0)
                )
                guard_fwhm = float(
                    lim_cfg.get("inject_neighbour_guard_fwhm", 1.0)
                )
                min_cluster = int(
                    lim_cfg.get("inject_bright_min_cluster_pix", 4)
                )
                min_keep_cfg = lim_cfg.get("inject_bright_min_keep", None)
                if min_keep_cfg is not None:
                    min_keep = max(0, int(min_keep_cfg))
                min_keep = min(int(min_keep), n_before)

                imgf = np.asarray(image, dtype=float)
                Hn, Wn = imgf.shape
                wing_px = max(0.0, wing_fwhm) * float(fwhm_pix)
                guard_r = float(aperture_radius_pix) + max(
                    0.0, guard_fwhm
                ) * float(fwhm_pix)

                dist_map = None
                if (
                    wing_px > 0.0
                    and mask2d is not None
                    and np.ndim(mask2d) == 2
                    and tuple(mask2d.shape) == tuple(imgf.shape)
                ):
                    from scipy import ndimage

                    bright = np.asarray(mask2d, dtype=bool)
                    if min_cluster > 1 and np.any(bright):
                        lab, _n_lab = ndimage.label(bright)
                        sizes = np.bincount(lab.ravel())
                        sizes[0] = 0
                        bright = sizes[lab] >= min_cluster
                    if np.any(bright):
                        dist_map = ndimage.distance_transform_edt(~bright)

                use_peak = peak_sigma > 0.0
                if dist_map is None and not use_peak:
                    return df

                xs = np.asarray(df["x_pix"], dtype=float)
                ys = np.asarray(df["y_pix"], dtype=float)
                r_int = int(np.ceil(guard_r))

                keep = np.zeros(len(df), dtype=bool)
                # Worst fractional violation per candidate; 0 = clean,
                # +inf = unmeasurable so it is restored last.  Drives the
                # starvation-floor restore order below.
                score = np.full(len(df), np.inf)
                n_wing = 0
                n_peak = 0
                for i, (x, y) in enumerate(zip(xs, ys)):
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    xi = int(np.round(x))
                    yi = int(np.round(y))
                    if xi < 0 or yi < 0 or xi >= Wn or yi >= Hn:
                        continue
                    viol = 0.0
                    wing_fail = False
                    peak_fail = False
                    if dist_map is not None:
                        clear = float(dist_map[yi, xi]) - float(
                            aperture_radius_pix
                        )
                        if clear < wing_px:
                            wing_fail = True
                            viol = max(
                                viol,
                                (wing_px - clear) / max(wing_px, 1e-6),
                            )
                    if use_peak:
                        x0 = max(0, xi - r_int)
                        x1 = min(Wn, xi + r_int + 1)
                        y0 = max(0, yi - r_int)
                        y1 = min(Hn, yi + r_int + 1)
                        stamp = imgf[y0:y1, x0:x1]
                        yy, xx = np.indices(stamp.shape)
                        disk = (
                            (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2
                        ) <= guard_r**2
                        vals = stamp[disk]
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            mean_ann, sig_ann = _calculate_annulus_statistics(
                                float(x),
                                float(y),
                                imgf,
                                float(annulus_in_pix),
                                float(annulus_out_pix),
                            )
                            if (
                                np.isfinite(mean_ann)
                                and np.isfinite(sig_ann)
                                and sig_ann > 0
                            ):
                                excess = float(np.max(vals)) - mean_ann
                                over = excess - peak_sigma * sig_ann
                                if over > 0:
                                    peak_fail = True
                                    viol = max(
                                        viol,
                                        over / (peak_sigma * sig_ann),
                                    )
                    n_wing += int(wing_fail)
                    n_peak += int(peak_fail)
                    score[i] = viol
                    keep[i] = not (wing_fail or peak_fail)

                n_kept = int(np.count_nonzero(keep))
                if n_kept < min_keep:
                    dropped_idx = np.flatnonzero(~keep)
                    order = dropped_idx[
                        np.argsort(score[dropped_idx], kind="stable")
                    ]
                    need = min(min_keep - n_kept, len(order))
                    if need > 0:
                        logger.warning(
                            "Bright-neighbour veto would leave %d of %d "
                            "sites (< min_keep %d); restoring %d "
                            "least-contaminated sites.",
                            n_kept,
                            n_before,
                            min_keep,
                            need,
                        )
                        keep[order[:need]] = True

                if n_wing or n_peak:
                    logger.info(
                        "Bright-neighbour filter: flagged %d sites "
                        "(wing proximity) + %d (compact peak) of %d "
                        "candidates.",
                        n_wing,
                        n_peak,
                        n_before,
                    )
                return df[keep].copy()

            def _filter_pixel_statistics(
                df: pd.DataFrame,
                image: np.ndarray,
                *,
                aperture_radius_pix: float,
                rms_map: np.ndarray | None = None,
                max_variance_ratio: float = 3.0,
                max_abs_mean_sigma: float = 2.5,
            ) -> pd.DataFrame:
                """
                Reject sites whose pixel statistics indicate contamination from
                bright-star template subtraction residuals. A residual halo has
                elevated pixel-to-pixel scatter (variance test) or a shifted
                local mean (mean-bias test) even when its median is near zero.

                1. Variance test: reject if var_ap / var_ref > max_variance_ratio,
                   where var_ref comes from the RMS map when available, else the
                   annulus MAD, else a cutout-wide MAD fallback.

                2. Mean-bias test: reject if
                   |mean_ap - mean_annulus| / sigma_ref > max_abs_mean_sigma.

                Both tests must pass for a site to be kept. Config keys
                (0 disables the test):
                  inject_max_variance_ratio   (default 3.0)
                  inject_max_abs_mean_sigma   (default 2.5)
                """
                if df is None or len(df) == 0:
                    return df
                if image is None or np.ndim(image) != 2:
                    return df

                _var_ratio_thr = float(
                    lim_cfg.get("inject_max_variance_ratio", max_variance_ratio)
                )
                _mean_sigma_thr = float(
                    lim_cfg.get("inject_max_abs_mean_sigma", max_abs_mean_sigma)
                )
                _use_var_test = _var_ratio_thr > 0.0
                _use_mean_test = _mean_sigma_thr > 0.0

                if not (_use_var_test or _use_mean_test):
                    return df

                # Minimum fraction of annulus pixels that must be finite to
                # produce a reliable background/noise estimate.
                _annulus_valid_fraction = 0.5

                Hn, Wn = int(image.shape[0]), int(image.shape[1])
                imgf = np.asarray(image, dtype=float)
                r = float(max(1.0, aperture_radius_pix))
                r_int = int(np.ceil(r))
                # Annulus for local background reference: 1.5*r_in to 3.0*r_out
                ann_in = r * 1.5
                ann_out = r * 3.0

                # Global background variance fallback: sigma-clipped MAD of finite pixels
                _global_finite = imgf[np.isfinite(imgf)]
                if _global_finite.size >= 20:
                    _global_mad = float(np.nanmedian(np.abs(_global_finite - np.nanmedian(_global_finite))))
                    _global_sigma = max(_global_mad * 1.4826, 1e-30)
                    _global_var = _global_sigma ** 2
                else:
                    _global_var = 1.0

                keep = np.zeros(len(df), dtype=bool)
                n_drop_var = 0
                n_drop_mean = 0
                xs = np.asarray(df["x_pix"], dtype=float)
                ys = np.asarray(df["y_pix"], dtype=float)

                for i, (x, y) in enumerate(zip(xs, ys)):
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    xi = int(np.round(x))
                    yi = int(np.round(y))
                    if xi < 0 or yi < 0 or xi >= Wn or yi >= Hn:
                        continue

                    # --- Aperture pixels ---
                    x0 = max(0, xi - r_int)
                    x1 = min(Wn, xi + r_int + 1)
                    y0 = max(0, yi - r_int)
                    y1 = min(Hn, yi + r_int + 1)
                    stamp = imgf[y0:y1, x0:x1]
                    if stamp.size == 0:
                        continue
                    yy, xx = np.indices(stamp.shape)
                    cx0 = float(x) - float(x0)
                    cy0 = float(y) - float(y0)
                    in_ap = (xx - cx0) ** 2 + (yy - cy0) ** 2 <= r ** 2
                    ap_vals = stamp[in_ap]
                    ap_vals = ap_vals[np.isfinite(ap_vals)]
                    if ap_vals.size < 4:
                        # Too few pixels to test - treat as valid (the NaN
                        # filter already ran upstream).
                        keep[i] = True
                        continue
                    mean_ap = float(np.mean(ap_vals))
                    var_ap = float(np.var(ap_vals))

                    # --- Reference variance ---
                    # Prefer the RMS map; most accurate on difference images.
                    if rms_map is not None:
                        rms_stamp = np.asarray(rms_map, dtype=float)[y0:y1, x0:x1]
                        rms_ap_vals = rms_stamp[in_ap]
                        rms_ap_vals = rms_ap_vals[np.isfinite(rms_ap_vals) & (rms_ap_vals > 0)]
                        if rms_ap_vals.size >= 2:
                            var_ref = float(np.median(rms_ap_vals) ** 2)
                        else:
                            var_ref = _global_var
                        sigma_ref = float(np.sqrt(max(var_ref, 1e-60)))
                        # Annulus mean still needed for mean-bias test
                        try:
                            ann = CircularAnnulus(
                                (float(x), float(y)), r_in=ann_in, r_out=ann_out
                            )
                            ann_vals = ann.to_mask(method="center").get_values(imgf)
                            if ann_vals is not None:
                                ann_vals_raw = np.asarray(ann_vals, dtype=float)
                                total_annulus = ann_vals_raw.size
                                ann_vals = ann_vals_raw[np.isfinite(ann_vals_raw)]
                            # Require at least _annulus_valid_fraction of annulus pixels to be finite.
                            if ann_vals is not None and ann_vals.size >= 4 and ann_vals.size >= (total_annulus * _annulus_valid_fraction):
                                mean_annulus = float(np.median(ann_vals))
                            else:
                                mean_annulus = 0.0
                        except Exception:
                            mean_annulus = 0.0
                    else:
                        # Annulus-based reference
                        try:
                            ann = CircularAnnulus(
                                (float(x), float(y)), r_in=ann_in, r_out=ann_out
                            )
                            ann_vals = ann.to_mask(method="center").get_values(imgf)
                            if ann_vals is not None:
                                ann_vals_raw = np.asarray(ann_vals, dtype=float)
                                total_annulus = ann_vals_raw.size
                                ann_vals = ann_vals_raw[np.isfinite(ann_vals_raw)]
                            # Require at least _annulus_valid_fraction of annulus pixels to be finite.
                            if ann_vals is not None and ann_vals.size >= 4 and ann_vals.size >= (total_annulus * _annulus_valid_fraction):
                                mean_annulus = float(np.median(ann_vals))
                                mad = float(np.median(np.abs(ann_vals - mean_annulus)))
                                sigma_ref = max(mad * 1.4826, 1e-30)
                                var_ref = sigma_ref ** 2
                            else:
                                mean_annulus = 0.0
                                var_ref = _global_var
                                sigma_ref = float(np.sqrt(max(var_ref, 1e-60)))
                        except Exception:
                            mean_annulus = 0.0
                            var_ref = _global_var
                            sigma_ref = float(np.sqrt(max(var_ref, 1e-60)))

                    # The model RMS map can understate the true diff
                    # noise by orders of magnitude on a degraded
                    # subtraction (e.g. VSCALE left at 1.0); measured
                    # against it, EVERY quiet site looks contaminated
                    # and the filter kills the whole field.  Floor the
                    # reference by the measured cutout scatter so the
                    # test only fires on sites worse than the actual
                    # field noise.
                    var_ref = max(var_ref, _global_var)
                    sigma_ref = float(np.sqrt(max(var_ref, 1e-60)))

                    # --- Variance test ---
                    if _use_var_test and var_ref > 1e-60:
                        ratio = var_ap / var_ref
                        if ratio > _var_ratio_thr:
                            n_drop_var += 1
                            logger.debug(
                                "Site (%.1f,%.1f) rejected: var_ap/var_ref=%.2f > %.2f (elevated pixel scatter - likely star-subtraction residual).",
                                x, y, ratio, _var_ratio_thr,
                            )
                            continue

                    # --- Mean-bias test ---
                    if _use_mean_test and sigma_ref > 1e-60:
                        bias = abs(mean_ap - mean_annulus) / sigma_ref
                        if bias > _mean_sigma_thr:
                            n_drop_mean += 1
                            logger.debug(
                                "Site (%.1f,%.1f) rejected: |mean_ap - mean_annulus|/sigma=%.2f > %.2f (significant local mean bias - likely star-subtraction pedestal).",
                                x, y, bias, _mean_sigma_thr,
                            )
                            continue

                    keep[i] = True

                if n_drop_var or n_drop_mean:
                    logger.info(
                        "Pixel-statistics filter: dropped %d sites (variance) + %d sites (mean bias) of %d candidates.",
                        n_drop_var, n_drop_mean, len(df),
                    )
                return df[keep].copy()

            def _robust_site_snr(df: pd.DataFrame) -> pd.DataFrame:
                """
                Ensure candidate-site rows have a finite `SNR` for filtering.

                ``Aperture.measure()`` can yield NaN SNR even for quiet sites.
                For site selection only, fall back to

                    SNR ~= |flux_AP| / (noiseSky * sqrt(area))

                and drop rows whose inputs are non-finite.
                """
                if df is None or len(df) == 0:
                    return df
                if "SNR" not in df.columns:
                    df["SNR"] = np.nan
                flux_ap = np.asarray(df.get("flux_AP", np.nan), dtype=float)
                noise = np.asarray(df.get("noiseSky", np.nan), dtype=float)
                area = np.asarray(df.get("area", np.nan), dtype=float)
                snr = np.asarray(df.get("SNR", np.nan), dtype=float)
                valid = (
                    np.isfinite(flux_ap)
                    & np.isfinite(noise)
                    & (noise > 0)
                    & np.isfinite(area)
                    & (area > 0)
                )
                snr_fb = np.full_like(flux_ap, np.nan, dtype=float)
                snr_fb[valid] = np.abs(flux_ap[valid]) / (noise[valid] * np.sqrt(area[valid]))
                use_fb = (~np.isfinite(snr)) & np.isfinite(snr_fb)
                if np.any(use_fb):
                    df.loc[use_fb, "SNR"] = snr_fb[use_fb]
                n_before = int(len(df))
                df = df[valid].copy()
                n_drop = int(n_before - len(df))
                return df

            def _calculate_annulus_statistics(
                x: float,
                y: float,
                image: np.ndarray,
                annulus_in_pix: float,
                annulus_out_pix: float,
            ) -> tuple[float, float]:
                """
                Calculate annulus statistics (mean, std) for a given position.
                
                Parameters
                ----------
                x, y : float
                    Center position in pixels
                image : np.ndarray
                    Image array
                annulus_in_pix, annulus_out_pix : float
                    Inner and outer radius of annulus in pixels
                    
                Returns
                -------
                mean, std : tuple[float, float]
                    Mean and standard deviation of annulus pixels (NaN if invalid)
                """
                try:
                    ann = CircularAnnulus((x, y), r_in=annulus_in_pix, r_out=annulus_out_pix)
                    ann_vals = ann.to_mask(method="center").get_values(image)
                    if ann_vals is not None:
                        ann_vals = np.asarray(ann_vals, dtype=float)
                        ann_vals = ann_vals[np.isfinite(ann_vals)]
                        if ann_vals.size >= 4:
                            mean = float(np.median(ann_vals))
                            # MAD scaled to a normal-equivalent sigma.
                            mad = np.median(np.abs(ann_vals - mean))
                            std = float(1.4826 * mad)
                            return mean, std
                except Exception as exc:
                    logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
                        "Annulus noise estimate failed at (%.1f, %.1f): %s; "
                        "returning NaN (propagates to site rejection).",
                        x,
                        y,
                        exc,
                    )
                return np.nan, np.nan

            def _stratified_annular_candidates(
                n_sites: int,
                cx: float,
                cy: float,
                r_min: float,
                r_max: float,
                rng: np.random.Generator,
                jitter_pix: float = 0.5,
            ) -> pd.DataFrame:
                """
                Generate approximately *n_sites* candidate positions uniformly
                distributed in area within the annulus [r_min, r_max] using a
                Fibonacci-spiral (sunflower) pattern.

                A small random sub-pixel jitter is added so repeated runs with
                different seeds explore slightly different positions while
                retaining the uniform large-scale coverage.

                Returns a DataFrame with ``x_pix`` and ``y_pix`` columns.
                """
                n_sites = max(1, int(n_sites))
                r_min = float(r_min)
                r_max = float(r_max)
                if r_max <= r_min:
                    r_max = r_min + 1.0
                # Golden-angle spiral for area-uniform coverage of the annulus.
                golden = np.pi * (3.0 - np.sqrt(5.0))
                indices = np.arange(n_sites, dtype=float)
                # Map indices to a radius that is uniform in area between r_min and r_max.
                # Fraction of area inside radius r: (r^2 - r_min^2) / (r_max^2 - r_min^2)
                frac = (indices + 0.5) / n_sites
                rr = np.sqrt(frac * (r_max ** 2 - r_min ** 2) + r_min ** 2)
                theta = indices * golden
                # Optional sub-pixel jitter for stochastic exploration.
                # The angular jitter is normalised by the *unjittered*
                # radius so the radial and angular perturbations stay
                # independent (a larger radial kick should not also
                # change the angular scale).
                if jitter_pix > 0:
                    th_j = rng.uniform(
                        -jitter_pix, jitter_pix, n_sites
                    ) / np.maximum(rr, 1.0)
                    rr = rr + rng.uniform(-jitter_pix, jitter_pix, n_sites)
                    theta = theta + th_j
                x_pix = cx + rr * np.cos(theta)
                y_pix = cy + rr * np.sin(theta)
                return pd.DataFrame({"x_pix": x_pix, "y_pix": y_pix})

            def _farthest_point_select(
                coords: np.ndarray,
                n_select: int,
                *,
                start_idx: int | None = None,
            ) -> np.ndarray:
                """
                Greedy farthest-point sampling for spatial uniformity.

                Given an ``(N, 2)`` array of candidate coordinates, select
                ``n_select`` indices that are maximally spread apart.

                The first point is either *start_idx* (if given) or the point
                closest to the centroid of all candidates.

                Runs in O(N * n_select) which is cheap for N~500, n_select~100.
                """
                N = coords.shape[0]
                n_select = min(n_select, N)
                if n_select <= 0:
                    return np.array([], dtype=int)
                if n_select == N:
                    return np.arange(N)
                # Distance from each candidate to all others (squared).
                # We maintain the minimum distance to any already-selected point.
                if start_idx is None:
                    centroid = coords.mean(axis=0)
                    start_idx = int(np.argmin(np.sum((coords - centroid) ** 2, axis=1)))
                selected = [start_idx]
                min_dist_sq = np.sum((coords - coords[start_idx]) ** 2, axis=1)
                for _ in range(1, n_select):
                    nxt = int(np.argmax(min_dist_sq))
                    selected.append(nxt)
                    new_dist_sq = np.sum((coords - coords[nxt]) ** 2, axis=1)
                    min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)
                return np.array(selected, dtype=int)

            # aperture_radius == fwhm means the config value is the fallback;
            # try to measure an optimum radius from detected cutout sources.
            if configured_radius == fwhm:
                try:
                    from photutils.detection import DAOStarFinder
                    daofind = DAOStarFinder(fwhm=fwhm, threshold=5.0 * biweight_sky_sigma(cutout))
                    sources = daofind(cutout)
                    if sources is not None and len(sources) >= 5:
                        _xcol = "x_centroid" if "x_centroid" in sources.colnames else "xcentroid"
                        _ycol = "y_centroid" if "y_centroid" in sources.colnames else "ycentroid"
                        sources_df = pd.DataFrame({
                            "x_pix": sources[_xcol],
                            "y_pix": sources[_ycol]
                        })
                        ap = Aperture(input_yaml=local_input_yaml, image=cutout)
                        _, optimum_radius_fwhm, _ = ap.measure_optimum_radius(
                            sources=sources_df,
                            plot=False,
                            background_rms=background_rms,
                            n_jobs=1,
                        )
                        optimum_radius_pixels = optimum_radius_fwhm * fwhm
                        local_input_yaml["photometry"]["aperture_radius"] = optimum_radius_pixels
                    else:
                        pass  # Insufficient sources for optimum radius, using configured
                except Exception as e:
                    logger.warning("Failed to calculate optimum aperture radius: %s, using configured", e)
            
            phot_cfg_local = local_input_yaml.get("photometry", {})
            aperture_radius_local = float(phot_cfg_local.get("aperture_radius", fwhm))

            # Annulus outer radius (match Aperture.measure defaults) for NaN
            # clearance filtering.  Aperture.measure reads `crowded_field`
            # (the `crowded` key belongs to WCS solving, not photometry) --
            # read the same key so the site-validity annulus matches the
            # recovery annulus in crowded fields.
            try:
                crowded_local = bool(
                    phot_cfg_local.get(
                        "crowded_field",
                        phot_cfg_local.get("crowded", False),
                    )
                )
            except Exception:
                crowded_local = False
            gap_fwhm = float(
                phot_cfg_local.get("annulus_gap_fwhm", 0.5 if crowded_local else 0.75)
            )
            width_fwhm = float(
                phot_cfg_local.get("annulus_width_fwhm", 1.5 if crowded_local else 2.0)
            )
            annulus_in_local = float(
                np.ceil(aperture_radius_local + gap_fwhm * float(fwhm))
            )
            annulus_out_local = float(
                np.ceil(annulus_in_local + width_fwhm * float(fwhm))
            )
            # Exclusion zone: two aperture diameters + one FWHM buffer
            # Ensures zero overlap between transient aperture and injection aperture,
            # plus a PSF-wing buffer so transient flux cannot bias the injected recovery.
            target_exclusion_r = 2.0 * aperture_radius_local + fwhm
            
            # Define injection radii early (needed for initial guess)
            fwhm_px = float(self.input_yaml.get("fwhm", 3.0))
            r_min = float(lim_cfg.get("inject_min_radius_fwhm", 2.0)) * fwhm_px
            r_max = float(lim_cfg.get("inject_max_radius_fwhm", 6.0)) * fwhm_px
            r_base = float(lim_cfg.get("inject_source_location", 3.0)) * fwhm_px
            
            # Enforce r_min >= target_exclusion_r so sites are never generated inside exclusion zone
            r_min = max(r_min, target_exclusion_r)
            # Ensure valid sampling range; if exclusion zone consumes the whole
            # injection annulus, expand r_max to leave at least one FWHM of room.
            if r_min >= r_max:
                r_max = r_min + max(fwhm_px, 2.0)
                        
            # The cutout must fit: target exclusion zone + injection radius +
            # edge clearance.  A nearby companion can sit outside the initial
            # stamp but still overlap a valid injection aperture near the edge;
            # grow the stamp until every transient exclusion is represented.
            edge_margin = max(3.0 * fwhm_px, 2.0 * aperture_radius_local)
            min_half_size = target_exclusion_r + r_max + edge_margin
            for _ax, _ay in _avoid_positions_cutout():
                _companion_dist = np.hypot(
                    _ax - float(cutout_cx), _ay - float(cutout_cy)
                )
                if np.isfinite(_companion_dist):
                    min_half_size = max(
                        min_half_size,
                        float(_companion_dist) + target_exclusion_r + edge_margin,
                    )
            min_cutout_size = 2 * min_half_size
            
            # Cutout size implied by the current scale.
            location_fwhm_mult = float(lim_cfg.get("inject_source_location", 3.0))
            current_half_size = int(np.ceil(location_fwhm_mult * fwhm_px + base_scale))
            current_cutout_size = 2 * current_half_size

            # Grow the cutout if it cannot fit the required footprint.
            if current_cutout_size < min_cutout_size:
                needed_half_size = min_half_size
                needed_scale = needed_half_size - location_fwhm_mult * fwhm_px
                new_scale = max(base_scale, needed_scale, 10.0)  # minimum 10px scale

                # Re-extract with the larger scale: the initial extraction used
                # a simpler formula that ignores target_exclusion_r and r_max,
                # which can leave every candidate failing edge clearance.
                _old_H, _old_W = int(H), int(W)
                if new_scale > scale_used:
                    scale_used = new_scale
                    _new_cutout, _new_rms, _new_msk, _new_cx, _new_cy = _extract_cutouts(scale_used)
                    if _new_cutout is not None and np.isfinite(_new_cx) and np.isfinite(_new_cy):
                        cutout = _new_cutout
                        cutout_rms = _new_rms
                        cutout_mask = _new_msk
                        background_rms = _new_rms
                        cutout_cx = _new_cx
                        cutout_cy = _new_cy
                        H, W = cutout.shape
                        logger.info(
                            ascii_kv(
                                "Re-extracted injection cutout",
                                [
                                    ("scale", f"{float(base_scale):.1f} -> {float(scale_used):.1f}"),
                                    ("size", f"{_old_W}x{_old_H} -> {int(W)}x{int(H)}"),
                                    ("target", f"{float(_orig_position[0]):.1f}, {float(_orig_position[1]):.1f}"),
                                    ("cutout_cx", f"{float(cutout_cx):.1f}, {float(cutout_cy):.1f}"),
                                    ("needed_half", f"{float(min_half_size):.1f}"),
                                    ("edge_margin", f"{float(edge_margin):.1f}"),
                                    ("r_max", f"{float(r_max):.1f}"),
                                    ("excl", f"{float(target_exclusion_r):.1f}"),
                                ],
                            )
                        )
                    else:
                        logger.warning(
                            "Re-extraction of larger injection cutout failed (scale=%.1f); "
                            "using original cutout (%dx%d). Injection sites may be limited.",
                            float(scale_used), int(W), int(H),
                        )
                else:
                    scale_used = new_scale

            # =================================================================
            # Matched-filter map context for the injection trials.
            # The scan statistic is linear in the data, so each trial map is
            # z_frame + z_stamp: z_frame is an enlarged cutout of the frame's
            # MF map, z_stamp is the injected stamp's own matched-filter map
            # (formed per trial from the shared kernel and an enlarged RMS
            # cutout).  Trials then exercise the shared gate's map rescue
            # leg and map-FAP veto exactly as the production target fit
            # does.  The enlargement (r_out + 5 px margin beyond the image
            # cutout) covers every trial site's null annulus; where the
            # enlarged cutout exceeds the frame the trial map is defined by
            # z_frame alone (partial-cutout NaN fill is excluded by the
            # null's finite-value mask).  All arrays are trial-invariant and
            # travel to pool workers once via the shared-state initializer.
            # =================================================================
            _mf_ctx = None
            if mf_map is not None:
                try:
                    if np.shape(mf_map) != np.shape(_orig_frame):
                        raise ValueError(
                            f"mf_map shape {np.shape(mf_map)} does not "
                            f"match the working image {np.shape(_orig_frame)}"
                        )
                    _mf_phot = local_input_yaml.get("photometry") or {}
                    # Same annulus derivation as the production target fit
                    # (psf.py): detection_empirical_annulus_* in FWHM units.
                    _mf_r_in = (
                        float(
                            _mf_phot.get(
                                "detection_empirical_annulus_in_fwhm", 3.0
                            )
                        )
                        * float(fwhm)
                    )
                    _mf_r_out = (
                        float(
                            _mf_phot.get(
                                "detection_empirical_annulus_out_fwhm", 8.0
                            )
                        )
                        * float(fwhm)
                    )
                    _mf_r_out = max(_mf_r_out, _mf_r_in + 2.0)
                    _mf_scale = float(scale_used) + _mf_r_out + 5.0
                    _mf_res = self.get_cutout(
                        image=mf_map,
                        position=_orig_position,
                        scale_override=_mf_scale,
                    )
                    _mf_z = None
                    if _mf_res is not None and _mf_res[0] is not None:
                        _mf_z = np.asarray(_mf_res[0], dtype=np.float64)
                        _mf_map_cx = float(_mf_res[1])
                        _mf_map_cy = float(_mf_res[2])
                    _mf_rms_big = None
                    # The stamp z must be weighted by the same sigma map
                    # the frame z was built on -- the delivered map sigma
                    # (mf_map_sigma, e.g. sqrt(V_D) on Scorr epochs),
                    # not the trial background_rms (the photometric
                    # error map, which has the source term removed).
                    _mf_sigma_src = (
                        mf_map_sigma
                        if mf_map_sigma is not None
                        else _orig_background_rms
                    )
                    if _mf_z is not None and _mf_sigma_src is not None:
                        if np.ndim(_mf_sigma_src) == 0:
                            _mf_rms_big = (
                                float(_mf_sigma_src)
                                if np.isfinite(_mf_sigma_src)
                                else None
                            )
                        else:
                            _rm_res = self.get_cutout(
                                image=_mf_sigma_src,
                                position=_orig_position,
                                scale_override=_mf_scale,
                            )
                            if _rm_res is not None and _rm_res[0] is not None:
                                _mf_rms_big = np.abs(
                                    np.asarray(_rm_res[0], dtype=np.float64)
                                )
                    _mf_msk_big = None
                    if _mf_z is not None and _orig_mask is not None:
                        _mm_res = self.get_cutout(
                            image=_orig_mask,
                            position=_orig_position,
                            scale_override=_mf_scale,
                        )
                        if _mm_res is not None and _mm_res[0] is not None:
                            _mf_msk_big = np.asarray(
                                _mm_res[0], dtype=bool
                            )
                    _mf_smsk_big = None
                    if _mf_z is not None and mf_map_mask is not None:
                        # The stamp-map support must be the production
                        # hardware/invalid mask (the same mask passed to
                        # matched_filter_snr_map for the frame map) -
                        # never the site-exclusion mask, which also marks
                        # source footprints and would wrongly zero stamp
                        # signal there.
                        _sm_res = self.get_cutout(
                            image=np.asarray(mf_map_mask, dtype=float),
                            position=_orig_position,
                            scale_override=_mf_scale,
                        )
                        if _sm_res is not None and _sm_res[0] is not None:
                            _mf_smsk_big = np.asarray(
                                _sm_res[0], dtype=bool
                            )
                    _mf_fac_big = None
                    if _mf_z is not None and mf_map_factor is not None:
                        try:
                            if np.shape(mf_map_factor) == np.shape(_orig_frame):
                                _fc_res = self.get_cutout(
                                    image=np.asarray(
                                        mf_map_factor, dtype=np.float64
                                    ),
                                    position=_orig_position,
                                    scale_override=_mf_scale,
                                )
                                if _fc_res is not None and _fc_res[0] is not None:
                                    # The factor map is 0 on no-support
                                    # pixels; out-of-frame cutout fill
                                    # (NaN) maps to 0 as well.
                                    _mf_fac_big = np.nan_to_num(
                                        np.asarray(
                                            _fc_res[0], dtype=np.float64
                                        ),
                                        nan=0.0,
                                        posinf=0.0,
                                        neginf=0.0,
                                    )
                            else:
                                logger.debug(
                                    "mf_map_factor shape %s does not match "
                                    "the working image %s; factor ignored.",
                                    np.shape(mf_map_factor),
                                    np.shape(_orig_frame),
                                )
                        except Exception as _fc_exc:
                            logger.debug(
                                "mf_map_factor cutout failed: %s", _fc_exc
                            )
                            _mf_fac_big = None
                    _mf_scan_cfg = _mf_phot.get(
                        "detection_mf_map_scan_radius_px", 1.5
                    )
                    if _mf_scan_cfg is None:
                        _mf_scan_cfg = 1.5
                    if _mf_z is not None and mf_map_kernel is not None:
                        _mf_ctx = {
                            "z_frame": _mf_z,
                            "rms": _mf_rms_big,
                            "mask": _mf_msk_big,
                            "stamp_mask": _mf_smsk_big,
                            "kernel": np.asarray(
                                mf_map_kernel, dtype=np.float64
                            ),
                            # image-cutout coord + dx/dy -> map-cutout coord
                            "dx": _mf_map_cx - float(cutout_cx),
                            "dy": _mf_map_cy - float(cutout_cy),
                            "map_cx": _mf_map_cx,
                            "map_cy": _mf_map_cy,
                            "r_in": _mf_r_in,
                            "r_out": _mf_r_out,
                            "edge": int(mf_map_edge or 0),
                            "min_valid": int(
                                _mf_phot.get(
                                    "detection_mf_map_fap_min_px", 200
                                )
                                or 200
                            ),
                            "scan_radius": float(_mf_scan_cfg),
                            "resel_area": float(mf_map_resel_area or 1.0),
                            "factor": _mf_fac_big,
                        }
                except Exception as _mf_exc:
                    logger.debug(
                        "MF-map injection context failed: %s", _mf_exc
                    )
                    _mf_ctx = None

            # Data-driven initial guess, used only when the caller did not
            # supply a usable one.
            use_annulus_guess = not user_supplied_guess
            if use_annulus_guess:
                try:
                    # S/N-based guess tied to local background scatter:
                    # flux_guess ~= k * sigma_sky * sqrt(Npix). More stable than
                    # a percentile of random annulus mags when the background
                    # mean is biased but the scatter is unchanged. Start well
                    # above threshold so the search begins in the detectable
                    # regime.
                    try:
                        guess_k = float(lim_cfg.get("initial_guess_sigma_mult", 5.0))
                    except Exception:
                        guess_k = 5.0
                    probe_n = int((lim_cfg.get("initial_guess_n_samples", 24)))
                    probe_n = max(8, min(probe_n, 72))
                    probe_r = r_base
                    pts = points_in_circum(probe_r, center=[cutout_cx, cutout_cy], n=probe_n)
                    probe_df = pd.DataFrame(
                        {"x_pix": [p[0] for p in pts], "y_pix": [p[1] for p in pts]}
                    )
                    probe_df = _exclude_positions_overlap(
                        probe_df,
                        [
                            (float(cutout_cx), float(cutout_cy)),
                            *_avoid_positions_cutout(),
                        ],
                        target_exclusion_r,
                    )
                    probe_df = _filter_aperture_validity(
                        probe_df, cutout, aperture_radius_pix=float(aperture_radius_local)
                    )
                    probe_df = _filter_annulus_finite_support(
                        probe_df,
                        cutout,
                        annulus_in_pix=float(annulus_in_local),
                        annulus_out_pix=float(annulus_out_local),
                    )
                    probe_df = _filter_masked_sites(
                        probe_df,
                        cutout_mask,
                        aperture_radius_pix=float(aperture_radius_local),
                    )
                    probe_df = _filter_bright_neighbours(
                        probe_df,
                        cutout,
                        cutout_mask,
                        aperture_radius_pix=float(aperture_radius_local),
                        annulus_in_pix=float(annulus_in_local),
                        annulus_out_pix=float(annulus_out_local),
                        fwhm_pix=float(fwhm_px),
                    )
                    probe_ap = Aperture(input_yaml=local_input_yaml, image=cutout)
                    probe_meas = probe_ap.measure(
                        sources=probe_df,
                        plot=False,
                        background_rms=background_rms,
                        verbose=0,
                    )
                    sigma = np.asarray(probe_meas.get("noiseSky", np.array([])), dtype=float)
                    area = np.asarray(probe_meas.get("area", np.array([])), dtype=float)
                    ok = np.isfinite(sigma) & (sigma > 0) & np.isfinite(area) & (area > 0)
                    if int(np.count_nonzero(ok)) >= 5 and np.isfinite(guess_k) and guess_k > 0:
                        sigma_med = float(np.nanmedian(sigma[ok]))
                        area_med = float(np.nanmedian(area[ok]))
                        flux_guess = float(guess_k) * sigma_med * float(np.sqrt(area_med))
                        if np.isfinite(flux_guess) and flux_guess > 0:
                            initialGuess = float(mag(flux_guess))
                            logger.debug(
                                "Injected limiting magnitude: initial guess from %.1f*sigma*sqrt(Npix) = %.2f (sigma=%.3g, Npix=%.1f, N=%d)",
                                float(guess_k),
                                float(initialGuess),
                                float(sigma_med),
                                float(area_med),
                                int(np.count_nonzero(ok)),
                            )
                    else:
                        logger.debug(
                            "Injected limiting magnitude: sigma-based initial guess unavailable (N=%d); using %.2f",
                            int(np.count_nonzero(ok)),
                            float(initialGuess),
                        )
                except Exception as exc:
                    logger.debug(
                        "Injected limiting magnitude: annulus-based initial guess failed: %s",
                        exc,
                    )
            
            # PSF evaluation grids are built later, once the final cutout shape
            # is known (the grow loop above can change it).

            # =================================================================
            # Oversampling - compute grids ONCE
            # =================================================================
            raw_os = getattr(epsf_model, "oversampling", 1)
            if isinstance(raw_os, (list, tuple, np.ndarray)):
                oversampling = int(raw_os[0])
            elif np.isscalar(raw_os) and raw_os > 1:
                oversampling = int(raw_os)
            else:
                oversampling = 1

            # Grids will be constructed after final cutout shape is known

            # =================================================================
            # PSF calibration: flux=1 -> what instrumental magnitude?
            # =================================================================
            # Resolve the recovery method here: the flux<->magnitude calibration
            # below depends on which photometric convention the reported limit
            # shares (total PSF flux vs aperture flux).
            recovery_method = str(lim_cfg.get("recovery_method", "PSF")).strip().upper()
            # "AUTO" is resolved in main.py to AP vs PSF from do_aperture_ONLY; if unset, prefer PSF.
            if recovery_method in {"AUTO", "DEFAULT", "MATCH_TRANSIENT", "MATCH_TARGET"}:
                logger.warning(
                    "limiting_magnitude.recovery_method=%s was not pre-resolved; using PSF. Set recovery_method explicitly or run from main (auto).",
                    recovery_method,
                )
                recovery_method = "PSF"
            elif recovery_method in {"MCMC", "EMCEE"}:
                recovery_method = "EMCEE"
            elif recovery_method in {"PSF", "AP"}:
                pass
            else:
                logger.warning(
                    "Unknown recovery_method %r; using PSF.",
                    recovery_method,
                )
                recovery_method = "PSF"

            # cutout_cx/cutout_cy are the true target position in cutout
            # coordinates (Cutout2D.position_cutout handles partial cutouts).
            cx, cy = cutout_cx, cutout_cy
            # Must match ``_injection_worker`` rendering.
            psf_unit = _render_epsf_on_cutout(
                epsf_model, H, W, float(cx), float(cy), 1.0
            )

            if recovery_method in ("PSF", "EMCEE"):
                if recovery_method == "PSF":
                    # Estimator bound: the trial fits flux+background at a
                    # FIXED centroid (2-param WLS); the production PSF fit
                    # also fits the centroid, so at equal flux the
                    # production error is larger and its S/N lower.  The
                    # PSF-path limit is therefore a forced-photometry bound:
                    # real blind-detection completeness is <= what is
                    # reported.  recovery_fit_centroid=true approximates the
                    # production fitter at some cost; EMCEE marginalises
                    # over the centroid and needs no such caveat.
                    logger.info(
                        "PSF recovery uses a fixed-centroid WLS flux fit; "
                        "the production PSF fitter also fits the centroid, "
                        "so the reported limit is a forced-photometry bound "
                        "(real detection completeness may be lower). "
                        "recovery_fit_centroid or EMCEE recovery closes "
                        "this gap."
                    )
                # Total-flux convention: inst_mag_psf and the PSF zeropoint are
                # on the *total* PSF flux scale (model.flux integrates over the
                # whole profile), so the unit-flux reference is the full
                # integral of the rendered PSF.  Using the aperture integral
                # here instead injects every source ~1/encircled-fraction too
                # bright, making the reported limit spuriously deep.
                counts_ref_adu = float(np.nansum(psf_unit))
                if not (np.isfinite(counts_ref_adu) and counts_ref_adu > 0):
                    logger.warning(
                        "Total unit-PSF integral not finite; falling back to "
                        "aperture integral for flux_for_mag calibration."
                    )
                    _psf_ap_obj = CircularAperture(
                        (float(cx), float(cy)), r=float(aperture_radius_local)
                    )
                    _psf_phot = AperturePhotometry(
                        psf_unit, _psf_ap_obj, method="exact"
                    )
                    counts_ref_adu = float(np.atleast_1d(_psf_phot.flux)[0])
            else:
                # Aperture convention: inst_mag_ap/zp_ap are on the
                # aperture-flux scale AFTER annulus background subtraction.
                # The annulus contains real PSF-wing flux, so the recovery
                # response per unit injected amplitude is the NET signal
                # (aperture sum minus annulus-estimated background).  Using
                # the gross aperture integral overstates the response, so
                # injected sources would recover fainter than the requested
                # magnitude -- a spuriously shallow limit.  Calibrate with
                # the same Aperture.measure operator used at recovery, on a
                # constant background that cancels in the subtraction and
                # avoids the exact-zero site rejection.
                counts_ref_adu = np.nan
                try:
                    _ap_img = np.asarray(psf_unit, dtype=float) + 100.0
                    _ap_meas = Aperture(
                        input_yaml=local_input_yaml, image=_ap_img
                    ).measure(
                        sources=pd.DataFrame(
                            {"x_pix": [float(cx)], "y_pix": [float(cy)]}
                        ),
                        plot=False,
                        background_rms=None,
                        verbose=0,
                    )
                    # counts_AP is integrated e- over the exposure; convert
                    # back to ADU so the *gain below restores e-.
                    _counts_e = float(_ap_meas["counts_AP"].iloc[0])
                    counts_ref_adu = _counts_e / float(_gain_canon)
                except Exception as _cal_exc:
                    logger.warning(
                        "AP calibration via Aperture.measure failed (%s); "
                        "falling back to gross aperture integral.",
                        _cal_exc,
                    )
                if not (np.isfinite(counts_ref_adu) and counts_ref_adu > 0):
                    _psf_ap_obj = CircularAperture(
                        (float(cx), float(cy)), r=float(aperture_radius_local)
                    )
                    _psf_phot = AperturePhotometry(
                        psf_unit, _psf_ap_obj, method="exact"
                    )
                    counts_ref_adu = float(np.atleast_1d(_psf_phot.flux)[0])
            # Convert to e-: Aperture.measure works on image*gain. Without this,
            # _flux_for_mag_cached divides e- by ADU, so F_amp is gainx too
            # large, every injected source is gainx too bright, and the limit is
            # ~2.5*log10(gain) mag spuriously deep.
            counts_ref = counts_ref_adu * float(_gain_canon)  # now in e-
            # F_ref = counts_ref (e-) / exposure_time -> e-/s, same units as flux_AP
            exposure_time = float(local_input_yaml["exposure_time"])
            if exposure_time <= 0 or not np.isfinite(exposure_time):
                logger.warning("Invalid exposure_time (%s) in limits calculation", exposure_time)
                F_ref = np.nan
            else:
                F_ref = counts_ref / exposure_time

            # Bad calibration would corrupt every injected flux; abort early.
            if not (np.isfinite(counts_ref) and counts_ref > 0
                    and np.isfinite(F_ref) and F_ref > 0):
                logger.error(
                    f"PSF calibration failed: counts_ref_adu=\n"
                    f"    {counts_ref_adu:.4e}, counts_ref(e-)={counts_ref:.4e},\n"
                    f"    F_ref={F_ref:.4e} (both must be finite and positive).\n"
                    f"    PSF sum={np.sum(psf_unit):.4e}, shape={psf_unit.shape},\n"
                    f"    oversampling={oversampling}, gain={_gain_canon:.4g} e/ADU"
                )
                if _return_details:
                    return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": locals().get('completeness_target', 0.5), "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                return np.nan

            # Memoised so repeated calls at the same magnitude are free.
            def flux_for_mag(m: float) -> float:
                """Return ePSF flux parameter to inject for instrumental magnitude m."""
                return _flux_for_mag_cached(m, counts_ref, exposure_time)

            # Sanity round-trip: flux_for_mag(mag(F_ref)) should equal 1.0.
            mag_at_unit_flux = float(mag(float(F_ref)))
            f_roundtrip = float(flux_for_mag(mag_at_unit_flux))
            if np.isfinite(f_roundtrip) and abs(f_roundtrip - 1.0) > 1e-6:
                logger.warning(
                    "PSF flux calibration round-trip differs from 1.0 (got %.8f). "
                    "Check oversampling and that flux_for_mag uses the same aperture radius as recovery.",
                    f_roundtrip,
                )

            # =================================================================
            # Choose quiet injection sites
            # =================================================================
            # effective_snr_limit was validated above (finite, > 0); pass it to
            # the workers so they never see an unvalidated threshold.
            # recovery_method was already resolved before the PSF calibration.
            snr_limit = effective_snr_limit
            completeness_target = float(lim_cfg.get("completeness_target", 0.5))
            if not np.isfinite(completeness_target):
                completeness_target = 0.5
            # The bracket requires c_faint < target, impossible at 0; at 1.0
            # it needs exactly 100% recovery, unreachable with finite trials.
            if not (0.0 < completeness_target < 1.0):
                logger.warning(
                    "completeness_target=%s outside (0, 1); clipping.",
                    completeness_target,
                )
                completeness_target = float(
                    np.clip(completeness_target, 0.01, 0.99)
                )

            # Option to disable quiet site selection for more representative
            # limiting magnitude.  Default matches default_input.yml (False =
            # representative sites); quiet sites bias the limit spuriously faint.
            use_quiet_sites = bool(lim_cfg.get("inject_use_quiet_sites", False))

            completeness_solver = str(lim_cfg.get("completeness_solver", "bisect")).strip().lower()
            if completeness_solver not in {"bisect", "logistic_mle", "logistic_emcee"}:
                logger.warning(
                    "Unknown completeness_solver=%r; using 'bisect'.",
                    completeness_solver,
                )
                completeness_solver = "bisect"

            # emcee recovery should run serial (each trial is expensive and models
            # are not guaranteed to pickle cleanly across platforms).
            if recovery_method == "EMCEE":
                n_jobs = 1
            # Beta is still computed with the canonical n=3 aperture formalism for
            # diagnostics/plots, but it is not used for detection gating.
            beta_n = float(BETA_APERTURE_SIGMA_N)
            # Monte Carlo settings for injection/recovery.
            # Too few sites/jitters makes the completeness curve look jagged.
            sourceNum = int(lim_cfg.get("injection_n_sites", 30))
            sourceNum = max(8, min(sourceNum, 200))
            redo_default = int(lim_cfg.get("injection_jitter_repetitions", 5))
            redo_default = max(1, min(redo_default, 20))
            injection_df = pd.DataFrame()

            # -----------------------------------------------------------------
            # Generate candidate injection sites, then select ~100 final sites
            # spread uniformly around the target.
            #
            #   * Representative (default): stratified annular candidates +
            #     farthest-point selection; no bias toward quiet patches.
            #   * Quiet: rank candidates by quietness/similarity, then
            #     farthest-point select from the top-ranked pool.
            # -----------------------------------------------------------------
            n_final = int(lim_cfg.get("inject_final_n_sites",
                                      lim_cfg.get("inject_quiet_n_sites", 100)))
            # Floor of 6: the completeness fit needs a handful of distinct
            # sites to stay honest on spatially varying backgrounds; fewer
            # than that measures a single spot rather than a field limit.
            n_final = max(6, min(n_final, 500))

            # Candidate pool: a modest multiple of the final count, enough to
            # survive filtering without paying per-candidate cost on thousands.
            n_candidates = int(lim_cfg.get("inject_candidate_n_sites", 0))
            if n_candidates <= 0:
                n_candidates = max(3 * n_final, 40)
            n_candidates = max(30, min(n_candidates, 5000))

            # Legacy key kept for backward compatibility but no longer drives
            # heavy jitter/KMeans workloads.
            redo_default = int(lim_cfg.get("injection_jitter_repetitions", 3))
            redo_default = max(1, min(redo_default, 20))

            r_min_with_jitter = float(r_min) + 1.0
            r_min_with_jitter = min(r_min_with_jitter, float(r_max))

            # Fibonacci-spiral candidates give area-uniform coverage; a small
            # jitter keeps different seeds from landing on identical points.
            cand_df = _stratified_annular_candidates(
                n_candidates,
                cutout_cx, cutout_cy,
                r_min_with_jitter, r_max,
                self._rng,
                jitter_pix=0.5,
            )

            # Geometric constraints first (cheapest).
            n0 = int(len(cand_df))
            _transient_positions_cut = [
                (float(cutout_cx), float(cutout_cy)),
                *_avoid_positions_cutout(),
            ]
            cand_df = _exclude_positions_overlap(
                cand_df, _transient_positions_cut, target_exclusion_r
            )
            n1 = int(len(cand_df))
            cand_df = _filter_edge_clearance(cand_df, W, H, edge_margin)
            n2 = int(len(cand_df))

            # Aperture disk must be fully finite; the annulus may contain NaNs
            # but needs enough finite pixels for a background/noise estimate.
            cand_df = _filter_aperture_validity(
                cand_df, cutout, aperture_radius_pix=float(aperture_radius_local)
            )
            n3 = int(len(cand_df))
            cand_df = _filter_annulus_finite_support(
                cand_df,
                cutout,
                annulus_in_pix=float(annulus_in_local),
                annulus_out_pix=float(annulus_out_local),
            )
            n4 = int(len(cand_df))

            # Drop sites whose aperture overlaps masked/detected-source
            # pixels (host galaxy, neighbours): real flux under the
            # injected PSF biases recovery regardless of the trials.
            cand_df = _filter_masked_sites(
                cand_df,
                cutout_mask,
                aperture_radius_pix=float(aperture_radius_local),
            )
            n5 = int(len(cand_df))

            # Drop sites sitting in a bright neighbour's PSF wings or
            # hiding a compact unmasked source: its flux biases every
            # injected recovery high, faking detections.
            cand_df = _filter_bright_neighbours(
                cand_df,
                cutout,
                cutout_mask,
                aperture_radius_pix=float(aperture_radius_local),
                annulus_in_pix=float(annulus_in_local),
                annulus_out_pix=float(annulus_out_local),
                fwhm_pix=float(fwhm_px),
                min_keep=int(n_final),
            )
            n6 = int(len(cand_df))

            # Drop sites contaminated by bright-star subtraction residuals
            # (elevated local variance or biased mean).
            cand_df = _filter_pixel_statistics(
                cand_df,
                cutout,
                aperture_radius_pix=float(aperture_radius_local),
                rms_map=cutout_rms,
            )
            n7 = int(len(cand_df))

            logger.info(
                ascii_kv(
                    "Injection candidate attrition",
                    [
                        ("generated", f"{n0}"),
                        ("excl_target", f"{n1}"),
                        ("edge", f"{n2}"),
                        ("aperture_validity", f"{n3}"),
                        ("annulus_support", f"{n4}"),
                        ("masked_sites", f"{n5}"),
                        ("bright_neighbour", f"{n6}"),
                        ("pixel_stats", f"{n7}"),
                        ("cutout", f"{int(W)}x{int(H)}"),
                        ("center", f"{float(cutout_cx):.1f}, {float(cutout_cy):.1f}"),
                        ("r_min", f"{float(r_min_with_jitter):.1f}"),
                        ("r_max", f"{float(r_max):.1f}"),
                        ("edge_margin", f"{float(edge_margin):.1f}"),
                        ("ap_r", f"{float(aperture_radius_local):.1f}"),
                        ("annulus_in", f"{float(annulus_in_local):.1f}"),
                        ("annulus_out", f"{float(annulus_out_local):.1f}"),
                    ],
                )
            )

            if len(cand_df) == 0:
                logger.warning(
                    "No valid candidate sites after NaN/edge/exclusion filtering; cannot run injected limiting magnitude."
                )
                if _return_details:
                    return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": locals().get('completeness_target', 0.5), "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                return np.nan

            if use_quiet_sites:
                # ----------------------------------------------------------
                # Quiet-site mode: rank candidates by quietness + annulus
                # similarity, then select final sites with farthest-point
                # sampling for spatial uniformity (replaces heavy
                # jitter + KMeans pipeline).
                # ----------------------------------------------------------
                target_mean, target_std = _calculate_annulus_statistics(
                    cutout_cx, cutout_cy, cutout,
                    float(annulus_in_local), float(annulus_out_local)
                )
                logger.debug(
                    "Target annulus statistics: mean=%.3f, std=%.3f",
                    target_mean, target_std
                )

                # Site S/N feeds the quietness ranking below.
                ini_ap = Aperture(input_yaml=local_input_yaml, image=cutout)
                cand_df = ini_ap.measure(
                    sources=cand_df,
                    plot=False,
                    background_rms=cutout_rms,
                    verbose=0,
                )
                cand_df = _robust_site_snr(cand_df)

                # Per-candidate annulus stats feed the similarity ranking.
                ann_means = []
                ann_stds = []
                for _, row in cand_df.iterrows():
                    mean, std = _calculate_annulus_statistics(
                        row["x_pix"], row["y_pix"], cutout,
                        float(annulus_in_local), float(annulus_out_local)
                    )
                    ann_means.append(mean)
                    ann_stds.append(std)
                cand_df = cand_df.assign(
                    _annulus_mean=ann_means,
                    _annulus_std=ann_stds
                )

                snr_col = np.asarray(cand_df.get("SNR", np.nan), dtype=float)
                mean_col = np.asarray(cand_df.get("_annulus_mean", np.nan), dtype=float)
                std_col = np.asarray(cand_df.get("_annulus_std", np.nan), dtype=float)

                mean_diff = np.abs(mean_col - target_mean) if np.isfinite(target_mean) else np.zeros_like(mean_col)
                std_diff = np.abs(std_col - target_std) if np.isfinite(target_std) else np.zeros_like(std_col)
                mean_sim = mean_diff / (np.abs(target_mean) + 1e-6) if np.isfinite(target_mean) and target_mean != 0 else mean_diff
                std_sim = std_diff / (np.abs(target_std) + 1e-6) if np.isfinite(target_std) and target_std != 0 else std_diff

                similarity_weight = 0.3
                snr_weight = 0.7
                combined_score = snr_weight * np.abs(snr_col) + similarity_weight * (mean_sim + std_sim)

                cand_df = cand_df.assign(_combined_score=combined_score)
                cand_df = cand_df[np.isfinite(cand_df["_combined_score"])].copy()

                if len(cand_df) == 0:
                    logger.warning(
                        "All candidate sites have non-finite scores; cannot find injection sites."
                    )
                    if _return_details:
                        return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": locals().get('completeness_target', 0.5), "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                    return np.nan

                # Sort by combined score (lower = quieter + more similar).
                cand_df = cand_df.sort_values("_combined_score", ascending=True).reset_index(drop=True)

                # Build a ranked pool of ~3x final count, then farthest-point
                # select from it so chosen sites are both quiet and spatially
                # spread out.
                pool_size = min(3 * n_final, len(cand_df))
                pool_df = cand_df.head(pool_size).copy()
                pool_coords = np.column_stack([pool_df["x_pix"].values, pool_df["y_pix"].values])
                chosen_idx = _farthest_point_select(pool_coords, n_final)
                injection_df = pool_df.iloc[chosen_idx][["x_pix", "y_pix"]].reset_index(drop=True)

                selected_mean_snr = float(np.mean(np.abs(pool_df.iloc[chosen_idx]["SNR"])))
                logger.info(
                    "Quiet site selection: %d valid candidates -> ranked pool of %d -> "
                    "%d final sites via farthest-point sampling (mean |S/N|=%.3f).",
                    int(len(cand_df)), int(pool_size), int(len(injection_df)),
                    selected_mean_snr,
                )

            else:
                # ----------------------------------------------------------
                # Representative-site mode (default):
                # Select final sites from the valid candidate pool using
                # farthest-point sampling for maximal spatial uniformity.
                # No bias toward quiet patches -- the limit reflects the
                # actual local background distribution.
                # ----------------------------------------------------------
                cand_coords = np.column_stack([cand_df["x_pix"].values, cand_df["y_pix"].values])
                chosen_idx = _farthest_point_select(cand_coords, n_final)
                injection_df = cand_df.iloc[chosen_idx][["x_pix", "y_pix"]].reset_index(drop=True)
                logger.info(
                    "Representative site selection: %d valid candidates -> %d final sites "
                    "via farthest-point sampling (target=%d).",
                    int(len(cand_df)), int(len(injection_df)), int(n_final),
                )
                
            sourceNum = int(len(injection_df))

            if sourceNum < 10:
                # Repeated jittered trials share a site, so the effective
                # sample is sourceNum, not sourceNum x reps: a few-site
                # limit carries site-selection bias its binomial error
                # does not capture.
                logger.warning(
                    "Limiting-magnitude injection uses only %d independent "
                    "site(s); the reported limit is a few-site estimate "
                    "whose error does not include site-selection bias.",
                    sourceNum,
                )

            H_final, W_final = cutout.shape

            # Largest target-centred injection radius that keeps a
            # 1-FWHM clearance inside the final cutout bounds; used only
            # for the diagnostic warning below (out-of-bounds sites are
            # dropped by the bounds filter, not re-generated).
            margin_r = float(np.ceil(fwhm_px))
            max_safe_r = min(
                cutout_cx - margin_r,
                W_final - 1 - cutout_cx - margin_r,
                cutout_cy - margin_r,
                H_final - 1 - cutout_cy - margin_r,
            )

            x_pix_arr = injection_df["x_pix"].to_numpy()
            y_pix_arr = injection_df["y_pix"].to_numpy()
            n_sites = len(injection_df)

            # Drop out-of-bounds sites rather than clipping them to the edge.
            margin = float(np.ceil(fwhm))
            valid_mask = (
                (x_pix_arr >= margin) & (x_pix_arr <= W_final - 1 - margin) &
                (y_pix_arr >= margin) & (y_pix_arr <= H_final - 1 - margin)
            )
            if valid_mask.sum() < 3:
                logger.warning(
                    f"Too few injection sites within cutout bounds ({int(valid_mask.sum())}/{len(x_pix_arr)}); "
                    f"max safe injection radius is {float(max_safe_r):.1f} px "
                    f"(configured r_max={float(r_max):.1f} px) - "
                    "consider increasing cutout size or reducing inject_max_radius_fwhm"
                )
            x_pix_arr = x_pix_arr[valid_mask]
            y_pix_arr = y_pix_arr[valid_mask]
            n_sites = len(x_pix_arr)
            if n_sites == 0:
                logger.warning("No valid injection sites after bounds filtering; aborting.")
                if _return_details:
                    return {"inject_lmag": np.nan, "inject_lmag_err": np.nan, "bracket_steps": [], "bisect_steps": [], "completeness_target": locals().get('completeness_target', 0.5), "detection_cutoff": detection_cutoff, "zeropoint": zeropoint, "recovery_method": None, "snr_limit": None, "image_zeropoint": image_zeropoint, "injection_psf": locals().get("injection_psf_kind", "unknown")}
                return np.nan

            # injection_df positions are already jittered from site selection;
            # these are the final trial positions.
            _x_inj_all = x_pix_arr
            _y_inj_all = y_pix_arr

            # Base seed for deterministic per-task draws (Poisson source
            # noise, jitter repetitions).  Drawn from self._rng so the
            # rng_seed config keeps runs reproducible.
            _seed_base = int(self._rng.integers(0, 2**31 - 1))
            
            # Default serial; cap workers to avoid HPC fork/resource limits.
            n_jobs = n_jobs if n_jobs is not None else 1
            n_jobs = max(1, min(n_jobs, 8))

            # =================================================================
            # Trial runner - captures the shared pool from the outer scope.
            # The pool is created once for the whole search; the original code
            # created a Pool() per magnitude evaluation.
            # =================================================================

            def run_trials_at_mag(
                m: float,
                redo: int = None,
                pool=None,
                *,
                return_flags: bool = False,
                stream: str = "field",
                piggyback: bool = True,
            ):
                """
                Inject at *m* and return summary statistics.

                ``stream="field"`` injects at the pre-jittered annulus sites
                (_x_inj_all/_y_inj_all); ``stream="target"`` repeats the
                trial at the target pixel itself (only meaningful for a
                non-detection, where that pixel carries no real source).
                The two streams keep separate caches: the field stream
                measures completeness over the local site distribution,
                the target stream measures it at the requested position.

                Per-trial detection flags are retained in ``_flag_cache``
                (n_sites x n_reps bools per magnitude -- negligible) so the
                post-search logistic fit and site-bootstrap uncertainty need
                no extra photometry trials.  Raw trial products
                (fluxes/errs/gate extras) live in ``_fe_cache`` so the gate
                can be re-evaluated under a rescaled error or a different
                S/N threshold without rerunning photometry.
                """
                nonlocal _uncal_n_total
                if stream == "target":
                    _t_cache = _target_trial_cache
                    _f_cache = _target_flag_cache
                    _e_cache = _target_fe_cache
                    x_inj_all = _target_x_arr
                    y_inj_all = _target_y_arr
                    reps_default = _target_n_reps
                else:
                    _t_cache = _trial_cache
                    _f_cache = _flag_cache
                    _e_cache = _fe_cache
                    x_inj_all = _x_inj_all
                    y_inj_all = _y_inj_all
                    reps_default = int(redo_default)

                # Field evaluations piggyback the target stream so every
                # magnitude on the field search grid also gets a target-
                # position completeness estimate (cheap: one position,
                # n_reps draws).
                if (
                    stream == "field"
                    and piggyback
                    and _target_stream_on
                ):
                    run_trials_at_mag(
                        m, pool=pool, stream="target", piggyback=False
                    )

                # Repetitions: rep 0 injects at the site position; later reps
                # take a deterministic sub-pixel offset and an independent
                # Poisson seed, so each rep is a fresh realization rather
                # than an identical copy.  All draws are seeded from
                # _seed_base, preserving rng_seed reproducibility.
                n_reps = (
                    max(1, int(redo)) if redo is not None else reps_default
                )

                # Full precision key: bisection evaluates nearby magnitudes.
                # Keys stay magnitude-only because downstream code parses
                # them as floats; a cached entry is only reused when its
                # flag count matches the requested rep count.
                cache_key = f"{m:.12f}"
                if cache_key in _t_cache:
                    _cached_flags = _f_cache.get(cache_key)
                    _n_expect = len(x_inj_all) * n_reps
                    if (
                        _cached_flags is not None
                        and len(_cached_flags) == _n_expect
                    ):
                        if not return_flags:
                            return _t_cache[cache_key]
                        return (*_t_cache[cache_key], _cached_flags)

                # Raw-product fallback: entries already in the raw-product
                # cache (primed by a previous call, or stored by a fresh
                # run whose rep count no longer matches the request) are
                # re-gated under this call's threshold/config instead of
                # rerunning photometry.
                _row = _e_cache.get(cache_key)
                if _row is not None:
                    _ef, _fl, _fe = _row[0], _row[1], _row[2]
                    _gx = _row[3] if len(_row) > 3 else None
                    _fe_stat = _row[4] if len(_row) > 4 else _fe
                    det_flags = _recovered_detection_flags(
                        _fl,
                        _scale_error_with_systematics(
                            _fe, _fe_stat, _gate_err_scale["k"]
                        ),
                        _ef,
                        snr_limit,
                        lim_cfg,
                        phot_cfg=local_input_yaml.get("photometry") or {},
                        gates=_gx,
                        do_aperture_only=(
                            str(recovery_method).strip().upper() == "AP"
                        ),
                    )
                    det_rate = (
                        float(det_flags.mean()) if len(det_flags) else 0.0
                    )
                    _res = (
                        det_rate,
                        np.nan,
                        (
                            float(np.nanmedian(_fl))
                            if np.isfinite(_fl).any()
                            else np.nan
                        ),
                        (
                            float(np.nanmedian(_fe))
                            if np.isfinite(_fe).any()
                            else np.nan
                        ),
                    )
                    _t_cache[cache_key] = _res
                    _f_cache[cache_key] = det_flags
                    if not return_flags:
                        return _res
                    return (*_res, det_flags)

                F = flux_for_mag(m)

                # Recovered-quantity reference for the flux-ratio gate, on the
                # same scale as what the method reports: the ePSF amplitude
                # for PSF/EMCEE, the aperture rate (e-/s) for AP.
                if str(recovery_method).strip().upper() == "AP":
                    expected_flux = float(10.0 ** (-0.4 * float(m)))
                else:
                    expected_flux = float(F)

                jitter_pix = float(
                    lim_cfg.get("injection_jitter_pix", 0.5)
                )
                _m_key = int(round(float(m) * 1e6)) & 0x3FFFFFFF
                if stream == "target":
                    # Stream salt: target trials reuse task index 0..n_reps-1,
                    # which collides with field site-0 draws at the same m.
                    _m_key ^= 0x2AAAAAAA
                task_specs = []
                for n in range(len(x_inj_all)):
                    for r in range(n_reps):
                        task_idx = n * n_reps + r
                        seed = int(
                            np.random.SeedSequence(
                                [_seed_base, _m_key, task_idx]
                            ).generate_state(1, dtype=np.uint64)[0]
                        )
                        x_t = float(x_inj_all[n])
                        y_t = float(y_inj_all[n])
                        if r > 0 and jitter_pix > 0:
                            jr = np.random.default_rng(
                                np.random.SeedSequence(
                                    [_seed_base, _m_key, task_idx, 991]
                                )
                            )
                            _ang = jr.uniform(0.0, 2.0 * np.pi)
                            _rad = jitter_pix * float(np.sqrt(jr.uniform()))
                            x_t += _rad * np.cos(_ang)
                            y_t += _rad * np.sin(_ang)
                        task_specs.append((x_t, y_t, F, expected_flux, seed))

                if pool is not None:
                    # Shared state was broadcast once via the pool initializer;
                    # only the per-task tuple is pickled.
                    results = list(pool.map(_injection_worker_shared, task_specs))
                else:
                    tasks = [
                        (
                            tx,
                            ty,
                            F,
                            cutout,
                            oversampling,
                            epsf_model,
                            local_input_yaml,
                            background_rms,
                            snr_limit,
                            beta_n,
                            recovery_method,
                            expected,
                            seed,
                            _mf_ctx,
                        )
                        for (tx, ty, _Fa, expected, seed) in task_specs
                    ]
                    results = [_injection_worker(t) for t in tasks]

                det_flags = np.array([r[0] for r in results], dtype=bool)
                betas = np.array([r[1] for r in results], dtype=float)
                recovered_fluxes = np.array([r[2] for r in results], dtype=float)
                recovered_flux_errs = np.array([r[3] for r in results], dtype=float)
                gate_extras = [
                    r[5] if len(r) > 5 and isinstance(r[5], dict) else None
                    for r in results
                ]
                recovered_flux_errs_stat = np.array(
                    [
                        g.get("flux_err_stat", e)
                        if isinstance(g, dict)
                        else e
                        for g, e in zip(gate_extras, recovered_flux_errs)
                    ],
                    dtype=float,
                )

                # Calibrated-gate mode: rebuild the detection flag under
                # errors inflated by the empirical calibration factor so the
                # injection gate matches the (scaled) S/N used for the real
                # detection flag.  The raw per-trial flux/err are kept so the
                # gate can be re-evaluated once the factor is measured.
                if _gate_err_scale["k"] != 1.0:
                    det_flags = _recovered_detection_flags(
                        recovered_fluxes,
                        _scale_error_with_systematics(
                            recovered_flux_errs,
                            recovered_flux_errs_stat,
                            _gate_err_scale["k"],
                        ),
                        expected_flux,
                        snr_limit,
                        lim_cfg,
                        phot_cfg=local_input_yaml.get("photometry") or {},
                        gates=gate_extras,
                        do_aperture_only=(str(recovery_method).strip().upper() == "AP"),
                    )

                # Collect (true, measured, err) per trial for the empirical
                # uncertainty calibration.  All finite trials count, detected
                # or not: the z-score is scale-free, and restricting to
                # detections would bias the coverage statistics.
                # For PSF/EMCEE the recovered flux is the model flux parameter
                # (total-flux scale), directly comparable to F_amp; for AP the
                # recovered flux is the aperture rate in e-/s, whose true value
                # is 10^(-0.4m) by construction of flux_for_mag/counts_ref.
                if _uncal_collect:
                    if _uncal_method in ("PSF", "EMCEE", "MCMC"):
                        _f_true = float(F)
                    else:
                        _f_true = float(10.0 ** (-0.4 * float(m)))
                    for _rf, _rfe, _gx in zip(
                        recovered_fluxes, recovered_flux_errs_stat, gate_extras
                    ):
                        if (
                            isinstance(_gx, dict)
                            and _gx.get(_INJ_REJECT_FLAG)
                            in _INJ_SITE_REJECT_REASONS
                        ):
                            # Rejected before photometry ran: the site is
                            # unusable, not a fit that produced no usable
                            # error -- do not count it against the
                            # calibration sample.
                            continue
                        _uncal_n_total += 1
                        if np.isfinite(_rf) and np.isfinite(_rfe) and _rfe > 0:
                            _uncal_rows.append((_f_true, float(_rf), float(_rfe)))
                # Surface worker exceptions: a systematic failure would otherwise
                # masquerade as 0% completeness with no diagnostic output.
                trial_errors = [r[4] for r in results if len(r) > 4 and r[4]]
                if trial_errors:
                    unique_errors = sorted(set(trial_errors))
                    logger.warning(
                        "inject m=%+.3f: %d/%d trials raised exceptions "
                        "(first: %s%s)",
                        m, len(trial_errors), len(results), unique_errors[0],
                        f" (+{len(unique_errors) - 1} more)" if len(unique_errors) > 1 else "",
                    )

                # Trials rejected before the detection gate carry the
                # reason in their gate-extras marker dict: site rejections
                # (unusable pixels) are bounds on what this image can
                # measure at those positions, while post-fit failures keep
                # the "fitter artifact" semantics.  A bare non-dict extras
                # means the worker raised (already logged above).
                _rej_counts: dict = {}
                for g in gate_extras:
                    if isinstance(g, dict):
                        _rr = g.get(_INJ_REJECT_FLAG)
                        if isinstance(_rr, str) and _rr:
                            _rej_counts[_rr] = _rej_counts.get(_rr, 0) + 1
                _n_no_fit = sum(
                    1 for g in gate_extras if not isinstance(g, dict)
                )
                _n_silent_fails = max(0, _n_no_fit - len(trial_errors))
                _n_site_rej = sum(
                    n
                    for k, n in _rej_counts.items()
                    if k in _INJ_SITE_REJECT_REASONS
                )
                _n_fitter_fails = (
                    _rej_counts.get("fit_failed", 0) + _n_silent_fails
                )
                if _n_site_rej > 0:
                    _rej_detail = ", ".join(
                        "%s x%d" % (_rk, _rn)
                        for _rk, _rn in sorted(_rej_counts.items())
                        if _rk in _INJ_SITE_REJECT_REASONS
                    )
                    _rej_line = (
                        "inject m=%+.3f: %d/%d %s trials rejected at "
                        "masked/invalid site(s) before photometry (%s)%s"
                        % (
                            m,
                            _n_site_rej,
                            len(results),
                            recovery_method,
                            _rej_detail,
                            "  [target]" if stream == "target" else "",
                        )
                    )
                    if _n_site_rej >= max(1, 0.5 * len(results)):
                        # Sites are fixed across magnitudes, so the same
                        # rejections recur at every m - warn once per
                        # stream, keep the rest at debug.
                        _rej_sig = (
                            stream,
                            tuple(sorted(_rej_counts.items())),
                        )
                        if _rej_sig not in _site_reject_warned:
                            _site_reject_warned.add(_rej_sig)
                            logger.warning(
                                "%s - site rejection, not a fitter "
                                "artifact: the completeness drop at "
                                "these positions is a site-usability "
                                "bound, not a measured depth.  Identical "
                                "rejections at later magnitudes are "
                                "logged at debug.",
                                _rej_line,
                            )
                        else:
                            logger.debug("%s", _rej_line)
                    else:
                        logger.debug("%s", _rej_line)
                if _n_fitter_fails > 0:
                    logger.debug(
                        "inject m=%+.3f: %d/%d trials produced no "
                        "photometry result (non-finite fit before the "
                        "detection gate)%s",
                        m,
                        _n_fitter_fails,
                        len(results),
                        "  [target]" if stream == "target" else "",
                    )
                    if _n_fitter_fails >= max(1, 0.5 * len(results)):
                        logger.warning(
                            "inject m=%+.3f: %d/%d %s trials produced no "
                            "photometry result - if systematic rather than "
                            "Poisson-limited, the completeness drop is a "
                            "fitter artifact, not a depth limit.",
                            m,
                            _n_fitter_fails,
                            len(results),
                            recovery_method,
                        )

                _rate = float(det_flags.mean()) if len(det_flags) else 0.0
                _n_det = int(det_flags.sum())
                _n_tot = len(det_flags)
                logger.debug(
                    "inject m=%+7.3f -> %5.1f%%  (%d/%d detected)%s",
                    m,
                    100.0 * _rate,
                    _n_det,
                    _n_tot,
                    "  [target]" if stream == "target" else "",
                )
                _inject_probe_rows.append(
                    (
                        f"{m:+.3f}" + ("T" if stream == "target" else ""),
                        str(_n_tot),
                        f"{100.0 * _rate:.1f}",
                    )
                )

                det_rate = float(det_flags.mean()) if len(det_flags) else 0.0
                beta_med = float(np.nanmedian(betas)) if betas.size else np.nan
                flux_med = (
                    float(np.nanmedian(recovered_fluxes))
                    if np.isfinite(recovered_fluxes).any()
                    else np.nan
                )
                flux_err_med = (
                    float(np.nanmedian(recovered_flux_errs))
                    if np.isfinite(recovered_flux_errs).any()
                    else np.nan
                )

                _t_cache[cache_key] = (det_rate, beta_med, flux_med, flux_err_med)
                _f_cache[cache_key] = det_flags
                _e_cache[cache_key] = (
                    float(expected_flux),
                    recovered_fluxes,
                    recovered_flux_errs,
                    gate_extras,
                    recovered_flux_errs_stat,
                )
                if return_flags:
                    return det_rate, beta_med, flux_med, flux_err_med, det_flags
                return det_rate, beta_med, flux_med, flux_err_med

            # =================================================================
            # Single ProcessPoolExecutor for the ENTIRE search (or serial if n_jobs==1)
            # =================================================================
            inject_lmag = np.nan
            inject_lmag_err = np.nan
            inject_lmag_raw = np.nan  # pre-calibration crossing when the S/N gate is scaled
            _snr_gate_factor = 1.0    # empirical error-scale applied to the detection gate
            # The factor the calibration actually measured, before the
            # corrected-crossing solve may roll the gate back to 1.0 --
            # recorded so the details can distinguish "k measured ~1"
            # from "k measured, applied, then reverted".
            _cal_factor_measured = np.nan
            bracket_steps: list[tuple] = []
            bisect_steps: list[tuple] = []
            # Index into bisect_steps where the calibrated-gate re-solve's
            # mids begin (None when the correction never ran or was
            # reverted); the completeness plot breaks the arrow chain
            # there instead of drawing a phase-jump connector.
            _corr_bisect_start = None
            # Per-magnitude probe history for the INFO-level injection
            # table; the per-trial lines themselves stay at DEBUG.
            _inject_probe_rows: list[tuple] = []
            # Site-rejection warnings are emitted once per (stream, reason)
            # signature since the same unusable sites recur at every m.
            _site_reject_warned: set = set()
            _trial_cache: dict[str, tuple] = {}
            _flag_cache: dict[str, np.ndarray] = {}
            # Per-magnitude raw trial results so the detection gate can be
            # re-evaluated under the calibrated error scale without rerunning
            # photometry: cache_key -> (expected_flux, recovered_fluxes,
            # recovered_errs), where expected_flux is on the recovery
            # method's own scale (model amplitude for PSF/EMCEE, e-/s for AP).
            _fe_cache: dict[str, tuple] = {}
            # Error-scale factor applied to the detection gate.  Set to the
            # empirical uncertainty-calibration factor once the search has
            # collected enough trials to measure it.
            _gate_err_scale = {"k": 1.0}

            # Target-position stream: when the target is a non-detection its
            # pixel carries only sky+noise, so injecting there measures the
            # depth at the requested position rather than only over the
            # annulus (where host gradients / subtraction residuals make the
            # median site noise a biased proxy for the target pixel).  The
            # field stream stays the generic-depth measurement; both are
            # reported separately downstream.
            _target_trial_cache: dict[str, tuple] = {}
            _target_flag_cache: dict[str, np.ndarray] = {}
            _target_fe_cache: dict[str, tuple] = {}

            _inj_at_tgt = lim_cfg.get("inject_at_target", "auto")
            _tgt_allowed = str(_inj_at_tgt).strip().lower() not in (
                "false", "0", "off", "no",
            )
            if target_is_nondetection is None:
                # Caller did not classify the target: run the stream when
                # the config does not explicitly disable it.
                _target_stream_on = _tgt_allowed
            else:
                _target_stream_on = bool(target_is_nondetection) and _tgt_allowed

            _target_x_arr = np.asarray([cutout_cx], dtype=float)
            _target_y_arr = np.asarray([cutout_cy], dtype=float)
            try:
                _tnr = lim_cfg.get("inject_target_n_reps", None)
                _target_n_reps = (
                    4 * max(1, int(redo_default))
                    if _tnr is None or int(_tnr) <= 0
                    else int(_tnr)
                )
            except (TypeError, ValueError):
                _target_n_reps = 4 * max(1, int(redo_default))
            _target_n_reps = max(1, min(_target_n_reps, 200))
            if _target_stream_on:
                _t_margin = float(np.ceil(fwhm))
                _t_ok = (
                    cutout_cx >= _t_margin
                    and cutout_cx <= W_final - 1 - _t_margin
                    and cutout_cy >= _t_margin
                    and cutout_cy <= H_final - 1 - _t_margin
                )
                if not _t_ok:
                    _target_stream_on = False
                    logger.warning(
                        "Target-position injection disabled: target pixel "
                        "lies within one FWHM of the cutout edge."
                    )
                else:
                    logger.info(
                        "Target-position injection stream enabled "
                        "(%d reps/magnitude at %.1f, %.1f).",
                        _target_n_reps, cutout_cx, cutout_cy,
                    )
                    # Pre-flight the worker's site-usability check at the
                    # target pixel: when >10% of the PSF support falls on
                    # invalid pixels every target trial rejects before
                    # photometry, so the target depth can only be a bound.
                    # The stream still runs -- the bound machinery consumes
                    # its (all-miss) curve -- but say so once up front
                    # rather than per magnitude.
                    try:
                        _tgt_psf1 = _render_epsf_on_cutout(
                            epsf_model,
                            int(cutout.shape[0]),
                            int(cutout.shape[1]),
                            float(cutout_cx),
                            float(cutout_cy),
                            1.0,
                        )
                        _tgt_inv_frac = _psf_support_invalid_fraction(
                            _tgt_psf1, ~np.isfinite(cutout)
                        )
                    except Exception:
                        _tgt_inv_frac = np.nan
                    if np.isfinite(_tgt_inv_frac) and _tgt_inv_frac > 0.1:
                        logger.warning(
                            "Target-position injection at (%.1f, %.1f): "
                            "%.0f%% of the PSF support falls on "
                            "masked/invalid pixels, so every trial at "
                            "this site will be rejected before "
                            "photometry.  The target depth is reported "
                            "as a bound, not a crossing.",
                            cutout_cx,
                            cutout_cy,
                            100.0 * _tgt_inv_frac,
                        )

            # Primed trial products from a previous call on the same
            # image/PSF/config (multi-S/N driver): seed the raw-product
            # caches so those magnitudes are re-gated under this call's
            # S/N threshold instead of re-running photometry.  The site
            # selection is deterministic for a fixed cutout/config, so the
            # primed trials ran at the same positions this call would draw
            # -- thresholds are compared on identical realizations.
            def _prime_stream(_fe_dst, _t_dst, _f_dst, _src):
                for _pk, _row in _src.items():
                    if _pk in _fe_dst:
                        continue
                    _fe_dst[_pk] = _row
                    _ef, _fl, _fe = _row[0], _row[1], _row[2]
                    _gx = _row[3] if len(_row) > 3 else None
                    _nf = _recovered_detection_flags(
                        _fl,
                        _fe,
                        _ef,
                        snr_limit,
                        lim_cfg,
                        phot_cfg=local_input_yaml.get("photometry") or {},
                        gates=_gx,
                        do_aperture_only=(
                            str(recovery_method).strip().upper() == "AP"
                        ),
                    )
                    _f_dst[_pk] = _nf
                    _t_dst[_pk] = (
                        float(_nf.mean()) if len(_nf) else 0.0,
                        np.nan,
                        (
                            float(np.nanmedian(_fl))
                            if np.isfinite(_fl).any()
                            else np.nan
                        ),
                        (
                            float(np.nanmedian(_fe))
                            if np.isfinite(_fe).any()
                            else np.nan
                        ),
                    )

            if primed_trials:
                _prime_stream(
                    _fe_cache, _trial_cache, _flag_cache, primed_trials
                )
            if primed_target:
                _prime_stream(
                    _target_fe_cache,
                    _target_trial_cache,
                    _target_flag_cache,
                    primed_target,
                )

            # Per-trial (true_flux, measured_flux, measured_err) samples for the
            # empirical uncertainty calibration.  The true value lives on the
            # same scale as the recovered quantity: the model flux parameter
            # for PSF/EMCEE, the aperture rate (e-/s) for AP.
            _uncal_rows: list[tuple] = []
            _uncal_n_total = 0
            _uncal_method = (
                str(recovery_method).strip().upper()
                if recovery_method is not None
                else "AP"
            )
            _uncal_collect = bool(
                lim_cfg.get("uncal_from_injections", True)
            )

            with _pool_or_serial(
                n_jobs,
                initializer=_injection_init_shared,
                initargs=(
                    cutout, oversampling, epsf_model, local_input_yaml,
                    background_rms, snr_limit, beta_n, recovery_method,
                    _mf_ctx,
                ),
            ) as pool:

                # ---- Zero-flux controls ------------------------------------
                # F=0 trials at the accepted sites measure the gate's
                # empirical false-detection rate on THIS image -- the trial
                # analogue of the production empirical-FAP diagnostic, which
                # structurally cannot fire inside a trial.  A nonzero floor
                # contaminates the measured completeness (the logistic faint
                # end is forced to zero) and means part of the reported
                # "recovered" population is this image's own noise/artifacts
                # crossing the gate, which the production veto would reject.
                # A few controls also run at the target pixel: their median
                # recovered flux is the pre-existing residual on the
                # recovery statistic's scale, used below to convert the
                # conditional target-depth crossing into a total-flux bound.
                _zero_flags = None
                _zero_fe = None
                _zero_target_flags = None
                _zero_target_fluxes = None
                if bool(lim_cfg.get("inject_zero_flux_controls", True)):
                    _m_zero = 0x5A5A5A5A
                    _n_field_ctrl = min(len(_x_inj_all), 24)
                    _field_ctrl_idx = (
                        np.unique(
                            np.linspace(
                                0, len(_x_inj_all) - 1, _n_field_ctrl
                            ).astype(int)
                        )
                        if len(_x_inj_all)
                        else np.array([], dtype=int)
                    )
                    _zero_specs = []
                    for n in _field_ctrl_idx:
                        _zs = int(
                            np.random.SeedSequence(
                                [_seed_base, _m_zero, int(n)]
                            ).generate_state(1, dtype=np.uint64)[0]
                        )
                        _zero_specs.append(
                            (
                                float(_x_inj_all[n]),
                                float(_y_inj_all[n]),
                                0.0,
                                0.0,
                                _zs,
                            )
                        )
                    _n_tctrl = 0
                    if _target_stream_on:
                        _n_tctrl = int(min(_target_n_reps, 12))
                        for _zr in range(_n_tctrl):
                            _zs = int(
                                np.random.SeedSequence(
                                    [_seed_base, _m_zero ^ 0x2AAAAAAA, _zr]
                                ).generate_state(1, dtype=np.uint64)[0]
                            )
                            _zero_specs.append(
                                (
                                    float(cutout_cx),
                                    float(cutout_cy),
                                    0.0,
                                    0.0,
                                    _zs,
                                )
                            )
                    if _zero_specs:
                        if pool is not None:
                            _zero_res = list(
                                pool.map(_injection_worker_shared, _zero_specs)
                            )
                        else:
                            _zero_res = [
                                _injection_worker(
                                    (
                                        tx,
                                        ty,
                                        0.0,
                                        cutout,
                                        oversampling,
                                        epsf_model,
                                        local_input_yaml,
                                        background_rms,
                                        snr_limit,
                                        beta_n,
                                        recovery_method,
                                        0.0,
                                        seed,
                                        _mf_ctx,
                                    )
                                )
                                for (tx, ty, _Fa, _exp, seed) in _zero_specs
                            ]
                        _zf_res = _zero_res[: len(_field_ctrl_idx)]
                        _zero_flags = np.array(
                            [r[0] for r in _zf_res], dtype=bool
                        )
                        _zero_fe = (
                            np.array([r[2] for r in _zf_res], dtype=float),
                            np.array([r[3] for r in _zf_res], dtype=float),
                            [
                                r[5]
                                if len(r) > 5 and isinstance(r[5], dict)
                                else None
                                for r in _zf_res
                            ],
                            np.array(
                                [
                                    r[5].get("flux_err_stat", r[3])
                                    if len(r) > 5 and isinstance(r[5], dict)
                                    else r[3]
                                    for r in _zf_res
                                ],
                                dtype=float,
                            ),
                        )
                        if _n_tctrl:
                            _zt_res = _zero_res[len(_field_ctrl_idx) :]
                            _zero_target_flags = np.array(
                                [r[0] for r in _zt_res], dtype=bool
                            )
                            _zero_target_fluxes = np.array(
                                [r[2] for r in _zt_res], dtype=float
                            )

                # ---- Bracket phase ------------------------------------------
                step = 0.5
                max_steps = 30

                # Start from the initial guess.  (The old plot-mode sweep
                # from m=-10 re-ran the science search on a cosmetic grid:
                # hundreds of extra trials whose saturated-regime z-scores
                # then dominated the gate-calibration sample.)
                m_bright = float(initialGuess) if np.isfinite(initialGuess) else -5.0
                c_bright, _, f_bright, ferr_bright = run_trials_at_mag(m_bright, pool=pool)
                going_faint = c_bright >= completeness_target
                m_faint, c_faint = m_bright, c_bright
                f_faint, ferr_faint = f_bright, ferr_bright
                bracket_steps.append((m_bright, c_bright, f_bright, ferr_bright))

                for _ in range(max_steps):
                    m_test = m_faint + step if going_faint else m_bright - step
                    c_test, _, f_test, ferr_test = run_trials_at_mag(m_test, pool=pool)
                    bracket_steps.append((m_test, c_test, f_test, ferr_test))

                    if going_faint:
                        # Track the last detected point so bisection starts from
                        # the final detected endpoint, not the initial guess.
                        prev_m, prev_c, prev_f, prev_fe = (
                            m_faint, c_faint, f_faint, ferr_faint,
                        )
                        m_faint, c_faint, f_faint, ferr_faint = (
                            m_test, c_test, f_test, ferr_test,
                        )
                        if c_faint < completeness_target:
                            # The detected endpoint is the previous step.
                            m_bright, c_bright, f_bright, ferr_bright = (
                                prev_m, prev_c, prev_f, prev_fe,
                            )
                            break
                    else:
                        # Stepping brighter: advance the bright frontier on
                        # every trial, otherwise m_test (anchored on m_bright)
                        # retries the same magnitude each iteration.  m_faint
                        # stays the undetected (fainter) end.
                        m_bright, c_bright, f_bright, ferr_bright = (
                            m_test, c_test, f_test, ferr_test,
                        )
                        if c_test >= completeness_target:
                            break

                bracketed = (c_bright >= completeness_target) and (
                    c_faint < completeness_target
                )
                if not bracketed:
                    # Retry with a small grid of initial guesses around the provided
                    # starting point (avoids the removed probabilistic-limit path).
                    for guess in (
                        float(initialGuess) - 2.0,
                        float(initialGuess) - 1.0,
                        float(initialGuess),
                        float(initialGuess) + 1.0,
                        float(initialGuess) + 2.0,
                    ):
                        m_bright = float(guess)
                        c_bright, _, f_bright, ferr_bright = run_trials_at_mag(m_bright, pool=pool)
                        going_faint = c_bright >= completeness_target
                        m_faint, c_faint = m_bright, c_bright
                        f_faint, ferr_faint = f_bright, ferr_bright
                        bracket_steps.append((m_bright, c_bright, f_bright, ferr_bright))
                        for _ in range(35):
                            m_test = m_faint + step if going_faint else m_bright - step
                            c_test, _, f_test, ferr_test = run_trials_at_mag(m_test, pool=pool)
                            bracket_steps.append((m_test, c_test, f_test, ferr_test))
                            if going_faint:
                                prev_m, prev_c, prev_f, prev_fe = (
                                    m_faint, c_faint, f_faint, ferr_faint,
                                )
                                m_faint, c_faint, f_faint, ferr_faint = (
                                    m_test, c_test, f_test, ferr_test,
                                )
                                if c_faint < completeness_target:
                                    m_bright, c_bright, f_bright, ferr_bright = (
                                        prev_m, prev_c, prev_f, prev_fe,
                                    )
                                    break
                            else:
                                # Stepping brighter: advance the bright
                                # frontier every trial (see above); m_faint
                                # stays the undetected end.
                                m_bright, c_bright, f_bright, ferr_bright = (
                                    m_test, c_test, f_test, ferr_test,
                                )
                                if c_test >= completeness_target:
                                    break
                        bracketed = (c_bright >= completeness_target) and (
                            c_faint < completeness_target
                        )
                        if bracketed:
                            logger.info(
                                "Bracket recovered using initialGuess=%.2f",
                                float(guess),
                            )
                            break

                if not bracketed:
                    # No fallback limit: a failed bracket returns NaN.
                    inject_lmag = np.nan
                    all_bracket_mags = [t[0] for t in bracket_steps if np.isfinite(t[0])]
                    m_lo_tried = float(min(all_bracket_mags)) if all_bracket_mags else np.nan
                    m_hi_tried = float(max(all_bracket_mags)) if all_bracket_mags else np.nan
                    logger.warning(
                        "Could not bracket %.0f%% completeness threshold "
                        "(searched m=[%.2f, %.2f], brightest det_rate=%.1f%%, "
                        "faintest det_rate=%.1f%%); returning NaN.",
                        100.0 * completeness_target,
                        m_lo_tried, m_hi_tried,
                        100.0 * float(c_bright),
                        100.0 * float(c_faint),
                    )

                else:
                    # ---- Bisect phase ----------------------------------------
                    lo_m, lo_c = m_bright, c_bright
                    hi_m, hi_c = m_faint, c_faint
                    # Seed bisect_steps with the bracket endpoints so the
                    # plotted trajectory visibly straddles the target.
                    # (f_bright/f_faint are medians from run_trials_at_mag).
                    try:
                        lo_f = float(f_bright) if "f_bright" in locals() else np.nan
                    except Exception:
                        lo_f = np.nan
                    try:
                        hi_f = float(f_faint) if "f_faint" in locals() else np.nan
                    except Exception:
                        hi_f = np.nan

                    def _endpoint_ferr(mv):
                        # Flux-error slot for the seeded endpoints: the trial
                        # cache holds the per-mag median error already
                        # (run_trials_at_mag's 4th element), so the
                        # injection-recovery plot gets real error bars on
                        # these points instead of NaN.
                        _row = _trial_cache.get(f"{float(mv):.12f}")
                        if _row is not None and len(_row) > 3:
                            try:
                                _fe = float(_row[3])
                            except (TypeError, ValueError):
                                _fe = np.nan
                            if np.isfinite(_fe):
                                return _fe
                        return np.nan

                    bisect_steps = [
                        (lo_m, lo_c, lo_f, _endpoint_ferr(lo_m)),
                        (hi_m, hi_c, hi_f, _endpoint_ferr(hi_m)),
                    ]

                    for _ in range(30):
                        mid_m = 0.5 * (lo_m + hi_m)
                        mid_c, _, mid_f, mid_f_err = run_trials_at_mag(mid_m, pool=pool)
                        bisect_steps.append((mid_m, mid_c, mid_f, mid_f_err))

                        if mid_c >= completeness_target:
                            lo_m, lo_c = mid_m, mid_c
                        else:
                            hi_m, hi_c = mid_m, mid_c

                        if abs(hi_m - lo_m) < 0.02:
                            break

                    # Make sure the final endpoints are in the plotted
                    # bisection trajectory.
                    try:
                        xs = np.asarray([t[0] for t in bisect_steps], dtype=float)
                        has_lo = bool(np.any(np.isfinite(xs) & np.isclose(xs, lo_m, atol=1e-12, rtol=0.0)))
                        has_hi = bool(np.any(np.isfinite(xs) & np.isclose(xs, hi_m, atol=1e-12, rtol=0.0)))
                        if not has_lo:
                            bisect_steps.append((lo_m, lo_c, np.nan, np.nan))
                        if not has_hi:
                            bisect_steps.append((hi_m, hi_c, np.nan, np.nan))
                    except Exception:
                        pass

                    # Interpolate to m at completeness_target between the final
                    # bracket endpoints; more faithful than the last midpoint
                    # when the recovery fraction is quantized by few trials.
                    inject_lmag = 0.5 * (lo_m + hi_m)
                    inject_lmag_err = np.nan
                    try:
                        denom = float(hi_c - lo_c)
                        if np.isfinite(denom) and abs(denom) > 0:
                            w = float((completeness_target - lo_c) / denom)
                            if np.isfinite(w):
                                w = float(np.clip(w, 0.0, 1.0))
                                inject_lmag = float(lo_m + w * (hi_m - lo_m))
                                # Propagate binomial errors on lo_c/hi_c
                                # through the interpolation weight w:
                                #   sigma_w^2 = ((1-w)*sigma_lo_c/denom)^2
                                #             + (w*sigma_hi_c/denom)^2
                                #   sigma_c = sqrt(c*(1-c)/n_sites)
                                if n_sites > 0:
                                    sigma_lo_c = np.sqrt(max(lo_c * (1 - lo_c) / n_sites, 0))
                                    sigma_hi_c = np.sqrt(max(hi_c * (1 - hi_c) / n_sites, 0))
                                    sigma_w = np.sqrt(((1.0 - w) * sigma_lo_c / denom)**2 + (w * sigma_hi_c / denom)**2)
                                    # Endpoint mag errors are taken as
                                    # negligible vs binomial sampling error.
                                    inject_lmag_err = abs(hi_m - lo_m) * sigma_w
                    except Exception:
                        pass
                    if _inject_probe_rows:
                        logger.info(
                            "Injection trials:\n%s",
                            _log_table(
                                ("m", "trials", "detected %"),
                                _inject_probe_rows,
                            ),
                        )
                    logger.info(
                        "    Bisection converged: m50=%.4f +/- %.4f (bracket width=%.4f mag)",
                        float(inject_lmag), float(inject_lmag_err) if np.isfinite(inject_lmag_err) else np.nan, abs(hi_m - lo_m),
                    )

                    # ---- Calibrated detection gate ---------------------------
                    # The empirical uncertainty calibration inflates the
                    # reported flux errors by factor k; the real detection
                    # flag is then decided on calibrated S/N = flux/(err*k).
                    # Evaluating the injection gate at the raw S/N instead
                    # would report a limit ~2.5*log10(k) mag deeper than the
                    # pipeline's own detection threshold.  Rebuild every
                    # cached flag under err*k (no extra photometry) and
                    # re-solve the crossing so the limit matches the
                    # calibrated gate.
                    _snr_gate_factor = 1.0
                    try:
                        # A preset (multi-S/N driver) supplies the factor
                        # measured by the primary threshold run: the
                        # calibration is an error-model property, not a
                        # threshold property, and primed runs reuse the
                        # primary's trials so cannot re-measure it.  The
                        # preset still passes the same clip/shrink gates.
                        _preset_res = None
                        if preset_uncal is not None and isinstance(
                            preset_uncal, dict
                        ):
                            _preset_res = preset_uncal.get("result")
                        if (
                            np.isfinite(inject_lmag)
                            and bool(lim_cfg.get("recovery_calibrate_snr", True))
                            and bool(lim_cfg.get("uncal_apply", True))
                            and (
                                (_uncal_collect and len(_uncal_rows) > 0)
                                or _preset_res is not None
                            )
                        ):
                            if _preset_res is not None:
                                _cal_res = _preset_res
                                _kc = float(
                                    getattr(
                                        _cal_res, "calibration_factor", np.nan
                                    )
                                )
                                logger.info(
                                    "[LIMMAG] Reusing primary-run uncertainty "
                                    "calibration factor %.3f for the "
                                    "detection gate (preset).",
                                    _kc,
                                )
                            else:
                                from .uncertainty_calibration import (
                                    calibrate_uncertainties,
                                )

                                _cal_arr = np.asarray(_uncal_rows, dtype=float)
                                _cal_res = calibrate_uncertainties(
                                    _cal_arr[:, 0], _cal_arr[:, 1], _cal_arr[:, 2],
                                    min_sources=int(
                                        lim_cfg.get("uncal_min_sources", 30)
                                    ),
                                    n_trials=_uncal_n_total,
                                    group_min_sources=int(
                                        lim_cfg.get("uncal_group_min_sources", 15)
                                    ),
                                    max_group_factor_ratio=float(
                                        lim_cfg.get("uncal_group_max_ratio", 1.5)
                                    ),
                                    max_invalid_fraction=float(
                                        lim_cfg.get(
                                            "uncal_max_invalid_fraction", 0.3
                                        )
                                    ),
                                )
                                _kc = float(
                                    getattr(_cal_res, "calibration_factor", np.nan)
                                )
                            _cal_factor_measured = _kc
                            _c_lo, _c_hi = self.uncertainty_factor_clip
                            # Same heavy-tail guard as the output-column
                            # scaling: shrinking the gate errors is unsafe
                            # when the z-scores are a compressed-core /
                            # heavy-tail mixture rather than a uniform
                            # overestimate.
                            _cal_shrink_ok = (
                                bool(getattr(_cal_res, "shrink_safe", False))
                                or _kc >= 1.0
                            )
                            _cal_ok = (
                                int(getattr(_cal_res, "n_sources", 0) or 0)
                                >= int(lim_cfg.get("uncal_min_sources", 30))
                                and np.isfinite(_kc)
                                and _c_lo <= _kc <= _c_hi
                                and _cal_shrink_ok
                            )
                            if _cal_ok and not np.isclose(_kc, 1.0):
                                _snr_gate_factor = _kc
                            elif (
                                not _cal_shrink_ok
                                and np.isfinite(_kc)
                                and _c_lo <= _kc <= _c_hi
                            ):
                                logger.warning(
                                    "[LIMMAG] Uncertainty-calibration factor "
                                    "%.3f refused for the detection gate: "
                                    "post-scaling 2-sigma coverage fails the "
                                    "tail check (compressed-core/heavy-tail "
                                    "mixture). Gate errors left unscaled.",
                                    _kc,
                                )
                    except Exception:
                        _snr_gate_factor = 1.0

                    if _snr_gate_factor != 1.0:
                        inject_lmag_raw = float(inject_lmag)
                        inject_lmag_err_raw = inject_lmag_err
                        # Snapshot raw state so a failed re-solve can restore it.
                        _flag_cache_raw = {k: v.copy() for k, v in _flag_cache.items()}
                        _trial_cache_raw = dict(_trial_cache)
                        _bisect_len_raw = len(bisect_steps)
                        _gate_err_scale["k"] = _snr_gate_factor
                        for _key, _row in list(_fe_cache.items()):
                            _F, _fl, _fe = _row[0], _row[1], _row[2]
                            _gx = _row[3] if len(_row) > 3 else None
                            _fe_stat = _row[4] if len(_row) > 4 else _fe
                            _nf = _recovered_detection_flags(
                                _fl,
                                _scale_error_with_systematics(
                                    _fe, _fe_stat, _snr_gate_factor
                                ),
                                _F,
                                snr_limit,
                                lim_cfg,
                                phot_cfg=local_input_yaml.get("photometry") or {},
                                gates=_gx,
                                do_aperture_only=(str(recovery_method).strip().upper() == "AP"),
                            )
                            _flag_cache[_key] = _nf
                            _r0 = _trial_cache.get(_key)
                            if _r0 is not None:
                                _trial_cache[_key] = (
                                    float(_nf.mean()), _r0[1], _r0[2], _r0[3],
                                )
                        for _key, _row in list(_target_fe_cache.items()):
                            _F, _fl, _fe = _row[0], _row[1], _row[2]
                            _gx = _row[3] if len(_row) > 3 else None
                            _fe_stat = _row[4] if len(_row) > 4 else _fe
                            _nf = _recovered_detection_flags(
                                _fl,
                                _scale_error_with_systematics(
                                    _fe, _fe_stat, _snr_gate_factor
                                ),
                                _F,
                                snr_limit,
                                lim_cfg,
                                phot_cfg=local_input_yaml.get("photometry") or {},
                                gates=_gx,
                                do_aperture_only=(str(recovery_method).strip().upper() == "AP"),
                            )
                            _target_flag_cache[_key] = _nf
                            _r0 = _target_trial_cache.get(_key)
                            if _r0 is not None:
                                _target_trial_cache[_key] = (
                                    float(_nf.mean()), _r0[1], _r0[2], _r0[3],
                                )

                        _c_corr = {
                            float(kk): float(np.asarray(v, dtype=bool).mean())
                            for kk, v in _flag_cache.items()
                        }
                        _ms = sorted(_c_corr)
                        _pairs = [
                            (a, b)
                            for a, b in zip(_ms, _ms[1:])
                            if _c_corr[a] >= completeness_target > _c_corr[b]
                        ]
                        solved_corrected = False
                        if _pairs:
                            lo_m2, hi_m2 = min(
                                _pairs,
                                key=lambda ab: abs(
                                    0.5 * (ab[0] + ab[1]) - inject_lmag_raw
                                ),
                            )
                            for _it in range(10):
                                if abs(hi_m2 - lo_m2) < 0.02:
                                    break
                                mid2 = 0.5 * (lo_m2 + hi_m2)
                                c2, _, f2, fe2 = run_trials_at_mag(
                                    mid2, pool=pool
                                )
                                bisect_steps.append((mid2, c2, f2, fe2))
                                if c2 >= completeness_target:
                                    lo_m2 = mid2
                                else:
                                    hi_m2 = mid2
                            lo_c2 = float(
                                _flag_cache[f"{lo_m2:.12f}"].mean()
                            )
                            hi_c2 = float(
                                _flag_cache[f"{hi_m2:.12f}"].mean()
                            )
                            inject_lmag = 0.5 * (lo_m2 + hi_m2)
                            inject_lmag_err = np.nan
                            try:
                                denom2 = float(hi_c2 - lo_c2)
                                if np.isfinite(denom2) and abs(denom2) > 0:
                                    w2 = float(
                                        np.clip(
                                            (completeness_target - lo_c2)
                                            / denom2,
                                            0.0,
                                            1.0,
                                        )
                                    )
                                    inject_lmag = float(
                                        lo_m2 + w2 * (hi_m2 - lo_m2)
                                    )
                                    # Same convention as the primary solve:
                                    # binomial n is the site count, not
                                    # sites x jitter reps -- same-site
                                    # repetitions share the local
                                    # environment and are not independent.
                                    n2 = len(_x_inj_all)
                                    if n2 > 0:
                                        s_lo = np.sqrt(
                                            max(lo_c2 * (1 - lo_c2) / n2, 0)
                                        )
                                        s_hi = np.sqrt(
                                            max(hi_c2 * (1 - hi_c2) / n2, 0)
                                        )
                                        s_w = np.sqrt(
                                            ((1.0 - w2) * s_lo / denom2) ** 2
                                            + (w2 * s_hi / denom2) ** 2
                                        )
                                        inject_lmag_err = abs(
                                            hi_m2 - lo_m2
                                        ) * s_w
                            except Exception:
                                pass
                            solved_corrected = np.isfinite(inject_lmag)
                        if not solved_corrected:
                            # Logistic fit over the corrected flags handles
                            # non-monotone curves where no adjacent straddle
                            # exists.
                            try:
                                x_c = np.concatenate([
                                    np.full(len(f), float(m), dtype=float)
                                    for m, f in _flag_cache.items()
                                ])
                                y_c = np.concatenate([
                                    np.asarray(f, dtype=float)
                                    for f in _flag_cache.values()
                                ])
                                m50_c, s_c = _logistic_completeness_mle(
                                    x_c, y_c, m_guess=float(inject_lmag_raw)
                                )
                                if np.isfinite(m50_c) and np.isfinite(s_c) and s_c > 0:
                                    inject_lmag = _logistic_m_at_target(
                                        m50_c, s_c, completeness_target
                                    )
                                    inject_lmag_err = np.nan
                                    solved_corrected = True
                            except Exception:
                                pass
                        if not solved_corrected:
                            # Could not localize the calibrated crossing:
                            # revert to the raw gate so the reported limit and
                            # the cached flags stay consistent.  clear()+update
                            # also drops entries added by the failed re-solve;
                            # a plain update() would leave corrected-gate flags
                            # mixed into the raw-gate curve.
                            _gate_err_scale["k"] = 1.0
                            _flag_cache.clear()
                            _flag_cache.update(_flag_cache_raw)
                            _trial_cache.clear()
                            _trial_cache.update(_trial_cache_raw)
                            del bisect_steps[_bisect_len_raw:]
                            inject_lmag = inject_lmag_raw
                            inject_lmag_err = inject_lmag_err_raw
                            inject_lmag_raw = np.nan
                            _snr_gate_factor = 1.0
                            logger.warning(
                                "Calibrated S/N gate (factor=%.3f) did not "
                                "bracket the completeness target; reporting "
                                "the uncalibrated limit %.3f.",
                                float(_kc),
                                float(inject_lmag),
                            )
                        else:
                            _corr_bisect_start = _bisect_len_raw
                            logger.info(
                                "    Calibrated S/N gate: error scale=%.3f "
                                "(effective S/N >= %.2f) -> m50 %.4f -> %.4f",
                                float(_snr_gate_factor),
                                float(snr_limit) * _snr_gate_factor,
                                inject_lmag_raw,
                                float(inject_lmag),
                            )
                            # Step lists carry the completeness column for the
                            # plot; refresh it from the corrected flags so the
                            # drawn curve matches the adopted limit.
                            def _corr_step_c(m, c_old):
                                _f = _flag_cache.get(f"{float(m):.12f}")
                                if _f is None:
                                    return c_old
                                return float(np.asarray(_f, dtype=bool).mean())
                            bracket_steps = [
                                (m, _corr_step_c(m, c), f, fe)
                                for (m, c, f, fe) in bracket_steps
                            ]
                            bisect_steps = [
                                (m, _corr_step_c(m, c), f, fe)
                                for (m, c, f, fe) in bisect_steps
                            ]

                    # Optional: fit a smooth logistic completeness curve over
                    # all evaluated magnitudes (cached per-site flags, no extra
                    # photometry). Uses every trial, not just the final two
                    # bracket endpoints, so non-monotone wiggles in the
                    # empirical curve do not move the answer.
                    flag_by_mag = {
                        float(k): np.asarray(v, dtype=bool)
                        for k, v in _flag_cache.items()
                    }
                    if completeness_solver == "logistic_mle" and len(flag_by_mag) >= 2:
                        try:
                            x_all = np.concatenate([
                                np.full(len(f), m, dtype=float)
                                for m, f in flag_by_mag.items()
                            ])
                            y_all = np.concatenate([
                                f.astype(float) for f in flag_by_mag.values()
                            ])
                            m50_mle, s_mle = _logistic_completeness_mle(
                                x_all, y_all, m_guess=float(inject_lmag)
                            )
                            if np.isfinite(m50_mle) and np.isfinite(s_mle) and s_mle > 0:
                                inject_lmag = _logistic_m_at_target(
                                    m50_mle, s_mle, completeness_target
                                )
                                logger.info(
                                    "Injected limiting magnitude (logistic_mle): "
                                    "m50=%.4f s=%.4f -> m@%.0f%%=%.4f (instrumental mag)",
                                    m50_mle, s_mle, 100.0 * completeness_target,
                                    float(inject_lmag),
                                )
                            else:
                                logger.warning(
                                    "logistic_mle fit did not converge; keeping bisection result."
                                )
                        except Exception as exc:
                            logger.warning(
                                "Injected limiting magnitude: logistic_mle solver failed (%s); using bisection result.",
                                str(exc),
                            )

                    # Optional: fit a smooth completeness curve with emcee and solve for m50.
                    if completeness_solver == "logistic_emcee":
                        try:
                            inject_lmag_emcee, m50_err_emcee = self._solve_m50_logistic_emcee(
                                run_trials_at_mag=run_trials_at_mag,
                                pool=pool,
                                m_guess=float(inject_lmag),
                                redo=3,
                                completeness_target=float(completeness_target),
                                lim_cfg=lim_cfg,
                            )
                            # Combine binomial sampling error with MCMC posterior error
                            if np.isfinite(m50_err_emcee) and np.isfinite(inject_lmag_err):
                                inject_lmag_err = np.sqrt(m50_err_emcee**2 + inject_lmag_err**2)
                            elif np.isfinite(m50_err_emcee):
                                inject_lmag_err = m50_err_emcee
                            inject_lmag = inject_lmag_emcee
                            if np.isfinite(m50_err_emcee):
                                logger.info(
                                    "Injected limiting magnitude (logistic_emcee): m50=%.3f +/- %.3f (instrumental mag)",
                                    float(inject_lmag),
                                    float(inject_lmag_err),
                                )
                        except Exception as exc:
                            logger.warning(
                                "Injected limiting magnitude: logistic_emcee solver failed (%s); using bisection result.",
                                str(exc),
                            )

                    # Site-bootstrap uncertainty: resample the per-site flags at
                    # every evaluated magnitude and refit the logistic curve.
                    # Captures the dominant Monte-Carlo error -- which sites
                    # were drawn -- that the interpolation error alone misses.
                    # Runs on cached flags; no extra photometry.
                    if np.isfinite(inject_lmag) and len(flag_by_mag) >= 2:
                        err_boot = self._bootstrap_m50_uncertainty(
                            flag_by_mag,
                            float(completeness_target),
                            group=int(redo_default),
                        )
                        if np.isfinite(err_boot) and err_boot > 0:
                            # Bootstrap (site resampling) captures site-to-site
                            # variability; the emcee/bisection error captures
                            # parameter and interpolation uncertainty given the
                            # observed data.  These are independent sources, so
                            # combine in quadrature rather than replacing one
                            # with the other (which could underestimate the total
                            # limiting-magnitude error).  A non-finite bisection
                            # error (e.g. a logistic fallback) must not turn the
                            # whole combination into NaN - fall back to the
                            # bootstrap term alone.
                            inject_lmag_err = _combine_limit_errors(
                                err_boot, inject_lmag_err
                            )
                            logger.info(
                                "    m50 site-bootstrap error: +/- %.4f mag "
                                "(combined with emcee/bisection error)",
                                float(err_boot),
                            )

            # =================================================================
            # Log result
            # =================================================================
            elapsed = time.time() - start_time
            if np.isfinite(inject_lmag):
                # Log the zeropoint matching the recovery method.
                log_zeropoint = zeropoint
                if image_zeropoint is not None:
                    recovery_method_upper = str(recovery_method).strip().upper() if recovery_method else "AP"
                    if recovery_method_upper in ("PSF", "EMCEE"):
                        log_zeropoint = image_zeropoint.get("PSF", {}).get("zeropoint", zeropoint)
                    else:
                        log_zeropoint = image_zeropoint.get("AP", {}).get("zeropoint", zeropoint)

                zp_log = (
                    f"{float(log_zeropoint):.3f}"
                    if log_zeropoint is not None and np.isfinite(float(log_zeropoint) if log_zeropoint is not None else np.nan)
                    else "n/a"
                )
                app_str = ""
                if log_zeropoint is not None:
                    try:
                        if np.isfinite(float(log_zeropoint)):
                            app_mag = float(inject_lmag) + float(log_zeropoint)
                            # AP recovery measures through the rescaled
                            # diff aperture - carry the residual correction.
                            _rm = str(recovery_method).strip().upper()
                            if _rm == "AP":
                                app_mag += _ap_diff_resid(self.input_yaml)
                            app_str = f", apparent={app_mag:.3f}"
                    except (TypeError, ValueError):
                        pass

                # Total individual injection trials run (field + target
                # stream), not the number of distinct magnitudes.
                n_trials_total = sum(
                    len(v) for v in _flag_cache.values()
                ) + sum(len(v) for v in _target_flag_cache.values())
                err_str = (
                    f"+/-{float(inject_lmag_err):.3f}"
                    if np.isfinite(inject_lmag_err)
                    else "+/-n/a"
                )
                cal_str = ""
                if _snr_gate_factor != 1.0:
                    cal_str = (
                        f", S/N gate x{_snr_gate_factor:.3f}"
                        f" (raw m50={float(inject_lmag_raw):.3f})"
                    )
                log_result(
                    "[OK] inst=%.3f %s%s, ZP=%s, method=%s, "
                    "completeness=%.0f%%, trials=%d%s (%.1f s)",
                    float(inject_lmag), err_str, app_str, zp_log,
                    str(recovery_method), 100.0 * completeness_target,
                    n_trials_total, cal_str, elapsed,
                )
            else:
                logger.warning(
                    "Limiting magnitude search failed (%.1f s)", elapsed
                )

            # ----------------------------------------------------------
            # Empirical uncertainty calibration from the injection trials.
            # z = (F_meas - F_true) / sigma_F should have std ~ 1; the
            # MAD-based std is the calibration factor main.py applies to
            # the reported measurement errors.
            # ----------------------------------------------------------
            self.last_uncal = None
            if _uncal_collect and len(_uncal_rows) > 0:
                try:
                    from .uncertainty_calibration import (
                        calibrate_uncertainties,
                    )

                    _uncal_arr = np.asarray(_uncal_rows, dtype=float)
                    _uncal_res = calibrate_uncertainties(
                        _uncal_arr[:, 0],
                        _uncal_arr[:, 1],
                        _uncal_arr[:, 2],
                        min_sources=int(
                            lim_cfg.get("uncal_min_sources", 30)
                        ),
                        n_trials=_uncal_n_total,
                        group_min_sources=int(
                            lim_cfg.get("uncal_group_min_sources", 15)
                        ),
                        max_group_factor_ratio=float(
                            lim_cfg.get("uncal_group_max_ratio", 1.5)
                        ),
                        max_invalid_fraction=float(
                            lim_cfg.get("uncal_max_invalid_fraction", 0.3)
                        ),
                    )
                    self.last_uncal = {
                        "result": _uncal_res,
                        "method": _uncal_method,
                    }
                    if not getattr(_uncal_res, "subgroup_uniform", True):
                        logger.warning(
                            "Uncertainty calibration: per-S/N subgroup "
                            "factors differ by %.2fx (%.2f-%.2f) - the "
                            "pooled factor %.3f is an average over a "
                            "non-uniform miscalibration.",
                            getattr(_uncal_res, "subgroup_factor_ratio", np.nan),
                            getattr(_uncal_res, "subgroup_factor_min", np.nan),
                            getattr(_uncal_res, "subgroup_factor_max", np.nan),
                            getattr(_uncal_res, "calibration_factor", np.nan),
                        )
                    _uncal_inv_frac = float(
                        getattr(_uncal_res, "invalid_fraction", np.nan)
                    )
                    if (
                        np.isfinite(_uncal_inv_frac)
                        and _uncal_inv_frac
                        > float(
                            lim_cfg.get("uncal_max_invalid_fraction", 0.3)
                        )
                    ):
                        logger.warning(
                            "Uncertainty calibration: %d/%d trials "
                            "(%.0f%%) produced no usable error - the "
                            "calibration sample is biased toward "
                            "well-behaved fits.",
                            int(getattr(_uncal_res, "n_invalid", 0)),
                            int(getattr(_uncal_res, "n_trials", 0)),
                            100.0 * _uncal_inv_frac,
                        )
                    logger.info(
                        "Uncertainty calibration (%s, %d trials): "
                        "z-std=%.3f factor=%.3f bias=%.2f%% "
                        "(coverage 1sig=%.0f%% 2sig=%.0f%%)",
                        _uncal_method,
                        _uncal_res.n_sources,
                        _uncal_res.z_mad_std,
                        _uncal_res.calibration_factor,
                        100.0 * _uncal_res.bias_frac,
                        100.0 * _uncal_res.fraction_within_1sigma,
                        100.0 * _uncal_res.fraction_within_2sigma,
                    )
                except Exception as _uncal_exc:
                    logger.debug(
                        "Uncertainty calibration skipped: %s", _uncal_exc
                    )

            # ---- Target-position depth ------------------------------------
            # The target stream ran at every field-search magnitude, so its
            # flag cache holds a full completeness curve at the target pixel.
            # Interpolate the completeness_target crossing the same way the
            # field crossing is interpolated (linear in completeness between
            # the straddling pair nearest the crossing).
            inject_lmag_target = np.nan
            inject_lmag_err_target = np.nan
            inject_lmag_target_n = 0
            # None = interpolated crossing; "faint"/"bright" = grid-edge
            # bound on that side (the curve never straddled the target).
            inject_lmag_target_bounded = None
            if _target_stream_on and _target_flag_cache:
                try:
                    _tc = {
                        float(kk): float(np.asarray(v, dtype=bool).mean())
                        for kk, v in _target_flag_cache.items()
                    }
                    _tms = sorted(_tc)
                    _tpairs = [
                        (a, b)
                        for a, b in zip(_tms, _tms[1:])
                        if _tc[a] >= completeness_target > _tc[b]
                    ]
                    if _tpairs:
                        lo_t, hi_t = min(
                            _tpairs,
                            key=lambda ab: abs(
                                0.5 * (ab[0] + ab[1]) - inject_lmag
                            )
                            if np.isfinite(inject_lmag)
                            else ab[1] - ab[0],
                        )
                        lo_c, hi_c = _tc[lo_t], _tc[hi_t]
                        denom = hi_c - lo_c
                        w_t = (
                            float(
                                np.clip(
                                    (completeness_target - lo_c) / denom,
                                    0.0,
                                    1.0,
                                )
                            )
                            if denom > 0
                            else 0.5
                        )
                        inject_lmag_target = float(
                            lo_t + w_t * (hi_t - lo_t)
                        )
                        inject_lmag_target_n = int(
                            len(_target_flag_cache[f"{lo_t:.12f}"])
                        )
                        if inject_lmag_target_n > 0 and denom > 0:
                            s_lo = np.sqrt(
                                max(lo_c * (1 - lo_c) / inject_lmag_target_n, 0)
                            )
                            s_hi = np.sqrt(
                                max(hi_c * (1 - hi_c) / inject_lmag_target_n, 0)
                            )
                            s_w = np.sqrt(
                                ((1.0 - w_t) * s_lo / denom) ** 2
                                + (w_t * s_hi / denom) ** 2
                            )
                            inject_lmag_err_target = float(
                                abs(hi_t - lo_t) * s_w
                            )
                    else:
                        # No straddling pair: the target-pixel completeness
                        # never crosses completeness_target on the evaluated
                        # grid (an empty _tpairs means every evaluated point
                        # sits on the same side of the target).  Report the
                        # probed edge as a flagged BOUND, not an interpolated
                        # crossing.  All-detects means the true crossing is
                        # deeper than the faintest evaluated magnitude
                        # ("faint" bound); all-misses means it is brighter
                        # than the brightest evaluated magnitude ("bright"
                        # bound - the gate effectively fails at this pixel).
                        if _tms:
                            if _tc[_tms[-1]] >= completeness_target:
                                inject_lmag_target = float(_tms[-1])
                                inject_lmag_target_bounded = "faint"
                            else:
                                inject_lmag_target = float(_tms[0])
                                inject_lmag_target_bounded = "bright"
                            inject_lmag_target_n = int(
                                len(
                                    _target_flag_cache[
                                        f"{inject_lmag_target:.12f}"
                                    ]
                                )
                            )
                            logger.warning(
                                "Target-position completeness does not "
                                "bracket %.0f%%: reporting the %s grid edge "
                                "m=%.3f as a bound, not a crossing.",
                                100.0 * completeness_target,
                                inject_lmag_target_bounded,
                                inject_lmag_target,
                            )
                except Exception:
                    inject_lmag_target = np.nan
                    inject_lmag_target_bounded = None
                if np.isfinite(inject_lmag_target):
                    if inject_lmag_target_bounded:
                        _dmsg = (
                            "Target-position depth: m50=%.4f (%s-side bound, "
                            "%d trials at the edge mag; field-annulus "
                            "m50=%.4f)."
                        )
                    else:
                        _dmsg = (
                            "Target-position depth: m50=%.4f over %d trials/mag "
                            "(field-annulus m50=%.4f)."
                        )
                    if inject_lmag_target_bounded:
                        logger.info(
                            _dmsg,
                            inject_lmag_target,
                            inject_lmag_target_bounded,
                            inject_lmag_target_n,
                            float(inject_lmag)
                            if np.isfinite(inject_lmag)
                            else np.nan,
                        )
                    else:
                        logger.info(
                            _dmsg,
                            inject_lmag_target,
                            inject_lmag_target_n,
                            float(inject_lmag)
                            if np.isfinite(inject_lmag)
                            else np.nan,
                        )

            # Total-flux bound at the target pixel.  The conditional
            # crossing inject_lmag_target measures the ADDITIONAL flux
            # needed to trip the gate on top of whatever already sits at
            # that pixel: F_min ~= gate*sigma - F_resid.  A pre-existing
            # residual therefore pushes the conditional crossing to
            # arbitrary depth (it diverges as F_resid -> gate*sigma), and
            # with inject_prefer_target_depth that divergent number was
            # previously adopted as the reported limit.  Adding the
            # residual back yields the total-flux bound (~gate*sigma, the
            # noise-depth convention the Limit_*S2N columns share), which
            # is what gets adopted below.  The residual amplitude is the
            # pipeline's own measured flux at the pixel when supplied via
            # ``target_flux`` (e-/s on the photometric scale), else the
            # median of the target-pixel zero-flux controls on the same
            # recovery statistic, else NaN (conditional crossing adopted,
            # legacy semantics).
            _f_resid_tgt = np.nan
            _f_resid_se = np.nan
            try:
                _f_resid_tgt = (
                    float(target_flux) if target_flux is not None else np.nan
                )
            except (TypeError, ValueError):
                _f_resid_tgt = np.nan
            if np.isfinite(_f_resid_tgt):
                try:
                    _f_resid_se = (
                        float(target_flux_err)
                        if target_flux_err is not None
                        else np.nan
                    )
                except (TypeError, ValueError):
                    _f_resid_se = np.nan
            if (
                not np.isfinite(_f_resid_tgt)
                and _zero_target_fluxes is not None
                and np.count_nonzero(np.isfinite(_zero_target_fluxes))
            ):
                _n_resid = int(
                    np.count_nonzero(np.isfinite(_zero_target_fluxes))
                )
                _f_resid_raw = float(np.nanmedian(_zero_target_fluxes))
                _f_resid_raw_se = float(
                    np.nanstd(_zero_target_fluxes)
                ) / np.sqrt(_n_resid)
                # Zero-control fluxes are on the trial-recovery scale:
                # model amplitude for PSF/EMCEE, e-/s for AP.  Convert the
                # PSF model amplitude to e-/s to match target_flux.
                _resid_conv = (
                    counts_ref / exposure_time
                    if str(recovery_method).strip().upper() != "AP"
                    else 1.0
                )
                _f_resid_tgt = _f_resid_raw * _resid_conv
                _f_resid_se = _f_resid_raw_se * _resid_conv
            inject_lmag_target_total = np.nan
            _f_tot = np.nan
            if np.isfinite(inject_lmag_target) and np.isfinite(_f_resid_tgt):
                try:
                    if str(recovery_method).strip().upper() == "AP":
                        _f_cross_es = float(
                            10.0 ** (-0.4 * float(inject_lmag_target))
                        )
                    else:
                        _f_cross_es = float(
                            flux_for_mag(inject_lmag_target)
                        ) * float(counts_ref) / float(exposure_time)
                    _f_tot = _f_cross_es + _f_resid_tgt
                    if np.isfinite(_f_tot) and _f_tot > 0:
                        inject_lmag_target_total = float(mag(_f_tot))
                except Exception:
                    inject_lmag_target_total = np.nan
                    _f_tot = np.nan
            if (
                np.isfinite(inject_lmag_target)
                and np.isfinite(inject_lmag_target_total)
                and (inject_lmag_target - inject_lmag_target_total) > 0.25
            ):
                logger.warning(
                    "Conditional target-pixel crossing (%.3f) is %.2f mag "
                    "DEEPER than the total-flux bound (%.3f): a "
                    "pre-existing residual at the target pixel (flux "
                    "%.3g e-/s) accounts for most of the measured "
                    "crossing.  The adopted depth uses the total-flux "
                    "bound; the conditional value stays in the details "
                    "as a diagnostic.",
                    inject_lmag_target,
                    inject_lmag_target - inject_lmag_target_total,
                    inject_lmag_target_total,
                    _f_resid_tgt,
                )
            _target_snr_val = np.nan
            try:
                _target_snr_val = (
                    float(target_snr) if target_snr is not None else np.nan
                )
            except (TypeError, ValueError):
                _target_snr_val = np.nan
            if (
                np.isfinite(_target_snr_val)
                and np.isfinite(effective_snr_limit)
                and _target_snr_val >= effective_snr_limit - 1.0
            ):
                logger.warning(
                    "Target-pixel residual S/N=%.2f is within 1.0 sigma of "
                    "the detection gate (%.1f): the conditional "
                    "completeness crossing is residual-dominated and "
                    "unbounded; the reported depth relies on the "
                    "total-flux bound.",
                    _target_snr_val,
                    effective_snr_limit,
                )

            # The depth adopted for the target-position stream: the
            # total-flux bound when the residual amplitude is known, the
            # conditional crossing otherwise (legacy semantics).
            _adopt_target_depth = (
                float(inject_lmag_target_total)
                if np.isfinite(inject_lmag_target_total)
                else (
                    float(inject_lmag_target)
                    if np.isfinite(inject_lmag_target)
                    else np.nan
                )
            )

            if np.isfinite(_adopt_target_depth):
                if (
                    np.isfinite(inject_lmag)
                    and (inject_lmag - _adopt_target_depth) > 0.25
                ):
                    logger.warning(
                        "Target-position depth is %.2f mag SHALLOWER "
                        "than the annulus median: the local noise at "
                        "the target pixel exceeds the typical site "
                        "noise (host gradient or subtraction residual). "
                        "The annulus value would overstate the depth a "
                        "source at the requested position can reach.",
                        inject_lmag - _adopt_target_depth,
                    )
                elif (
                    np.isfinite(inject_lmag)
                    and (_adopt_target_depth - inject_lmag) > 0.25
                ):
                    logger.warning(
                        "Target-position depth is %.2f mag DEEPER than "
                        "the annulus median.  If this is not simply a "
                        "quieter target pixel, a sub-threshold residual "
                        "at the pixel is inflating the measured "
                        "completeness -- check the total-flux bound and "
                        "the zero-flux controls before trusting it.",
                        _adopt_target_depth - inject_lmag,
                    )

            # Which depth the reported limit adopts.  For a non-detection
            # the science question is "how deep at the transient's pixel",
            # so the target stream (when it produced a crossing) is the
            # primary number; the annulus value stays in the details as the
            # field depth.  inject_prefer_target_depth=false keeps the
            # legacy annulus-median semantics.
            _prefer_target = bool(
                lim_cfg.get("inject_prefer_target_depth", True)
            )
            # A "bright" bound means the gate detected NOTHING at the
            # target pixel even at the brightest evaluated magnitude -
            # adopting that number would silently report a shallower
            # field edge, not a target depth, so it is refused.
            if (
                _prefer_target
                and np.isfinite(_adopt_target_depth)
                and inject_lmag_target_bounded != "bright"
                and inject_lmag_target_n
                >= int(lim_cfg.get("inject_target_min_trials", 8))
            ):
                inject_lmag_field = float(inject_lmag)
                inject_lmag_err_field = inject_lmag_err
                inject_lmag = _adopt_target_depth
                # The adopted error must come from the target stream's own
                # binomial interpolation (fewer, correlated trials at one
                # position), not the annulus estimate.  When the adopted
                # depth is the total-flux bound, the residual amplitude's
                # own uncertainty (caller-supplied error or control-median
                # SE) enters in quadrature: d(mag) = sigma_F/(0.4 ln10 F).
                inject_lmag_err = (
                    inject_lmag_err_target
                    if np.isfinite(inject_lmag_err_target)
                    else np.nan
                )
                if (
                    np.isfinite(_f_resid_se)
                    and np.isfinite(_f_tot)
                    and _f_tot > 0
                ):
                    _dm_resid = float(_f_resid_se) / (
                        0.4 * np.log(10.0) * _f_tot
                    )
                    inject_lmag_err = float(
                        np.hypot(
                            inject_lmag_err
                            if np.isfinite(inject_lmag_err)
                            else 0.0,
                            _dm_resid,
                        )
                    )
                if inject_lmag_target_bounded:
                    logger.warning(
                        "Adopted target depth %.3f is a %s-side grid bound, "
                        "not an interpolated crossing: the target-pixel "
                        "completeness curve never straddled the target on "
                        "the evaluated grid.  Reported error is a floor; "
                        "treat the depth as >= this value.",
                        float(inject_lmag),
                        inject_lmag_target_bounded,
                    )
            else:
                inject_lmag_field = np.nan
                inject_lmag_err_field = np.nan

            # ---- Diagnostic plots (after target-stream adoption) -----------
            # Drawn after adoption so the figure's "adopted limit" is the
            # value actually reported; previously it rendered the
            # pre-adoption annulus crossing and disagreed with the record.
            # Plot failures must never discard a computed limit.
            if plot:
                try:
                    self._plot_completeness(
                        bracket_steps,
                        bisect_steps,
                        inject_lmag,
                        completeness_target,
                        zeropoint,
                        recovery_method,
                        position=position,
                        counts_ref=counts_ref,
                        exposure_time=exposure_time,
                        image_zeropoint=image_zeropoint,
                        snr_limit=effective_snr_limit,
                        snr_gate_factor=_snr_gate_factor,
                        inject_lmag_err=inject_lmag_err,
                        adopted_stream=(
                            "target" if np.isfinite(inject_lmag_field) else None
                        ),
                        bisect_seed_count=(
                            2 if locals().get("bracketed") else 0
                        ),
                        bisect_corr_start=_corr_bisect_start,
                        inject_lmag_field=inject_lmag_field,
                        inject_lmag_err_field=inject_lmag_err_field,
                        inject_lmag_target_bounded=inject_lmag_target_bounded,
                    )
                except Exception as exc:
                    logger.warning(
                        "Completeness plot failed (%s); limiting magnitude result unaffected.",
                        exc,
                    )

            # Optional: EMCEE diagnostic plot for one representative injected trial.
            if (
                plot
                and recovery_method == "EMCEE"
                and bool((lim_cfg.get("emcee_save_diagnostic_plot", True)))
                and np.isfinite(inject_lmag)
            ):
                try:
                    self._save_emcee_recovery_diagnostic(
                        cutout=cutout,
                        background_rms=background_rms,
                        epsf_model=epsf_model,
                        position=position,
                        m_inj=float(inject_lmag),
                        flux_for_mag=flux_for_mag,
                        avoid_positions=_avoid_positions_cutout(),
                    )
                except Exception:
                    # Diagnostic figure only - never let it kill the
                    # limit solve, but log why it failed: a bare pass
                    # here hid a store_samples misconfiguration that
                    # made this figure silently never appear.
                    logger.warning(
                        "EMCEE recovery diagnostic figure failed",
                        exc_info=True,
                    )

            # ---- Zero-flux false-alarm rate --------------------------------
            # Trial-level analogue of the production empirical-FAP veto:
            # the fraction of zero-flux controls that still crossed the
            # gate.  Re-gated under the calibrated error scale so it
            # describes the adopted gate, not the raw one.
            inject_fap = np.nan
            inject_fap_target = np.nan
            if _zero_flags is not None and len(_zero_flags):
                try:
                    if _gate_err_scale["k"] != 1.0 and _zero_fe is not None:
                        _zf, _ze, _zg = _zero_fe[0], _zero_fe[1], _zero_fe[2]
                        _ze_stat = _zero_fe[3] if len(_zero_fe) > 3 else _ze
                        _zflags = _recovered_detection_flags(
                            _zf,
                            _scale_error_with_systematics(
                                _ze, _ze_stat, _gate_err_scale["k"]
                            ),
                            0.0,
                            snr_limit,
                            lim_cfg,
                            phot_cfg=local_input_yaml.get("photometry") or {},
                            gates=_zg,
                            do_aperture_only=(
                                str(recovery_method).strip().upper() == "AP"
                            ),
                        )
                        inject_fap = float(np.mean(_zflags))
                    else:
                        inject_fap = float(np.mean(_zero_flags))
                except Exception:
                    inject_fap = np.nan
            if _zero_target_flags is not None and len(_zero_target_flags):
                inject_fap_target = float(np.mean(_zero_target_flags))
            if np.isfinite(inject_fap):
                logger.info(
                    "Zero-flux controls: empirical false-detection rate "
                    "%.1f%% at %d sites (S/N>=%.1f gate)%s.",
                    100.0 * inject_fap,
                    len(_zero_flags),
                    effective_snr_limit,
                    (
                        f"; {100.0 * inject_fap_target:.1f}% at the target pixel"
                        if np.isfinite(inject_fap_target)
                        else ""
                    ),
                )
                _fap_warn = float(
                    lim_cfg.get("inject_zero_flux_fap_warn", 0.10) or 0.10
                )
                if inject_fap > _fap_warn:
                    logger.warning(
                        "False-detection rate %.0f%% exceeds %.0f%%: a "
                        "nonzero fraction of 'recovered' trials are this "
                        "image's own noise/artifacts crossing the gate, so "
                        "the reported limit is partially a false-positive "
                        "floor -- and the production empirical-FAP veto "
                        "(which cannot fire inside trials) would reject "
                        "some of them.",
                        100.0 * inject_fap,
                        100.0 * _fap_warn,
                    )

            # ---- Analytic depth cross-check --------------------------------
            # The zero-Monte-Carlo noise-model depth, computed at the
            # target pixel and (median) across the injection sites.  The
            # adopted limit must be compared against the analytic value at
            # the same kind of site: the target pixel's local noise can be
            # much worse than the annulus sites' (masks, residuals), and
            # comparing a field-adopted limit to the target-pixel model
            # would fake a trial/production mismatch.  A persistent
            # like-for-like offset means real mismatch (matched template,
            # missing vetoes, gate gaps), not real depth.
            inject_lmag_analytic = np.nan
            inject_lmag_analytic_field = np.nan
            if bool(lim_cfg.get("inject_analytic_depth_check", True)):
                try:
                    inject_lmag_analytic = float(
                        _analytic_depth_at_target(
                            cutout,
                            cutout_cx,
                            cutout_cy,
                            epsf_model,
                            background_rms,
                            local_input_yaml,
                            effective_snr_limit,
                            recovery_method,
                            counts_ref,
                            exposure_time,
                            aperture_radius_pix=float(aperture_radius_local),
                            err_scale=float(_gate_err_scale.get("k", 1.0)),
                        )
                    )
                except Exception as _ad_exc:
                    logger.debug(
                        "Analytic depth check failed: %s", _ad_exc
                    )
                    inject_lmag_analytic = np.nan
                try:
                    _an_site_vals = np.asarray(
                        [
                            _analytic_depth_at_target(
                                cutout,
                                float(_sx),
                                float(_sy),
                                epsf_model,
                                background_rms,
                                local_input_yaml,
                                effective_snr_limit,
                                recovery_method,
                                counts_ref,
                                exposure_time,
                                aperture_radius_pix=float(aperture_radius_local),
                                err_scale=float(_gate_err_scale.get("k", 1.0)),
                            )
                            for _sx, _sy in list(
                                zip(_x_inj_all, _y_inj_all)
                            )[:12]
                        ],
                        dtype=float,
                    )
                    if np.isfinite(_an_site_vals).any():
                        inject_lmag_analytic_field = float(
                            np.nanmedian(_an_site_vals)
                        )
                except Exception as _adf_exc:
                    logger.debug(
                        "Analytic site-depth check failed: %s", _adf_exc
                    )
                    inject_lmag_analytic_field = np.nan
                if np.isfinite(inject_lmag):
                    # Like-for-like pairing: a target-adopted depth is
                    # checked against the target-pixel model, a
                    # field-adopted depth against the site median.
                    if np.isfinite(inject_lmag_field):
                        _an_cmp = inject_lmag_analytic
                        _an_where = "target pixel"
                    elif np.isfinite(inject_lmag_analytic_field):
                        _an_cmp = inject_lmag_analytic_field
                        _an_where = "injection-site median"
                    else:
                        _an_cmp = inject_lmag_analytic
                        _an_where = "target pixel"
                    if np.isfinite(_an_cmp):
                        _d_an = inject_lmag - _an_cmp
                        logger.info(
                            "Analytic noise depth (%s): %.3f "
                            "(injection limit %.3f, offset %+.3f mag).",
                            _an_where,
                            _an_cmp,
                            float(inject_lmag),
                            _d_an,
                        )
                        _an_warn = float(
                            lim_cfg.get("inject_analytic_warn_mag", 0.5)
                            or 0.5
                        )
                        if abs(_d_an) > _an_warn:
                            logger.warning(
                                "Injection limit differs from the analytic "
                                "noise depth at the %s by %+.2f mag "
                                "(> %.2f): "
                                "trial/production mismatch (matched template, "
                                "missing vetoes, or gate gaps) is inflating "
                                "the reported depth -- investigate before "
                                "trusting this limit.",
                                _an_where,
                                _d_an,
                                _an_warn,
                            )

            # The limiting magnitude is already exposure-time-normalized via flux_for_mag
            result_mag = float(inject_lmag)
            if _return_details:
                return {
                    "inject_lmag": result_mag,
                    "inject_lmag_err": float(inject_lmag_err) if np.isfinite(inject_lmag_err) else np.nan,
                    # Dual-depth reporting: the annulus median (field depth)
                    # vs the completeness crossing at the target pixel.
                    # inject_lmag adopts the target depth when the target
                    # stream ran and produced enough trials.
                    "inject_lmag_field": (
                        float(inject_lmag)
                        if not np.isfinite(inject_lmag_field)
                        else float(inject_lmag_field)
                    ),
                    "inject_lmag_target": (
                        float(inject_lmag_target)
                        if np.isfinite(inject_lmag_target)
                        else np.nan
                    ),
                    "inject_lmag_err_target": (
                        float(inject_lmag_err_target)
                        if np.isfinite(inject_lmag_err_target)
                        else np.nan
                    ),
                    "inject_lmag_err_field": (
                        float(inject_lmag_err_field)
                        if np.isfinite(inject_lmag_err_field)
                        else np.nan
                    ),
                    "inject_lmag_target_n": int(inject_lmag_target_n),
                    "target_stream_on": bool(_target_stream_on),
                    # Grid-edge bound direction for the target-stream value:
                    # "faint" (true crossing deeper than the probed edge -
                    # the depth is >= this value) or "bright" (no detections
                    # at any evaluated magnitude; refused for adoption).
                    # None = an interpolated crossing.
                    "inject_lmag_target_bounded": inject_lmag_target_bounded,
                    # Whether the reported inject_lmag itself is a grid-edge
                    # bound rather than an interpolated crossing.
                    "inject_lmag_bounded": bool(
                        np.isfinite(inject_lmag_field)
                        and inject_lmag_target_bounded is not None
                    ),
                    # Gate-calibration provenance: the measured empirical
                    # factor and whether its re-solved crossing was adopted.
                    # A failed corrected solve reverts the gate to 1.0 -
                    # snr_gate_factor alone could not distinguish that
                    # rollback from a clean k=1 measurement.
                    "snr_gate_cal_factor": (
                        float(_cal_factor_measured)
                        if np.isfinite(_cal_factor_measured)
                        else np.nan
                    ),
                    "snr_gate_cal_applied": bool(_snr_gate_factor != 1.0),
                    # Total-flux bound at the target pixel: the conditional
                    # crossing plus the pre-existing residual flux.  This
                    # is the adopted target depth when finite; it cannot
                    # diverge the way the conditional crossing does as the
                    # residual approaches the gate.
                    "inject_lmag_target_total": (
                        float(inject_lmag_target_total)
                        if np.isfinite(inject_lmag_target_total)
                        else np.nan
                    ),
                    # Pre-existing residual flux at the target pixel (e-/s,
                    # photometric scale) used for the total-flux bound.
                    "target_residual_flux": (
                        float(_f_resid_tgt)
                        if np.isfinite(_f_resid_tgt)
                        else np.nan
                    ),
                    "target_residual_snr": (
                        float(_target_snr_val)
                        if np.isfinite(_target_snr_val)
                        else np.nan
                    ),
                    # Empirical false-detection rate of the gate itself,
                    # from zero-flux control trials (the trial-level
                    # analogue of the production empirical-FAP veto).
                    "inject_fap": (
                        float(inject_fap) if np.isfinite(inject_fap) else np.nan
                    ),
                    "inject_fap_target": (
                        float(inject_fap_target)
                        if np.isfinite(inject_fap_target)
                        else np.nan
                    ),
                    "n_zero_flux_trials": (
                        int(len(_zero_flags)) if _zero_flags is not None else 0
                    ),
                    # Zero-Monte-Carlo noise-model depth at the target
                    # pixel; large |inject_lmag - inject_lmag_analytic|
                    # flags trial/production mismatch.
                    "inject_lmag_analytic": (
                        float(inject_lmag_analytic)
                        if np.isfinite(inject_lmag_analytic)
                        else np.nan
                    ),
                    # Median noise-model depth across the injection sites;
                    # the like-for-like reference when inject_lmag came
                    # from the field (annulus) stream.
                    "inject_lmag_analytic_field": (
                        float(inject_lmag_analytic_field)
                        if np.isfinite(inject_lmag_analytic_field)
                        else np.nan
                    ),
                    # Raw per-magnitude trial products so a later call on
                    # the same image/PSF can re-gate them under a different
                    # S/N threshold without rerunning photometry
                    # (multi-S/N driver).
                    "trial_products": dict(_fe_cache),
                    "target_trial_products": dict(_target_fe_cache),
                    "bracket_steps": bracket_steps,
                    "bisect_steps": bisect_steps,
                    # bisect_steps layout for the completeness plot:
                    # [0:bisect_seed_count) are the seeded bracket
                    # endpoints (bookkeeping; the bracket markers already
                    # draw those magnitudes), [bisect_seed_count:
                    # bisect_corr_start) raw-gate mids, and
                    # [bisect_corr_start:) calibrated-gate re-solve mids.
                    "bisect_seed_count": 2 if locals().get("bracketed") else 0,
                    "bisect_corr_start": _corr_bisect_start,
                    "completeness_target": completeness_target,
                    "detection_cutoff": detection_cutoff,
                    "zeropoint": zeropoint,
                    "recovery_method": recovery_method,
                    "snr_limit": effective_snr_limit,
                    "snr_gate_factor": float(_snr_gate_factor),
                    "inject_lmag_raw": (
                        float(inject_lmag_raw)
                        if np.isfinite(inject_lmag_raw)
                        else np.nan
                    ),
                    "image_zeropoint": image_zeropoint,
                    "injection_psf": locals().get("injection_psf_kind", "unknown"),
                    # Objects needed for injection cutout inset panels
                    "epsf_model": epsf_model,
                    "cutout": cutout,
                    "position": position,
                    "background_rms": background_rms,
                    "flux_for_mag": flux_for_mag,
                    "injection_df": injection_df,
                    "F_ref": F_ref,
                    "counts_ref": counts_ref,
                    "exposure_time": exposure_time,
                    "cutout_cx": cutout_cx,
                    "cutout_cy": cutout_cy,
                    "avoid_positions": _avoid_positions_cutout(),
                    "fitted_position": _fitted_position_cutout(),
                    # Empirical uncertainty calibration (or None when skipped).
                    "uncal": (
                        self.last_uncal["result"].to_dict()
                        if self.last_uncal is not None
                        else None
                    ),
                }
            return result_mag

        except Exception as exc:
            exc_type, _, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            logger.warning(
                f"getInjectedLimit failed: {exc} "
                f"[{exc_type.__name__}, {fname}:{exc_tb.tb_lineno}]"
            )
            if _return_details:
                return {
                    "inject_lmag": np.nan,
                    "inject_lmag_err": np.nan,
                    "bracket_steps": [],
                    "bisect_steps": [],
                    "completeness_target": locals().get('completeness_target', 0.5),
                    "detection_cutoff": detection_cutoff,
                    "zeropoint": zeropoint,
                    "recovery_method": None,
                    "snr_limit": None,
                    "image_zeropoint": image_zeropoint,
                    "injection_psf": locals().get("injection_psf_kind", "unknown"),
                }
            return np.nan

    def _save_emcee_recovery_diagnostic(
        self,
        *,
        cutout: np.ndarray,
        background_rms: np.ndarray | None,
        epsf_model,
        position,
        m_inj: float,
        flux_for_mag,
        avoid_positions=None,
    ) -> None:
        """
        Save a simple emcee diagnostic plot (trace + marginal histograms)
        for one injected recovery near the final limiting magnitude.
        """
        import matplotlib.pyplot as plt

        lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
        phot_cfg = self.input_yaml.get("photometry") or {}

        # Inject off-target: no transient position is ever a trial site.
        H, W = cutout.shape
        # Target is at the cutout centre by construction.
        x0c = (W - 1) / 2.0
        y0c = (H - 1) / 2.0
        fwhm_px = float(self.input_yaml.get("fwhm", 3.0))
        r_min = float(lim_cfg.get("inject_min_radius_fwhm", 2.0)) * fwhm_px
        r_base = float(lim_cfg.get("inject_source_location", 3.0)) * fwhm_px
        r_inj = float(max(r_min, r_base))
        pts = np.asarray(
            points_in_circum(r_inj, center=(x0c, y0c), n=16), dtype=float
        )
        try:
            _avoid = np.asarray(avoid_positions, dtype=float).reshape(-1, 2)
            _avoid = _avoid[np.isfinite(_avoid).all(axis=1)]
        except (TypeError, ValueError):
            _avoid = np.empty((0, 2), dtype=float)
        _ap_r = float(phot_cfg.get("aperture_radius", fwhm_px))
        _min_sep = 2.0 * _ap_r + fwhm_px
        _in_bounds = (
            (pts[:, 0] >= _ap_r)
            & (pts[:, 0] <= W - 1 - _ap_r)
            & (pts[:, 1] >= _ap_r)
            & (pts[:, 1] <= H - 1 - _ap_r)
        )
        _d_primary = np.hypot(pts[:, 0] - x0c, pts[:, 1] - y0c)
        _d_min = _d_primary.copy()
        if _avoid.size:
            _d_min = np.minimum(
                _d_min,
                np.min(
                    np.hypot(
                        pts[:, 0, None] - _avoid[None, :, 0],
                        pts[:, 1, None] - _avoid[None, :, 1],
                    ),
                    axis=1,
                ),
            )
        _allowed = _in_bounds & (_d_min >= _min_sep)
        if np.any(_allowed):
            _pick = int(np.argmax(np.where(_allowed, _d_min, -np.inf)))
        elif np.any(_in_bounds):
            _pick = int(np.argmax(np.where(_in_bounds, _d_min, -np.inf)))
        else:
            _pick = int(np.argmax(_d_min))
        x0, y0 = float(pts[_pick, 0]), float(pts[_pick, 1])
        F = float(flux_for_mag(float(m_inj)))
        psf_add = _render_epsf_on_cutout(epsf_model, H, W, x0, y0, F)
        # Preserve no-data regions: do not inject into NaNs and keep them NaN.
        invalid = ~np.isfinite(cutout)
        psf_add = np.asarray(psf_add, dtype=float)
        if np.any(invalid):
            psf_add[invalid] = 0.0
        img = np.asarray(cutout, dtype=float) + psf_add
        if np.any(invalid):
            img = np.asarray(img, dtype=float)
            img[invalid] = np.nan

        # Small stamp for speed.
        half = int(np.ceil(max(6.0, 3.0 * fwhm_px)))
        xi = int(np.floor(x0))
        yi = int(np.floor(y0))
        x1 = max(0, xi - half)
        x2 = min(W, xi + half + 2)
        y1 = max(0, yi - half)
        y2 = min(H, yi + half + 2)
        stamp = np.asarray(img[y1:y2, x1:x2], dtype=float)
        gx, gy = np.meshgrid(np.arange(stamp.shape[1]), np.arange(stamp.shape[0]))

        rms_stamp = None
        if background_rms is not None:
            rms_stamp = np.asarray(background_rms[y1:y2, x1:x2], dtype=float)
            rms_stamp = np.abs(rms_stamp)

        from ..photometry.psf import MCMCFitter

        model = epsf_model.copy()
        model.x_0.value = float(x0 - x1)
        model.y_0.value = float(y0 - y1)
        model.flux.value = float(F)

        raw_delta = phot_cfg.get("emcee_delta", None)
        delta_px = float(raw_delta) if raw_delta is not None else 1.0

        fitter = MCMCFitter(
            nwalkers=int(phot_cfg.get("emcee_nwalkers", 20)),
            nsteps=int(phot_cfg.get("emcee_nsteps", 5000)),
            delta=float(delta_px),
            burnin_frac=float(phot_cfg.get("emcee_burnin_frac", 0.3)),
            thin=int(phot_cfg.get("emcee_thin", 10)),
            adaptive_tau_target=int(phot_cfg.get("emcee_adaptive_tau_target", 50)),
            min_autocorr_N=int(phot_cfg.get("emcee_min_autocorr_N", 100)),
            batch_steps=int(phot_cfg.get("emcee_batch_steps", 100)),
            jitter_scale=float(phot_cfg.get("emcee_jitter_scale", 0.01)),
            # Without store_samples the fitter releases the chain and
            # fit_info["samples"] stays empty - this diagnostic exists to
            # plot that chain, so it must be kept.
            store_samples=True,
            use_nddata_uncertainty=True,
            gain=float(resolve_gain_e_per_adu(None, self.input_yaml)),
            readnoise=float(self.input_yaml.get("read_noise", 0.0)),
            background_rms=rms_stamp,
        )
        fitter(model, gx, gy, stamp, use_nddata_uncertainty=True)

        chain = fitter.fit_info.get("samples", {}).get(0, None)
        if chain is None or np.asarray(chain).ndim != 2 or np.asarray(chain).shape[0] < 10:
            return
        chain = np.asarray(chain, dtype=float)
        npar = chain.shape[1]
        # Prefer the parameter names recorded with the fit; models whose
        # param order is not (flux, x_0, y_0) would otherwise be mislabeled.
        labels = None
        per_src = fitter.fit_info.get("per_source")
        if isinstance(per_src, (list, tuple)) and per_src:
            rec = per_src[-1]
            if isinstance(rec, dict):
                labels = rec.get("param_names") or rec.get("paramnames")
        if not labels or len(labels) != npar:
            labels = getattr(fitter, "param_names", None) or [
                f"p{i}" for i in range(npar)
            ]
        labels = [str(p) for p in labels]

        apply_autophot_mplstyle()
        fig, axes = plt.subplots(2, len(labels), figsize=fit_to_pagewidth(3.2 * len(labels), 4.6), constrained_layout=True)
        if len(labels) == 1:
            axes = np.array([[axes[0]], [axes[1]]])

        for j, lab in enumerate(labels):
            ax_t = axes[0, j]
            ax_h = axes[1, j]
            ax_t.plot(chain[:, j], lw=0.5, color="0.2")
            ax_t.set_title(lab)
            ax_t.set_xlabel("MCMC Sample Index")
            ax_t.set_ylabel("Parameter Value")

            v = chain[:, j]
            v = v[np.isfinite(v)]
            if v.size > 0:
                try:
                    be = np.histogram_bin_edges(v, bins="fd")
                except Exception:
                    be = 40
                ax_h.hist(v, bins=be, histtype="step", color="0.2")
            ax_h.set_xlabel(lab)
            ax_h.set_ylabel("Count")

        fpath = self.input_yaml.get("fpath", "frame")
        base = os.path.splitext(os.path.basename(str(fpath)))[0]
        outdir = (
            str(self.input_yaml.get("write_dir"))
            if self.input_yaml.get("write_dir") not in (None, "", "None")
            else os.path.dirname(str(fpath))
        )
        if not outdir:
            outdir = "."
        save_png = os.path.join(
            outdir, f"Injection_EMCEE_{base}{get_plot_ext(getattr(self, 'input_yaml', None))}"
        )
        fig.suptitle(f"EMCEE recovery diagnostic (m_inj={float(m_inj):.3f})", fontsize=10)
        autophot_sci_axes(fig)
        fig.savefig(save_png, dpi=150, bbox_inches="tight", facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))
        plt.close(fig)

    def _solve_m50_logistic_emcee(
        self,
        *,
        run_trials_at_mag,
        pool,
        m_guess: float,
        redo: int,
        completeness_target: float,
        lim_cfg: dict,
    ) -> tuple[float, float]:
        """
        Fit a logistic completeness curve with emcee and return (m50, m50_err).

        We model P(det|m) = 1 / (1 + exp((m - m50)/s)), with s>0.
        Each injected trial is a Bernoulli outcome det in {0,1}.
        """
        import emcee
        import matplotlib.pyplot as plt

        nmags = int(lim_cfg.get("logistic_emcee_nmags", 9))
        nmags = max(5, min(nmags, 21))
        span = float(lim_cfg.get("logistic_emcee_span_mag", 1.5))
        span = max(0.5, min(span, 5.0))

        mags = np.linspace(float(m_guess) - span, float(m_guess) + span, nmags)
        outcomes_m = []
        outcomes_y = []
        for m in mags:
            _, _, _, _, flags = run_trials_at_mag(float(m), redo=int(redo), pool=pool, return_flags=True)
            outcomes_m.extend([float(m)] * int(len(flags)))
            outcomes_y.extend([1.0 if bool(v) else 0.0 for v in np.asarray(flags).ravel().tolist()])

        x = np.asarray(outcomes_m, dtype=float)
        y = np.asarray(outcomes_y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x = x[ok]
        y = y[ok]
        if x.size < 30:
            raise RuntimeError(f"Too few trials for logistic_emcee fit (N={x.size}).")

        p_t = float(np.clip(completeness_target, 1e-6, 1.0 - 1e-6))
        n_det = float(np.sum(y))
        if n_det == 0.0 or n_det == float(x.size):
            # A one-sided grid contains no information about the transition;
            # the posterior would be set by the prior bounds, not the data.
            raise RuntimeError(
                "Completeness grid is one-sided (all detections or all "
                "misses); the transition is not sampled."
            )
        # The target completeness must be bracketed by the empirical
        # recovery fractions at the grid ends; otherwise the fit can return
        # a prior-dominated m50 that looks like a measurement.
        emp_ends = []
        for m in (float(np.min(x)), float(np.max(x))):
            mm = x == m
            emp_ends.append(float(np.mean(y[mm])))
        if not (emp_ends[1] <= p_t <= emp_ends[0]):
            raise RuntimeError(
                "Completeness target %.2f not bracketed by grid ends "
                "(recovery %.2f -> %.2f); refusing prior-dominated fit."
                % (p_t, emp_ends[0], emp_ends[1])
            )

        def log_prior(theta):
            m50, log_s = theta
            if not np.isfinite(m50) or not np.isfinite(log_s):
                return -np.inf
            s = np.exp(log_s)
            if s <= 0:
                return -np.inf
            # weakly-informative priors around the guessed transition
            if abs(m50 - float(m_guess)) > 5.0:
                return -np.inf
            if not (1e-3 <= s <= 5.0):
                return -np.inf
            return 0.0

        def log_like(theta):
            m50, log_s = theta
            s = np.exp(log_s)
            z = (x - m50) / s
            # P(det) = 1/(1+exp(z))
            p = 1.0 / (1.0 + np.exp(np.clip(z, -60, 60)))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        def log_prob(theta):
            lp = log_prior(theta)
            if not np.isfinite(lp):
                return -np.inf
            return lp + log_like(theta)

        nwalkers = int(lim_cfg.get("logistic_emcee_nwalkers", 32))
        nwalkers = max(12, min(nwalkers, 96))
        nsteps = int(lim_cfg.get("logistic_emcee_nsteps", 2000))
        nsteps = max(400, min(nsteps, 20000))
        burn_frac = float(lim_cfg.get("logistic_emcee_burnin_frac", 0.3))
        burn_frac = max(0.1, min(burn_frac, 0.7))

        # init walkers around (m_guess, log(span/4)); use the instance RNG so
        # rng_seed reproducibility applies to the logistic fit too.
        ndim = 2
        p0 = np.zeros((nwalkers, ndim), dtype=float)
        p0[:, 0] = float(m_guess) + 0.05 * self._rng.standard_normal(nwalkers)
        p0[:, 1] = np.log(max(0.1, span / 4.0)) + 0.25 * self._rng.standard_normal(nwalkers)

        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        sampler.run_mcmc(p0, nsteps, progress=False)
        chain = sampler.get_chain()
        discard = int(burn_frac * chain.shape[0])
        flat = sampler.get_chain(discard=discard, flat=True)
        if flat.shape[0] < 50:
            raise RuntimeError("Too few posterior samples after burn-in.")

        # Enforce convergence rather than trusting a chain that happened to
        # finish: R-hat, ESS, and acceptance fraction are checked and a
        # non-converged fit falls back to the bisection result upstream.
        try:
            from .mcmc_diagnostics import assess_convergence

            _conv = assess_convergence(
                # emcee returns (steps, walkers, params); the diagnostics
                # want (walkers, steps, params).
                np.transpose(
                    sampler.get_chain(discard=discard), (1, 0, 2)
                ),
                sampler.acceptance_fraction,
            )
            if not _conv.converged:
                raise RuntimeError(
                    "logistic_emcee chain failed convergence checks "
                    "(flags=0x%x, rhat=%s, ess=%s, acc=%.3f)."
                    % (
                        int(_conv.flags),
                        (
                            "%.3f" % _conv.rhat
                            if np.isfinite(_conv.rhat)
                            else "nan"
                        ),
                        (
                            "%.0f" % _conv.n_eff
                            if np.isfinite(_conv.n_eff)
                            else "nan"
                        ),
                        float(_conv.acceptance_fraction),
                    )
                )
        except ImportError:
            logger.debug(
                "utils.mcmc_diagnostics unavailable; skipping convergence check."
            )

        m50_samp = flat[:, 0]
        s_samp = np.exp(flat[:, 1])
        # Transform each posterior sample to the magnitude at which completeness
        # equals completeness_target (m = m50 + s*ln((1-p)/p); reduces to m50
        # for p=0.5) so non-50% targets get the correct posterior.
        m_targ_samp = m50_samp + s_samp * np.log((1.0 - p_t) / p_t)
        m50 = float(np.nanmedian(m_targ_samp))
        m50_err = float(
            0.5
            * (np.nanpercentile(m_targ_samp, 84) - np.nanpercentile(m_targ_samp, 16))
        )

        # Reject posteriors pinned to the prior edge or landing far outside
        # the sampled grid - both mean the likelihood did not locate m50.
        _x_lo, _x_hi = float(np.min(x)), float(np.max(x))
        _edge = np.abs(m50_samp - float(m_guess)) > 4.9
        if (
            not (_x_lo - 1.0 <= m50 <= _x_hi + 1.0)
            or float(np.mean(_edge)) > 0.5
        ):
            raise RuntimeError(
                "logistic_emcee result (%.3f) lies outside the sampled grid "
                "[%.2f, %.2f] or is pinned at the prior bound; the data did "
                "not constrain the transition."
                % (m50, _x_lo, _x_hi)
            )

        # Always write a diagnostic plot for the logistic completeness fit.
        try:
            fpath = str(self.input_yaml.get("fpath", "frame"))
            base = os.path.splitext(os.path.basename(fpath))[0]
            outdir = (
                str(self.input_yaml.get("write_dir"))
                if self.input_yaml.get("write_dir") not in (None, "", "None")
                else os.path.dirname(fpath)
            )
            if not outdir:
                outdir = "."
            os.makedirs(outdir, exist_ok=True)
            save_png = os.path.join(
                outdir, f"Completeness_EMCEE_{base}{get_plot_ext(getattr(self, 'input_yaml', None))}"
            )

            from ..core.plotting_utils import apply_autophot_mplstyle

            apply_autophot_mplstyle()

            # empirical completeness per mag point
            emp = []
            emp_err = []
            for m in mags:
                mask = x == float(m)
                n = int(np.sum(mask))
                if n > 0:
                    p = float(np.mean(y[mask]))
                    emp.append(p)
                    emp_err.append(np.sqrt(p * (1.0 - p) / n))
                else:
                    emp.append(np.nan)
                    emp_err.append(np.nan)
            emp = np.asarray(emp, float)
            emp_err = np.asarray(emp_err, float)

            apply_autophot_mplstyle()
            fig, ax = plt.subplots(figsize=set_size(340, 1))
            ax.errorbar(
                mags, emp * 100.0, yerr=emp_err * 100.0,
                fmt="o", ms=4, color=PLOT_COLORS.get('epsf_recovery', '#003366'), ecolor="0.6",
                capsize=4 / 4, elinewidth=0.5, label="empirical", zorder=4,
            )

            # Posterior curves: the whole point of logistic_emcee over
            # logistic_mle is the posterior, so draw its 16-84 percentile
            # band rather than a lone median line.
            mm = np.linspace(np.nanmin(mags), np.nanmax(mags), 200)
            _s_all = np.exp(flat[:, 1])
            _keep = min(400, flat.shape[0])
            _idx = self._rng.choice(flat.shape[0], _keep, replace=False)
            _m50_all = flat[:, 0]
            _zz = np.clip(
                (mm[None, :] - _m50_all[_idx, None]) / _s_all[_idx, None],
                -60, 60,
            )
            _pp = 1.0 / (1.0 + np.exp(_zz)) * 100.0
            ax.fill_between(
                mm,
                np.nanpercentile(_pp, 16, axis=0),
                np.nanpercentile(_pp, 84, axis=0),
                color=PLOT_COLORS.get('fwhm_rejected', '#E31B23'),
                alpha=0.2, lw=0, zorder=2,
                label="logistic 16-84%",
            )
            s_med = float(np.nanmedian(_s_all))
            # The curve is the logistic in (m50_mid, s): for
            # completeness_target != 0.5 the adopted ``m50`` is the p_t
            # crossing, not the midpoint, and using it here would draw the
            # curve crossing 50% at the p_t location.
            m50_mid = float(np.nanmedian(_m50_all))
            p_med = 1.0 / (1.0 + np.exp(np.clip((mm - m50_mid) / s_med, -60, 60))) * 100.0
            ax.plot(mm, p_med, "-", lw=0.8, color=PLOT_COLORS.get('fwhm_rejected', '#E31B23'),
                    label="logistic (median)", zorder=3)

            ax.axhline(float(completeness_target) * 100.0, color="0.6", lw=0.5, ls="--")
            ax.axvline(float(m50), color="k", lw=0.5, ls="--",
                       label=f"m50 = {m50:.2f} $\\pm$ {m50_err:.2f}", zorder=3)
            ax.set_xlabel("Injected ePSF Instrumental Magnitude [mag]")
            ax.set_ylabel("Recovery fraction [%]")
            ax.set_ylim(-3.0, 105.0)

            # No x inversion: magnitude increases left-to-right (bright to
            # faint), matching the main Completeness_ panel.  The p~0 end
            # sits at the lower right, so lower-left is free for the legend.
            ax.legend(loc="lower left", fontsize=8, frameon=False)
            safe_tight_layout(fig)
            autophot_sci_axes(fig)
            fig.savefig(save_png, dpi=150, bbox_inches="tight", facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))
            plt.close(fig)
        except Exception:
            # Diagnostic figure only - never let it kill the solve, but do
            # not swallow the reason silently either.
            logging.getLogger(__name__.rsplit(".", 1)[-1]).warning(
                "logistic_emcee diagnostic figure failed", exc_info=True
            )

        return m50, m50_err

    # -----------------------------------------------------------------------
    # S/N vs magnitude diagnostic
    # -----------------------------------------------------------------------

    def _bootstrap_m50_uncertainty(
        self,
        flag_by_mag: dict,
        completeness_target: float,
        group: int = 1,
    ) -> float:
        """
        Site-resample bootstrap for the limiting-magnitude uncertainty.

        For each evaluated magnitude we hold the *set* of per-site detection
        flags fixed and resample sites with replacement, then refit the
        logistic completeness curve and record the magnitude at
        ``completeness_target``.  The scatter of the resulting magnitudes is
        the Monte-Carlo error due to *which sites were drawn* -- the dominant
        uncertainty that the two-endpoint interpolation error misses.

        ``group`` is the number of consecutive flag entries belonging to one
        physical site (the jitter repetitions): those share the local
        environment and must be resampled together.  Falls back to
        trial-level resampling when the flag count is not a multiple of
        ``group``.

        Runs entirely on cached flags; no extra photometry trials are needed.

        Returns NaN when there are too few converged resamples.
        """
        lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
        n_boot = int(lim_cfg.get("m50_bootstrap_n", 200))
        if n_boot <= 0:
            return np.nan

        mags = np.asarray(sorted(flag_by_mag), dtype=float)
        flag_sets = [np.asarray(flag_by_mag[m], dtype=bool) for m in mags]
        n_per = np.asarray([len(f) for f in flag_sets], dtype=int)
        n_tot = int(n_per.sum())
        n_det = int(sum(int(f.sum()) for f in flag_sets))
        if mags.size < 2 or n_tot == 0 or n_det == 0 or n_det == n_tot:
            return np.nan

        # The same physical sites (in the same order) are injected at every
        # magnitude, so a hard site is hard at every magnitude.  Resampling
        # each magnitude independently would discard that correlation and
        # underestimate the uncertainty -- draw one site-index set shared by
        # all magnitudes.  Requires identical flag order across mags.
        if not np.all(n_per == n_per[0]):
            logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
            logger.debug(
                "m50 bootstrap skipped: flag counts differ across magnitudes"
            )
            return np.nan
        n_sites = int(n_per[0])

        p_t = float(np.clip(completeness_target, 1e-6, 1.0 - 1e-6))
        rng = self._rng
        group = int(group) if group and int(group) > 1 else 1
        if n_sites % group != 0:
            group = 1
        n_groups = n_sites // group
        m_targets = []
        for _ in range(n_boot):
            g_idx = rng.integers(0, n_groups, n_groups)
            # Expand group indices to consecutive per-trial indices so all
            # repetitions of a resampled site move together.
            site_idx = (
                np.repeat(g_idx * group, group)
                + np.tile(np.arange(group), n_groups)
            )
            y = np.concatenate([f[site_idx] for f in flag_sets])
            x = np.repeat(mags, n_sites)
            m50_b, s_b = _logistic_completeness_mle(x, y)
            if np.isfinite(m50_b) and np.isfinite(s_b) and s_b > 0:
                m_targets.append(_logistic_m_at_target(m50_b, s_b, p_t))

        if len(m_targets) < max(20, n_boot // 4):
            return np.nan
        return float(np.nanstd(np.asarray(m_targets)))

    def analyze_snr_vs_magnitude(
        self,
        sources: pd.DataFrame,
        zeropoint: float,
        flux_for_mag=None,
        snr_bins: list = None,
        plot: bool = True,
    ) -> dict:
        """
        Group catalog sources by S/N and summarize their apparent magnitudes.

        Cross-check for the completeness plot: shows what real sources look
        like at each S/N level.

        Parameters
        ----------
        sources : pd.DataFrame
            Source catalog with columns: SNR, flux_AP (or mag)
        zeropoint : float
            Photometric zeropoint to convert instrumental to apparent magnitude
        flux_for_mag : callable, optional
            Function to convert instrumental magnitude to flux (for consistency with limiting magnitude)
        snr_bins : list, optional
            S/N bin edges (default: [3, 5, 10, 20, 50, 100])
        plot : bool
            Whether to create a diagnostic plot

        Returns
        -------
        dict
            Dictionary with S/N bins and corresponding magnitude statistics
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        
        if snr_bins is None:
            snr_bins = [3, 5, 10, 20, 50, 100]

        if "SNR" not in sources.columns:
            logger.error("Source catalog missing SNR column")
            return {}
        
        if "flux_AP" in sources.columns:
            # flux_AP is e-/s from Aperture.measure; mag() is instrumental in that system
            from ..core.functions import mag
            # Copy before adding the analysis column -- mutating the
            # caller's catalog DataFrame in place leaks apparent_mag into
            # downstream code that reuses it.
            sources = sources.copy()
            sources["apparent_mag"] = (
                mag(sources["flux_AP"].values)
                + zeropoint
                + _ap_diff_resid(self.input_yaml)
            )
            logger.info("Using pipeline convention: mag(flux_AP/s) + zeropoint")
        elif "mag" in sources.columns:
            # Use existing magnitude column (assuming it's apparent)
            sources = sources.copy()
            sources["apparent_mag"] = sources["mag"]
        else:
            logger.error("Source catalog missing flux_AP or mag column")
            return {}

        sources = sources[np.isfinite(sources["apparent_mag"]) & np.isfinite(sources["SNR"])]

        results = {}
        for i in range(len(snr_bins) - 1):
            snr_min = snr_bins[i]
            snr_max = snr_bins[i + 1]
            
            bin_sources = sources[(sources["SNR"] >= snr_min) & (sources["SNR"] < snr_max)]
            
            if len(bin_sources) > 0:
                results[f"{snr_min}-{snr_max}"] = {
                    "count": len(bin_sources),
                    "snr_median": float(np.median(bin_sources["SNR"])),
                    "mag_median": float(np.median(bin_sources["apparent_mag"])),
                    "mag_mean": float(np.mean(bin_sources["apparent_mag"])),
                    "mag_std": float(np.std(bin_sources["apparent_mag"])),
                    "mag_min": float(np.min(bin_sources["apparent_mag"])),
                    "mag_max": float(np.max(bin_sources["apparent_mag"])),
                }
        
        logger.info("S/N vs magnitude analysis: %s bins with data", len(results))
        for bin_name, stats in results.items():
            logger.info(
                f"  S/N {bin_name}: n={stats['count']}, "
                f"mag={stats['mag_median']:.2f} +/- {stats['mag_std']:.2f}"
            )
        
        if plot:
            self._plot_snr_vs_magnitude(sources, snr_bins, results, zeropoint)
        
        return results

    def _plot_snr_vs_magnitude(
        self,
        sources: pd.DataFrame,
        snr_bins: list,
        results: dict,
        zeropoint: float,
    ) -> None:
        """
        Create diagnostic plot showing S/N vs apparent magnitude relationship.
        """
        import logging
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        import matplotlib.pyplot as plt
        from ..core.functions import set_size
        
        fpath = str(self.input_yaml.get("fpath", "frame"))
        base = os.path.splitext(os.path.basename(fpath))[0]
        write_dir = (
            str(self.input_yaml.get("write_dir"))
            if self.input_yaml.get("write_dir") not in (None, "", "None")
            else os.path.dirname(fpath)
        )
        if not write_dir:
            write_dir = "."

        apply_autophot_mplstyle()

        fig, ax = plt.subplots(figsize=set_size(340, 1.5))
        
        sc = ax.scatter(
            sources["SNR"],
            sources["apparent_mag"],
            s=get_marker_size('medium') ** 2,
            alpha=0.3,
            color=PLOT_COLORS.get('snr_mag_scatter', '#4E857B'),
            label="Sources",
        )
        
        for _ib, (bin_name, stats) in enumerate(results.items()):
            ax.plot(
                stats["snr_median"],
                stats["mag_median"],
                "o",
                color=PLOT_COLORS.get('target', '#E31B23'),
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=1.0,
                label="Bin median" if _ib == 0 else "",
            )
            ax.errorbar(
                stats["snr_median"],
                stats["mag_median"],
                yerr=stats["mag_std"],
                fmt="none",
                color=PLOT_COLORS.get('target', '#E31B23'),
                elinewidth=0.5,
                capsize=8 / 4,
                alpha=0.7,
            )
        
        ax.set_xlabel("S/N", fontsize=10)
        ax.set_ylabel("Apparent magnitude [mag]", fontsize=10)
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.3, linestyle="--")
        
        safe_tight_layout(fig)
        save_loc = os.path.join(
            write_dir, f"SNR_vs_Mag_{base}{get_plot_ext(getattr(self, 'input_yaml', None))}"
        )
        autophot_sci_axes(fig)
        fig.savefig(save_loc, dpi=150, bbox_inches="tight", facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))
        plt.close(fig)

        logger.info("S/N vs magnitude plot saved to %s", save_loc)

    # -----------------------------------------------------------------------
    # Diagnostic plot
    # -----------------------------------------------------------------------

    def _plot_completeness(
        self,
        bracket_steps,
        bisect_steps,
        inject_lmag,
        completeness_target,
        zeropoint,
        recovery_method,
        position=None,
        counts_ref=None,
        exposure_time=None,
        image_zeropoint=None,
        snr_limit=None,
        snr_gate_factor=None,
        multi_snr_details=None,
        inject_lmag_err=None,
        adopted_stream=None,
        bisect_seed_count=None,
        bisect_corr_start=None,
        inject_lmag_field=None,
        inject_lmag_err_field=None,
        inject_lmag_target_bounded=None,
    ) -> None:
        """
        Plot the completeness curve.

        Draws the bracket/bisection search trajectories and marks the
        adopted m50.  When the target-position stream adopted a different
        depth than the annulus crossing, ``inject_lmag`` is the value
        actually reported and ``adopted_stream`` says which stream it came
        from ("target"/"field").  ``inject_lmag_field`` is the
        field-annulus crossing - the m50 of the drawn trajectories - and
        ``inject_lmag_target_bounded`` is "faint"/"bright" when the
        adopted value is a grid-edge bound rather than an interpolated
        crossing.  If ``multi_snr_details`` is provided,
        draws all S/N thresholds' trajectories with distinct colors on the
        same plot.
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

        recovery_method_upper = str(recovery_method).strip().upper()

        # The apparent-mag axis uses the zeropoint for the recovery method.
        if image_zeropoint is not None:
            if recovery_method_upper in ("PSF", "EMCEE"):
                selected_zeropoint = image_zeropoint.get("PSF", {}).get("zeropoint", zeropoint)
            else:  # AP method
                selected_zeropoint = image_zeropoint.get("AP", {}).get("zeropoint", zeropoint)
        else:
            selected_zeropoint = zeropoint

        fpath = str(self.input_yaml.get("fpath", "frame"))
        base = os.path.splitext(os.path.basename(fpath))[0]
        write_dir = (
            str(self.input_yaml.get("write_dir"))
            if self.input_yaml.get("write_dir") not in (None, "", "None")
            else os.path.dirname(fpath)
        )
        if not write_dir:
            write_dir = "."
        os.makedirs(write_dir, exist_ok=True)

        try:
            apply_autophot_mplstyle()
        except Exception:
            # Style is optional; plot still works without it.
            pass

        plt.ioff()

        fig = plt.figure(figsize=set_size(540, 0.8))
        ax = fig.add_subplot(111)

        # Trajectories are drawn as scatter + arrows, not a polyline: a single
        # line makes the bisection look like it "jumps" across large intervals.

        # Adopted limit: use the interpolated m50 (inject_lmag) rather than the
        # last evaluated step (which can be above/below 50%).
        adopted_mag = float(inject_lmag) if np.isfinite(inject_lmag) else np.nan

        # Rotated on-line labels (m50 + adopted-bound) drawn at the axes top;
        # after the axes is laid out their real extents are measured and any
        # colliding labels cascade downward before saving.
        _pending_top_labels = []

        # ---- Bracket/bisection search trajectories & adopted-limit lines ----
        # Color palette for multi-S/N thresholds (up to 6 distinct)
        # Light/dark pairs drawn from the RPTH palette + swatches
        # (plotting_utils.RPTH / PLOT_COLORS); each threshold gets one hue.
        _palette = [
            ("#5B9BD5", "#005CAB"),  # sky blue / medium blue
            ("#E31B23", "#8F1D22"),  # red / deep red
            ("#FFC325", "#D9A020"),  # accent yellow / deep yellow
            ("#4E857B", "#35655E"),  # sage / deep sage
            ("#8FA9BD", "#4E5B7A"),  # steel / slate
            ("#17A2B8", "#0D6577"),  # teal / dark teal (matches 'additional_target')
        ]
        _markers = ["o", "s", "^", "D", "v", "P"]

        if multi_snr_details is not None and len(multi_snr_details) > 1:
            # --- Multi-SNR: draw all thresholds with distinct colours ---
            # Colour encodes the S/N threshold; marker fill encodes the
            # search role (filled = bracket, open = bisection).  Relying on
            # light/dark shades of one hue alone was illegible at small
            # marker sizes.
            # Adopted depths that are not their own trajectory's crossing
            # (target-position bound adoptions) are collected here and
            # drawn once per unique value after the loop.
            _foreign_adopted = []
            for idx, detail in enumerate(multi_snr_details):
                d_snr = detail.get("snr_limit")
                d_bracket = detail.get("bracket_steps", [])
                d_bisect = detail.get("bisect_steps", [])
                d_lmag = detail.get("inject_lmag", np.nan)
                try:
                    d_lmag_err = float(detail.get("inject_lmag_err"))
                except (TypeError, ValueError):
                    d_lmag_err = np.nan
                d_ctarget = detail.get("completeness_target", 0.5)

                c_brk, c_bis = _palette[idx % len(_palette)]
                mk = _markers[idx % len(_markers)]
                tag = f"S/N$\\geq${d_snr:.0f}" if d_snr is not None else f"#{idx+1}"

                if d_bracket:
                    bm, bc, _ = zip(*[(s[0], s[1], s[2]) for s in d_bracket])
                    bc_pct = np.asarray(bc, float) * 100.0
                    bm = np.asarray(bm, float)
                    ax.scatter(bm, bc_pct, s=26, color=c_brk, alpha=0.9,
                               edgecolors="none", marker=mk, zorder=4)
                    for i in range(len(bm) - 1):
                        ax.annotate("", xy=(bm[i+1], bc_pct[i+1]),
                                    xytext=(bm[i], bc_pct[i]),
                                    arrowprops=dict(arrowstyle="->", color=c_brk,
                                                    lw=0.7, alpha=0.75))

                if d_bisect:
                    # Layout: [seeded bracket endpoints][raw-gate mids]
                    # [calibrated-gate re-solve mids].  The seeds duplicate
                    # the bracket markers already drawn filled, and the two
                    # joins are bookkeeping, not search steps - markers and
                    # arrows only span the real mid sequences.
                    _n_seed = min(
                        int(detail.get("bisect_seed_count") or 0),
                        len(d_bisect),
                    )
                    _corr0 = detail.get("bisect_corr_start")
                    if _corr0 is None:
                        _segs = [d_bisect[_n_seed:]]
                    else:
                        _corr0 = min(
                            max(int(_corr0), _n_seed), len(d_bisect)
                        )
                        _segs = [
                            d_bisect[_n_seed:_corr0],
                            d_bisect[_corr0:],
                        ]
                    for _seg in _segs:
                        if not _seg:
                            continue
                        bm, bc, _ = zip(*[(s[0], s[1], s[2]) for s in _seg])
                        bc_pct = np.asarray(bc, float) * 100.0
                        bm = np.asarray(bm, float)
                        ax.scatter(bm, bc_pct, s=26, facecolors="none",
                                   edgecolors=c_bis, linewidths=0.9, marker=mk,
                                   zorder=5)
                        for i in range(len(bm) - 1):
                            ax.annotate("", xy=(bm[i+1], bc_pct[i+1]),
                                        xytext=(bm[i], bc_pct[i]),
                                        arrowprops=dict(arrowstyle="->", color=c_bis,
                                                        lw=0.7, alpha=0.75))

                d_adopted = float(d_lmag) if np.isfinite(d_lmag) else np.nan
                # The drawn trajectories are the field-annulus stream, so
                # their completeness_target crossing is inject_lmag_field;
                # inject_lmag is the reported depth, which the
                # target-position stream can set to a bound the drawn
                # curves never cross.  The line/diamond/label mark the
                # crossing - a marker at the adopted value would claim a
                # crossing the data did not show.  A foreign adopted depth
                # gets a separate bound-styled line drawn after the loop.
                try:
                    d_field = float(detail.get("inject_lmag_field"))
                except (TypeError, ValueError):
                    d_field = np.nan
                if not np.isfinite(d_field):
                    d_field = d_adopted
                try:
                    d_field_err = float(detail.get("inject_lmag_err_field"))
                except (TypeError, ValueError):
                    d_field_err = np.nan
                if not np.isfinite(d_field_err):
                    d_field_err = d_lmag_err
                d_foreign = (
                    np.isfinite(d_adopted)
                    and np.isfinite(d_field)
                    and abs(d_adopted - d_field) > 1e-6
                )
                if np.isfinite(d_field):
                    ax.axvline(d_field, color=c_brk, lw=0.8, ls="--",
                               zorder=6, alpha=0.9)
                    ax.scatter([d_field], [float(d_ctarget) * 100.0],
                               s=32, marker="D", c=c_brk,
                               edgecolors="white", linewidth=0.4, zorder=7)
                    # On-line m50 label instead of 6 legend rows.
                    _lm_txt = f"{d_field:.2f}"
                    if np.isfinite(d_field_err):
                        _lm_txt += f"$\\pm${float(d_field_err):.2f}"
                    _pending_top_labels.append(
                        ax.text(
                            d_field, 0.97, _lm_txt,
                            transform=ax.get_xaxis_transform(),
                            rotation=90, va="top", ha="right", fontsize=7,
                            color=c_brk,
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.75,
                                      edgecolor="none"),
                            zorder=8,
                        )
                    )
                if d_foreign:
                    _foreign_adopted.append(
                        (
                            d_adopted,
                            d_lmag_err,
                            detail.get("inject_lmag_target_bounded")
                            if detail.get("inject_lmag_bounded")
                            else None,
                            idx,
                        )
                    )

            # The target-pixel bound is gate-independent, so thresholds
            # commonly adopt the identical value - coincident lines are
            # drawn once in a neutral colour so they do not hide each
            # other; a value unique to one threshold keeps its colour.
            # Dotted linestyle stays distinct from the dashed m50 lines.
            _adopted_groups = []
            for _av, _ae, _bdir, _idx in _foreign_adopted:
                for _g in _adopted_groups:
                    if np.isclose(_av, _g[0], rtol=0.0, atol=1e-4):
                        _g[3].append(_idx)
                        break
                else:
                    _adopted_groups.append([_av, _ae, _bdir, [_idx]])
            for _ai, (_av, _ae, _bdir, _owners) in enumerate(_adopted_groups):
                _acol = (
                    _palette[_owners[0] % len(_palette)][0]
                    if len(_owners) == 1
                    else "0.3"
                )
                ax.axvline(_av, color=_acol, lw=1.0, ls=":",
                           zorder=6, alpha=0.9)
                _atxt = f"adopted {_av:.2f}"
                if np.isfinite(_ae):
                    _atxt += f"$\\pm${_ae:.2f}"
                _atxt += " bound" if _bdir else " [target]"
                _pending_top_labels.append(
                    ax.text(
                        _av, 0.97, _atxt,
                        transform=ax.get_xaxis_transform(),
                        rotation=90, va="top", ha="right", fontsize=7,
                        color=_acol,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                  alpha=0.75, edgecolor="none"),
                        zorder=8,
                    )
                )
        else:
            # --- Single-SNR: original behaviour ---
            snr_label = ""
            if snr_limit is not None:
                snr_label = f" (S/N $\\geq$ {snr_limit:.0f})"
                if (
                    snr_gate_factor is not None
                    and np.isfinite(snr_gate_factor)
                    and not np.isclose(float(snr_gate_factor), 1.0)
                ):
                    snr_label += f" cal $\\times${float(snr_gate_factor):.2f}"

            if bracket_steps:
                bm, bc, _ = zip(*[(s[0], s[1], s[2]) for s in bracket_steps])
                bc_percent = np.asarray(bc, float) * 100.0
                bm = np.asarray(bm, float)
                ax.scatter(bm, bc_percent, s=26, color=PLOT_COLORS.get('reference', '#005CAB'), alpha=0.9,
                           edgecolors="none", label=f"Bracket search{snr_label}", zorder=4)
                for i in range(len(bm) - 1):
                    ax.annotate("", xy=(bm[i+1], bc_percent[i+1]),
                                xytext=(bm[i], bc_percent[i]),
                                arrowprops=dict(arrowstyle="->", color=PLOT_COLORS.get('reference', '#005CAB'),
                                                lw=0.7, alpha=0.75))

            if bisect_steps:
                # Same layout as the multi-S/N branch: skip the seeded
                # bracket endpoints (already drawn filled) and break the
                # arrow chain where the calibrated-gate re-solve appended
                # its own mid sequence.
                _n_seed = min(
                    int(bisect_seed_count or 0), len(bisect_steps)
                )
                _corr0 = bisect_corr_start
                if _corr0 is None:
                    _segs = [bisect_steps[_n_seed:]]
                else:
                    _corr0 = min(
                        max(int(_corr0), _n_seed), len(bisect_steps)
                    )
                    _segs = [
                        bisect_steps[_n_seed:_corr0],
                        bisect_steps[_corr0:],
                    ]
                _labeled = False
                for _seg in _segs:
                    if not _seg:
                        continue
                    bm, bc, _ = zip(*[(s[0], s[1], s[2]) for s in _seg])
                    bc_percent = np.asarray(bc, float) * 100.0
                    bm = np.asarray(bm, float)
                    ax.scatter(bm, bc_percent, s=26, facecolors="none",
                               edgecolors=PLOT_COLORS.get('psf', '#4E857B'), linewidths=0.9,
                               label=None if _labeled else f"Bisection{snr_label}",
                               zorder=5)
                    _labeled = True
                    for i in range(len(bm) - 1):
                        ax.annotate("", xy=(bm[i+1], bc_percent[i+1]),
                                    xytext=(bm[i], bc_percent[i]),
                                    arrowprops=dict(arrowstyle="->", color=PLOT_COLORS.get('psf', '#4E857B'),
                                                    lw=0.7, alpha=0.75))

            _adopted_err = (
                float(inject_lmag_err)
                if inject_lmag_err is not None and np.isfinite(inject_lmag_err)
                else np.nan
            )
            _stream_tag = {
                "target": " [target px]",
                "field": " [annulus]",
            }.get(adopted_stream or "", "")
            # The drawn trajectories are the field-annulus stream; their
            # crossing is inject_lmag_field while adopted_mag is the
            # reported depth.  A target-stream bound adoption leaves the
            # two different - the diamond marks the drawn curve's own
            # crossing and the adopted value gets a bound-styled line so
            # the figure never claims a crossing the data did not show.
            try:
                _cross_mag = float(inject_lmag_field)
            except (TypeError, ValueError):
                _cross_mag = np.nan
            if not np.isfinite(_cross_mag):
                _cross_mag = adopted_mag
            try:
                _cross_err = float(inject_lmag_err_field)
            except (TypeError, ValueError):
                _cross_err = np.nan
            if not np.isfinite(_cross_err):
                _cross_err = _adopted_err
            _foreign = (
                np.isfinite(adopted_mag)
                and np.isfinite(_cross_mag)
                and abs(adopted_mag - _cross_mag) > 1e-6
            )
            if np.isfinite(adopted_mag):
                if _foreign:
                    _bound_txt = (
                        " bound" if inject_lmag_target_bounded else ""
                    )
                    _aerr_txt = (
                        f" $\\pm$ {_adopted_err:.2f}"
                        if np.isfinite(_adopted_err) and _adopted_err > 0
                        else ""
                    )
                    ax.axvline(
                        adopted_mag, color="k", lw=0.9, ls=":",
                        label=(
                            f"Adopted limit = {adopted_mag:.2f}"
                            f"{_aerr_txt}{_bound_txt}{snr_label}{_stream_tag}"
                        ),
                        zorder=6,
                    )
                    _cross_lab = (
                        f"m50 = {_cross_mag:.2f}"
                        + (
                            f" $\\pm$ {_cross_err:.2f}"
                            if np.isfinite(_cross_err)
                            else ""
                        )
                        + snr_label
                    )
                    ax.axvline(_cross_mag, color="k", lw=0.6, ls="--",
                               label=_cross_lab, zorder=6)
                else:
                    if np.isfinite(_adopted_err) and _adopted_err > 0:
                        ax.axvspan(
                            adopted_mag - _adopted_err,
                            adopted_mag + _adopted_err,
                            color="0.7", alpha=0.25, zorder=0, lw=0,
                        )
                        _m50_lab = (
                            f"Adopted limit m50 = {adopted_mag:.2f} "
                            f"$\\pm$ {_adopted_err:.2f}{snr_label}{_stream_tag}"
                        )
                    else:
                        _m50_lab = (
                            f"Adopted limit m50 = {adopted_mag:.2f}"
                            f"{snr_label}{_stream_tag}"
                        )
                    ax.axvline(adopted_mag, color="k", lw=0.6, ls="--",
                               label=_m50_lab, zorder=6)
            if np.isfinite(_cross_mag):
                try:
                    ax.scatter([_cross_mag], [float(completeness_target) * 100.0],
                               s=28, marker="D", c="k", edgecolors="white",
                               linewidth=0.4, zorder=7)
                except Exception:
                    pass

        ax.axhline(50, color="0.7", lw=0.5, ls="--", zorder=0)
        ax.text(0.02, 50, "50%", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", color="0.5")

        if completeness_target != 0.5:
            target_percent = completeness_target * 100
            ax.axhline(target_percent, color="0.7", lw=0.5, ls="-.", zorder=0)
            ax.text(0.98, target_percent, f"{int(target_percent)}%",
                    transform=ax.get_yaxis_transform(), va="bottom",
                    ha="right", color="0.5")

        # When every injection site was vetoed upstream, none of the data
        # sources below have entries and the panel would save blank.
        if multi_snr_details is not None and len(multi_snr_details) > 1:
            _drew_data = any(
                d.get("bracket_steps") or d.get("bisect_steps")
                for d in multi_snr_details
            )
        else:
            _drew_data = bool(bracket_steps) or bool(bisect_steps)
        if not _drew_data:
            ax.text(
                0.5,
                0.5,
                "No valid injection sites - no recovery data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="0.45",
            )
            # Keep the empty panel honest: a default 0-1 axis with a bogus
            # apparent-magnitude twin reads as if data were plotted.
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 100.0)
            ax.set_xticks([])
            ax.set_yticks([0, 50, 100])

        ax.set_xlabel("Injected Instrumental Magnitude [mag]", fontsize=9)
        ax.set_ylabel("Recovery fraction [%]", fontsize=9)

        # Apparent-magnitude secondary axis, if a zeropoint is available.
        # The injected instrumental scale is the recovery method's own: for
        # AP recovery through a rescaled diff aperture the reported apparent
        # limit carries the aperture residual (main.py: lim_mag + ZP + resid),
        # so the axis must too -- otherwise the top axis disagrees with the
        # reported value by the residual.
        secax = None
        if _drew_data and selected_zeropoint is not None and np.isfinite(
            float(selected_zeropoint)
        ):
            _ap_rs = (
                _ap_diff_resid(self.input_yaml)
                if recovery_method_upper == "AP"
                else 0.0
            )
            # A non-finite zeropoint (fit failed on this field) would
            # poison the transform and crash the draw with
            # "Axis limits cannot be NaN or Inf".
            _zp = float(selected_zeropoint)
            secax = ax.secondary_xaxis(
                "top",
                functions=(
                    lambda m, zp=_zp, rs=_ap_rs: m + zp + rs,
                    lambda m, zp=_zp, rs=_ap_rs: m - zp - rs,
                ),
            )
            # Dense apparent-mag ticks put a label near the axes centre,
            # where the default 4 pt labelpad leaves it kissing the axis
            # title; extra pad keeps the two readable.
            secax.set_xlabel("Apparent Magnitude [mag]", labelpad=10)
            # The mplstyle mirrors the main axis's major and minor ticks
            # onto the top spine; with a secondary axis present those
            # unlabeled instrumental ticks interleave with the apparent
            # ones as a second, mismatched major set.  The secondary
            # axis owns the top spine now.
            ax.tick_params(axis="x", which="both", top=False)
            # The monotonic transform already sets the direction;
            # secax.invert_xaxis() would double-invert it.

        if multi_snr_details is not None and len(multi_snr_details) > 1:
            # Compact proxy legend below the axes: one column of threshold
            # colours plus generic role entries.  Per-threshold m50 values
            # are annotated on the vlines instead of occupying legend rows.
            from matplotlib.lines import Line2D

            _handles = []
            for idx, detail in enumerate(multi_snr_details):
                d_snr = detail.get("snr_limit")
                c_brk, _ = _palette[idx % len(_palette)]
                mk = _markers[idx % len(_markers)]
                _handles.append(
                    Line2D(
                        [0], [0], marker=mk, color="none",
                        markerfacecolor=c_brk, markeredgecolor="none",
                        markersize=6,
                        label=(
                            f"S/N $\\geq$ {d_snr:.0f}"
                            if d_snr is not None
                            else f"#{idx+1}"
                        ),
                    )
                )
            _role_handles = [
                Line2D([0], [0], marker="o", color="none",
                       markerfacecolor="0.35", markeredgecolor="none",
                       markersize=6, label="Bracket"),
                Line2D([0], [0], marker="o", color="none",
                       markerfacecolor="none", markeredgecolor="0.35",
                       markeredgewidth=0.9, markersize=6, label="Bisection"),
                Line2D([0], [0], color="0.35", lw=0.8, ls="--",
                       label="m50"),
            ]
            if _foreign_adopted:
                _role_handles.append(
                    Line2D([0], [0], color="0.35", lw=0.9, ls=":",
                           label="Adopted bound")
                )
            # Two stacked legends: a threshold row whose width tracks the
            # number of S/N cuts, and a fixed 3-column role row below.
            # The old single-legend interleave produced ragged columns for
            # 2-3 thresholds.
            _leg_thr = ax.legend(
                handles=_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.19),
                fontsize=8, frameon=False,
                ncol=min(4, max(1, len(_handles))),
                handlelength=1.5, columnspacing=1.0,
            )
            ax.add_artist(_leg_thr)
            ax.legend(
                handles=_role_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.28),
                fontsize=8, frameon=False,
                ncol=min(4, max(3, len(_role_handles))),
                handlelength=1.5, columnspacing=1.0,
            )
        else:
            # Single-threshold legend below the axes: the inside-axes
            # position collided with the recovery-fraction bars.
            _hh, _ll = ax.get_legend_handles_labels()
            if _ll:
                _role = {"Bracket": 0, "Bisection": 1, "m50": 2, "Adopted": 2}
                _order = sorted(
                    range(len(_ll)),
                    key=lambda i: _role.get(_ll[i].split(" ")[0], 3),
                )
                ax.legend(
                    [_hh[i] for i in _order], [_ll[i] for i in _order],
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.19),
                    fontsize=8, frameon=False,
                    ncol=min(3, len(_ll)),
                    handlelength=1.5, columnspacing=1.0,
                )
        
        safe_tight_layout(fig, pad=0.8, h_pad=0.6, w_pad=0.6)

        # Cascade on-line labels that overlap after layout: coincident or
        # near-coincident vlines would otherwise print their rotated labels
        # on top of each other.  Shifting downward stays inside the axes so
        # the saved bounding box does not grow.
        if _pending_top_labels:
            fig.canvas.draw()
            _ren = fig.canvas.get_renderer()
            _ax_h = max(ax.get_window_extent(renderer=_ren).height, 1.0)
            _claimed = []
            for _t in _pending_top_labels:
                _bb = _t.get_window_extent(renderer=_ren)
                _dy = 0.0
                for _c in _claimed:
                    if _bb.x0 - 2.0 < _c.x1 and _c.x0 - 2.0 < _bb.x1:
                        _dy = max(_dy, _bb.y1 - _c.y0 + 4.0)
                if _dy > 0.0:
                    # Clamp so the label's bottom edge stays inside the axes
                    # even when the vertical slots are exhausted.
                    _old_top = _t.get_position()[1]
                    _top_min = 0.02 + _bb.height / _ax_h
                    _new_top = max(_top_min, _old_top - _dy / _ax_h)
                    _t.set_y(_new_top)
                    _bb = _bb.translated(0.0, -(_old_top - _new_top) * _ax_h)
                _claimed.append(_bb)

        save_loc_png = os.path.join(
            write_dir, f"Completeness_{base}{get_plot_ext(getattr(self, 'input_yaml', None))}"
        )
        autophot_sci_axes(fig)
        fig.savefig(save_loc_png, dpi=150, bbox_inches="tight", facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))
        plt.close(fig)

        # ---- Plot injection recovery vs magnitude (apparent vs instrumental) ----
        if bracket_steps or bisect_steps:
            plot_injection_recovery = (self.input_yaml.get("limiting_magnitude") or {}).get("plot_injection_recovery", False)
            if plot_injection_recovery:
                self._plot_injection_recovery(
                    bracket_steps,
                    bisect_steps,
                    inject_lmag,
                    zeropoint,
                    selected_zeropoint,
                    write_dir,
                    base,
                    position,
                    counts_ref=counts_ref,
                    exposure_time=exposure_time,
                    recovery_method=recovery_method,
                    completeness_target=completeness_target,
                )

    def _plot_injection_recovery(
        self,
        bracket_steps,
        bisect_steps,
        inject_lmag,
        zeropoint,
        selected_zeropoint,
        write_dir,
        base,
        position,
        counts_ref=None,
        exposure_time=None,
        recovery_method=None,
        completeness_target=0.5,
    ) -> None:
        """
        Plot injected vs recovered apparent magnitude.

        Points classified as detected (recovery fraction >=
        completeness_target) are drawn as recovered-vs-injected magnitudes;
        magnitudes that fail the recovery target are drawn as 'x' markers
        on the 1:1 line with a downward limit arrow, since a median
        recovered flux cannot distinguish a failed trial.  Catalog sources
        are overplotted for comparison.
        """
        import matplotlib.pyplot as plt
        from ..core.plotting_utils import get_color, get_marker_size, get_alpha, get_line_width, get_okabe_color

        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

        all_steps = list(bracket_steps) + list(bisect_steps)
        if not all_steps:
            logger.warning("No injection steps to plot")
            return

        inst_mags = np.array([step[0] for step in all_steps])
        det_rates = np.array([step[1] for step in all_steps])
        recovered_fluxes = np.array([step[2] for step in all_steps])
        # Extract flux errors if available (step[3] when present; tolerate
        # mixed-arity step tuples so a missing field cannot crash the plot).
        recovered_flux_errs = np.array(
            [float(step[3]) if len(step) > 3 else np.nan for step in all_steps],
            dtype=float,
        )

        
        # Apparent mags need a zeropoint; without one, plot instrumental
        # magnitudes (zeropoint = 0) rather than crashing.
        try:
            zp_eff = float(selected_zeropoint)
        except (TypeError, ValueError):
            zp_eff = np.nan
        if not np.isfinite(zp_eff):
            zp_eff = 0.0
            logger.info("No zeropoint available; injection-recovery plot uses instrumental magnitudes.")
        recovery_method_upper = (
            str(recovery_method).strip().upper()
            if recovery_method is not None
            else "AP"
        )
        # AP recovery measures through the rescaled diff aperture; the
        # residual puts the recovered inst scale back on the ZP_AP scale.
        # Both axes must carry it: the injected magnitudes are on the
        # rescaled scale (that is what the trials inject), so the
        # injected->apparent conversion needs the same residual the
        # recovered side and the reported limit carry
        # (main.py: lim_mag + ZP + resid).  Without it the 1:1 locus is
        # offset by the residual for AP on a rescaled diff aperture.
        _rec_resid = (
            _ap_diff_resid(self.input_yaml)
            if recovery_method_upper == "AP"
            else 0.0
        )
        injected_apparent = inst_mags + zp_eff + _rec_resid
        # TODO: Add zeropoint error propagation when zeropoint error is available

        # Convert recovered flux to instrumental magnitude, then to apparent
        # The recovered flux units depend on recovery_method:
        # - AP method: flux_AP is already e-/s (divided by exposure_time in Aperture.measure()).
        # - PSF/EMCEE methods: flux_hat is the PSF flux parameter (dimensionless scaling factor)
        #   To convert to physical flux rate: flux_e_per_s = flux_hat * counts_ref / exposure_time
        
        if recovery_method_upper == "AP":
            # flux_AP is already e-/s; non-positive flux -> NaN, matching
            # functions.mag.
            recovered_fluxes_safe = np.asarray(recovered_fluxes, float).copy()
            recovered_fluxes_safe[recovered_fluxes_safe <= 0] = np.nan
            recovered_inst = -2.5 * np.log10(recovered_fluxes_safe)
            if recovered_flux_errs is not None:
                recovered_flux_errs_safe = np.maximum(np.asarray(recovered_flux_errs, float), 1e-30)
                recovered_inst_err = (2.5 / np.log(10)) * (recovered_flux_errs_safe / recovered_fluxes_safe)
            else:
                recovered_inst_err = np.full_like(recovered_inst, np.nan)
        else:
            # PSF/EMCEE: flux_hat is a dimensionless PSF amplitude;
            # flux_e_per_s = flux_hat * counts_ref / exposure_time.
            if counts_ref is not None and exposure_time is not None and counts_ref > 0 and exposure_time > 0:
                recovered_flux_e_per_s = recovered_fluxes * counts_ref / exposure_time
                recovered_flux_e_per_s_safe = np.asarray(recovered_flux_e_per_s, float).copy()
                recovered_flux_e_per_s_safe[recovered_flux_e_per_s_safe <= 0] = np.nan
                recovered_inst = -2.5 * np.log10(recovered_flux_e_per_s_safe)
                if recovered_flux_errs is not None:
                    # delta(F*counts_ref/t) = deltaF * counts_ref/t
                    recovered_flux_e_per_s_err = recovered_flux_errs * counts_ref / exposure_time
                    recovered_flux_e_per_s_err_safe = np.maximum(np.asarray(recovered_flux_e_per_s_err, float), 1e-30)
                    recovered_inst_err = (2.5 / np.log(10)) * (recovered_flux_e_per_s_err_safe / recovered_flux_e_per_s_safe)
                else:
                    recovered_inst_err = np.full_like(recovered_inst, np.nan)
            else:
                # Fallback: treat as raw integrated e- divided by exposure_time.
                if exposure_time is not None and exposure_time > 0:
                    recovered_flux_e_per_s = recovered_fluxes / exposure_time
                    recovered_flux_e_per_s_safe = np.asarray(recovered_flux_e_per_s, float).copy()
                    recovered_flux_e_per_s_safe[recovered_flux_e_per_s_safe <= 0] = np.nan
                    recovered_inst = -2.5 * np.log10(recovered_flux_e_per_s_safe)
                    if recovered_flux_errs is not None:
                        recovered_flux_e_per_s_err = recovered_flux_errs / exposure_time
                        recovered_flux_e_per_s_err_safe = np.maximum(np.asarray(recovered_flux_e_per_s_err, float), 1e-30)
                        recovered_inst_err = (2.5 / np.log(10)) * (recovered_flux_e_per_s_err_safe / recovered_flux_e_per_s_safe)
                    else:
                        recovered_inst_err = np.full_like(recovered_inst, np.nan)
                else:
                    recovered_fluxes_safe = np.asarray(recovered_fluxes, float).copy()
                    recovered_fluxes_safe[recovered_fluxes_safe <= 0] = np.nan
                    recovered_inst = -2.5 * np.log10(recovered_fluxes_safe)
                    recovered_inst_err = np.full_like(recovered_inst, np.nan)
        
        logger.info("Debug: recovered_inst sample: %s", recovered_inst[:3])
        recovered_apparent = recovered_inst + zp_eff + _rec_resid
        # Apparent error omits the (unknown) zeropoint error term for now.
        if recovered_inst_err is not None:
            recovered_apparent_err = np.sqrt(recovered_inst_err**2)  # TODO: add zeropoint error when available
        else:
            recovered_apparent_err = np.full_like(recovered_apparent, np.nan)

        # Separate detected vs non-detected magnitudes against the actual
        # completeness target (previously hardcoded to 0.5).
        detected_mask = det_rates >= float(completeness_target)
        detected_injected = injected_apparent[detected_mask]
        detected_recovered = recovered_apparent[detected_mask]
        detected_recovered_err = recovered_apparent_err[detected_mask]
        nondet_injected = injected_apparent[~detected_mask]

        catalog = getattr(self, 'catalog', None)
        transient_apparent = None
        zeropoint_apparent = None
        if catalog is not None and len(catalog) > 0:
            use_filter = self.input_yaml.get("imageFilter")
            if use_filter and use_filter in catalog.columns and "flux_AP" in catalog.columns:
                catalog_flux = catalog["flux_AP"].values
                catalog_apparent = catalog[use_filter].values
                valid_mask = np.isfinite(catalog_flux) & np.isfinite(catalog_apparent)
                catalog_flux = catalog_flux[valid_mask]
                catalog_apparent = catalog_apparent[valid_mask]

                # Locate the transient in the catalog by position.
                if position is not None and "x_pix" in catalog.columns and "y_pix" in catalog.columns:
                    tx, ty = position
                    catalog_x = catalog["x_pix"].values
                    catalog_y = catalog["y_pix"].values
                    distances = np.sqrt((catalog_x - tx)**2 + (catalog_y - ty)**2)
                    target_idx = np.argmin(distances)
                    if distances[target_idx] < 5.0:  # 5 px match tolerance
                        transient_apparent = catalog_apparent[target_idx]

                # Calibration sources = catalog rows that passed the quality cuts.
                zeropoint_apparent = catalog_apparent.copy()
            else:
                catalog_apparent = None
                zeropoint_apparent = None
        else:
            catalog_apparent = None
            zeropoint_apparent = None

        try:
            apply_autophot_mplstyle()
        except Exception:
            pass

        plt.ioff()
        fig, ax = plt.subplots(figsize=set_size(340, 1))

        if zeropoint_apparent is not None and len(zeropoint_apparent) > 0:
            ax.scatter(
                zeropoint_apparent,
                zeropoint_apparent,
                s=get_marker_size('medium') ** 2,
                c=get_okabe_color('green'),
                alpha=get_alpha('medium'),
                marker='s',
                edgecolors='none',
                label=f"Zeropoint sources [{len(zeropoint_apparent)}]",
                zorder=5,
            )

        if transient_apparent is not None and np.isfinite(transient_apparent):
            ax.scatter(
                transient_apparent,
                transient_apparent,
                s=get_marker_size('medium') ** 2,
                c=get_okabe_color('vermilion'),
                alpha=get_alpha('dark'),
                marker='*',
                edgecolors='black',
                linewidth=0.5,
                label=f"Transient [{transient_apparent:.2f}]",
                zorder=25,
            )

        if len(detected_injected) > 0:
            ax.errorbar(
                detected_injected,
                detected_recovered,
                yerr=detected_recovered_err,
                fmt='o',
                ms=get_marker_size('medium'),
                color=get_okabe_color('blue'),
                ecolor='lightgrey',
                alpha=get_alpha('dark'),
                capsize=get_marker_size('medium') / 4,
                elinewidth=0.5,
                markeredgecolor='black',
                markeredgewidth=0.5,
                label=f"Detected injected [{len(detected_injected)} mags]",
                zorder=10,
            )

        if len(nondet_injected) > 0:
            # A magnitude that fails the recovery target is not a measured
            # recovered flux: the gate is S/N-based, so the per-magnitude
            # median still sits on the 1:1 line and cannot "flatten out".
            # Draw an 'x' on the diagonal plus a short limit arrow toward
            # fainter recovered mags - the honest encoding of a bound.
            ax.scatter(
                nondet_injected,
                nondet_injected,
                s=get_marker_size('medium') ** 2,
                c=get_okabe_color('red'),
                alpha=get_alpha('medium'),
                marker='x',
                linewidth=1.0,
                label=f"Non-detected injected [{len(nondet_injected)} mags]",
                zorder=8,
            )
            for _m in nondet_injected:
                ax.annotate(
                    "",
                    xy=(_m, _m + 0.35),
                    xytext=(_m, _m),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=get_okabe_color('red'),
                        lw=0.6,
                        alpha=0.7,
                    ),
                    zorder=8,
                )

        # 1:1 locus = perfect recovery.
        if len(injected_apparent) > 0:
            mag_range = np.linspace(np.min(injected_apparent), np.max(injected_apparent), 100)
            ax.plot(
                mag_range,
                mag_range,
                color=get_color('fit'),
                linestyle="--",
                lw=0.5,
                zorder=15,
                label="Expected (1:1)",
            )

        if np.isfinite(inject_lmag):
            limit_apparent = inject_lmag + zp_eff + _rec_resid
            ax.axvline(
                x=limit_apparent,
                color=get_okabe_color('red'),
                linestyle="-.",
                lw=0.5,
                zorder=20,
            )
            ax.text(
                limit_apparent,
                0.97,
                f"Limiting\n{limit_apparent:.2f}",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va='top',
                ha='right',
                fontsize=7,
                color=get_okabe_color('red'),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'),
            )

        # Transient line uses the same colour as the transient marker.
        if transient_apparent is not None and np.isfinite(transient_apparent):
            ax.axvline(
                x=transient_apparent,
                color=get_okabe_color('vermilion'),
                linestyle="-",
                lw=0.5,
                zorder=20,
            )
            # Staggered height vs the limiting-magnitude label: when the
            # transient mag sits near the limit (the common marginal case)
            # two labels at the same height overlap exactly.
            ax.text(
                transient_apparent,
                0.68,
                f"Transient\n{transient_apparent:.2f}",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va='top',
                ha='right',
                fontsize=7,
                color=get_okabe_color('vermilion'),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'),
            )

        ax.set_xlabel("Injected Apparent Magnitude [mag]", fontsize=9)
        ax.set_ylabel("Recovered Apparent Magnitude [mag]", fontsize=9)
        # Match the completeness panel's convention: fainter magnitudes go
        # right on x; the recovered axis stays inverted (brighter at top).
        ax.invert_yaxis()

        # Set axis limits based on data range (NaN-tolerant: recovered mags are
        # NaN for non-detections, which would otherwise poison the limits).
        all_mags = np.concatenate([injected_apparent, recovered_apparent])
        finite_mags = all_mags[np.isfinite(all_mags)]
        if finite_mags.size > 0:
            mag_min = np.min(finite_mags)
            mag_max = np.max(finite_mags)
            margin = 0.5
            ax.set_xlim(mag_min - margin, mag_max + margin)
            ax.set_ylim(mag_max + margin, mag_min - margin)
        # Deterministic legend order (artist order interleaves scatter and
        # errorbar containers unpredictably): injected populations first,
        # then calibrators, then the reference locus.
        _hh, _ll = ax.get_legend_handles_labels()
        _role = {"Detected": 0, "Non-detected": 1, "Zeropoint": 2,
                 "Transient": 3, "Expected": 4}
        _order = sorted(
            range(len(_ll)),
            key=lambda i: _role.get(_ll[i].split(" ")[0], 5),
        )
        ax.legend(
            [_hh[i] for i in _order], [_ll[i] for i in _order],
            loc="lower center", bbox_to_anchor=(0.5, 1.0),
            frameon=False, ncol=2, fontsize=8,
        )
        ax.grid(True, linestyle="--", alpha=0.5, zorder=0, lw=0.5)

        safe_tight_layout(fig)
        save_path = os.path.join(
            write_dir, f"Injection_Recovery_{base}{get_plot_ext(getattr(self, 'input_yaml', None))}"
        )
        autophot_sci_axes(fig)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))
        plt.close(fig)

        logger.debug("Saved injection recovery plot to %s", save_path)

    # -----------------------------------------------------------------------
    # Combined completeness plot for multi-S/N thresholds
    # -----------------------------------------------------------------------

    def _plot_completeness_combined(self, all_details: list) -> None:
        """
        Draw a single completeness plot with bracket/bisect trajectories
        from multiple S/N threshold runs overlaid in distinct colors.

        Parameters
        ----------
        all_details : list of dicts returned by get_injected_limit(_return_details=True)
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

        if not all_details:
            return

        # The primary threshold drives the panel; multi_snr_details makes
        # _plot_completeness draw every threshold's trajectory on it.
        primary = all_details[0]
        self._plot_completeness(
            primary.get("bracket_steps", []),
            primary.get("bisect_steps", []),
            primary.get("inject_lmag", np.nan),
            primary.get("completeness_target", 0.5),
            primary.get("zeropoint"),
            primary.get("recovery_method"),
            position=primary.get("position"),
            counts_ref=primary.get("counts_ref"),
            exposure_time=primary.get("exposure_time"),
            image_zeropoint=primary.get("image_zeropoint"),
            snr_limit=primary.get("snr_limit"),
            multi_snr_details=all_details,
            inject_lmag_err=primary.get("inject_lmag_err"),
            adopted_stream=(
                "target"
                if np.isfinite(primary.get("inject_lmag_field"))
                and primary.get("inject_lmag_field")
                != primary.get("inject_lmag")
                else None
            ),
            bisect_seed_count=primary.get("bisect_seed_count"),
            bisect_corr_start=primary.get("bisect_corr_start"),
            inject_lmag_field=primary.get("inject_lmag_field"),
            inject_lmag_err_field=primary.get("inject_lmag_err_field"),
            inject_lmag_target_bounded=primary.get("inject_lmag_target_bounded"),
        )
        logger.debug("Combined completeness plot saved for %d threshold(s).", len(all_details))

    # -----------------------------------------------------------------------
    # Multi-S/N injection limiting magnitude
    # -----------------------------------------------------------------------

    def get_injected_limits_multi_snr(
        self,
        full_image: np.ndarray,
        position,
        epsf_model=None,
        initialGuess: float = -5.0,
        snr_thresholds: list = None,
        detection_cutoff: float | None = None,
        plot: bool = True,
        background_rms: np.ndarray = None,
        subtraction_ready: bool = False,
        zeropoint: float = None,
        n_jobs: int = None,
        image_zeropoint: dict = None,
        avoid_positions=None,
        fitted_position=None,
        mask=None,
        target_is_nondetection=None,
        target_flux=None,
        target_flux_err=None,
        target_snr=None,
        mf_map=None,
        mf_map_kernel=None,
        mf_map_resel_area: float = 1.0,
        mf_map_edge: int = 0,
        mf_map_factor=None,
        mf_map_mask=None,
        mf_map_sigma=None,
    ) -> dict:
        """
        Calculate limiting magnitudes for multiple S/N thresholds using injection/recovery.

        This function runs the injection limiting magnitude analysis for each specified
        S/N threshold and returns structured results with all limits and comparisons.

        Parameters
        ----------
        full_image      : full 2-D science image (pre-subtraction)
        position        : (x, y) target pixel coords used to centre the cutout
        epsf_model      : photutils ePSF model
        initialGuess    : starting instrumental magnitude for the bracket
        snr_thresholds  : list of S/N thresholds (e.g., [3.0, 5.0]). If None, uses config
        detection_cutoff: legacy beta threshold (unused; retained for backwards compatibility)
        plot            : save diagnostic completeness PDF for each S/N threshold
        background_rms  : full-frame RMS map (optional)
        subtraction_ready: unused placeholder
        zeropoint       : adds an apparent-magnitude axis to the plot
        n_jobs          : worker processes; None defaults to 1 (serial)
        avoid_positions : additional full-frame ``(x, y)`` transient positions
                          that injected sources must not overlap
        fitted_position : optional full-frame ``(x, y)`` of the PSF-fitted
                          target position; diagnostic-plot marker only
        mask            : optional full-frame boolean exclusion mask forwarded
                          to ``get_injected_limit`` (True = contaminated pixel)
        target_is_nondetection : optional bool forwarded to
                          ``get_injected_limit``; enables the target-position
                          injection stream for non-detections.
        target_flux     : optional measured flux (e-/s) at the target
                          pixel, forwarded to ``get_injected_limit`` for the
                          total-flux bound on the adopted target depth.
        target_flux_err : optional 1-sigma error on ``target_flux``,
                          forwarded for the total-flux bound's error.
        target_snr      : optional measured S/N at the target pixel,
                          forwarded for the residual-dominated diagnostic.
        mf_map          : optional matched-filter significance map on this
                          image, forwarded to ``get_injected_limit`` so
                          trials exercise the detection gate's map legs.
        mf_map_kernel   : detection template the map was built with,
                          forwarded to ``get_injected_limit``.
        mf_map_resel_area : kernel noise-equivalent area, forwarded to
                          ``get_injected_limit``.
        mf_map_edge     : kernel half-size border margin of the map,
                          forwarded to ``get_injected_limit``.
        mf_map_factor   : optional full-frame astrometric de-weight map,
                          forwarded to ``get_injected_limit``.
        mf_map_sigma    : optional full-frame per-pixel noise map the
                          frame map was built on, forwarded to
                          ``get_injected_limit`` so stamp z shares the
                          frame's noise convention.

        Returns
        -------
        dict - results for each S/N threshold with limiting magnitudes and comparisons
        """
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        
        # Fall back to the configured thresholds.
        if snr_thresholds is None:
            lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
            snr_thresholds = lim_cfg.get("snr_thresholds", [3.0])
        
        # Ensure we have valid thresholds.  Accept a scalar or any sequence;
        # coerce each entry to float so keys and S/N gates are consistent.
        if isinstance(snr_thresholds, (int, float, np.floating, np.integer)):
            snr_thresholds = [snr_thresholds]
        elif isinstance(snr_thresholds, tuple):
            snr_thresholds = list(snr_thresholds)
        if not isinstance(snr_thresholds, list) or not snr_thresholds:
            logger.warning("Invalid snr_thresholds, using default [3.0]")
            snr_thresholds = [3.0]
        try:
            snr_thresholds = [float(s) for s in snr_thresholds]
        except (TypeError, ValueError):
            logger.warning("Non-numeric snr_thresholds %r; using default [3.0]", snr_thresholds)
            snr_thresholds = [3.0]
        
        logger.info("Calculating injection limits for S/N thresholds: %s", snr_thresholds)
        
        results = {}
        # Collect per-threshold details for the combined completeness plot
        all_details = []
        # Reuse the first call's raw trial products for later thresholds:
        # site selection is deterministic for a fixed cutout/config, so
        # priming re-gates the SAME injected realizations under each new
        # S/N threshold instead of drawing fresh sites.  Comparisons
        # between thresholds then reflect the gate difference, not a
        # different Monte-Carlo draw, and repeated photometry is skipped.
        primed_field = None
        primed_target = None
        # The uncertainty calibration factor is a property of the image
        # error model, not of the S/N threshold.  Only the first (primary)
        # run draws fresh trials and can measure it; later primed runs
        # reuse those trials and cannot.  Capture the primary run's
        # calibration, pass it as a preset to every later threshold so all
        # limits share one error convention, and restore it on
        # ``self.last_uncal`` at the end (the last primed run resets it to
        # None, which would otherwise leave main.py without a factor to
        # scale the delivered error columns with).
        _first_uncal = None

        # One limiting magnitude per S/N threshold; individual plots are
        # suppressed because a single combined plot is drawn at the end.
        for snr in snr_thresholds:
            try:
                logger.info("Calculating limiting magnitude for S/N >= %s", snr)
                detail = self.get_injected_limit(
                    full_image=full_image,
                    position=position,
                    epsf_model=epsf_model,
                    initialGuess=initialGuess,
                    detection_limit=snr,
                    detection_cutoff=detection_cutoff,
                    plot=False,
                    background_rms=background_rms,
                    subtraction_ready=subtraction_ready,
                    zeropoint=zeropoint,
                    n_jobs=n_jobs,
                    image_zeropoint=image_zeropoint,
                    _return_details=True,
                    avoid_positions=avoid_positions,
                    fitted_position=fitted_position,
                    mask=mask,
                    target_is_nondetection=target_is_nondetection,
                    primed_trials=primed_field,
                    primed_target=primed_target,
                    preset_uncal=_first_uncal,
                    target_flux=target_flux,
                    target_flux_err=target_flux_err,
                    target_snr=target_snr,
                    mf_map=mf_map,
                    mf_map_kernel=mf_map_kernel,
                    mf_map_resel_area=mf_map_resel_area,
                    mf_map_edge=mf_map_edge,
                    mf_map_factor=mf_map_factor,
                    mf_map_mask=mf_map_mask,
                    mf_map_sigma=mf_map_sigma,
                )
                if primed_field is None:
                    primed_field = detail.get("trial_products") or None
                    primed_target = detail.get("target_trial_products") or None
                if _first_uncal is None:
                    _first_uncal = getattr(self, "last_uncal", None)
                    if _first_uncal is not None:
                        logger.info(
                            "Preserving primary-run uncertainty calibration "
                            "(factor %.3f) for all S/N thresholds.",
                            float(
                                getattr(
                                    _first_uncal.get("result"),
                                    "calibration_factor",
                                    np.nan,
                                )
                            ),
                        )
                limit = detail["inject_lmag"]
                all_details.append(detail)
                # Normalize the key to float so [3, 5] and [3.0, 5.0] produce
                # identical 'snr_3.0'/'snr_5.0' keys for downstream lookups.
                results[f'snr_{float(snr)}'] = {
                    'limiting_mag': limit,
                    'limiting_mag_err': detail.get('inject_lmag_err', np.nan),
                    'snr_threshold': snr,
                    'valid': np.isfinite(limit),
                    'snr_gate_factor': detail.get('snr_gate_factor', np.nan),
                    'limiting_mag_raw': detail.get('inject_lmag_raw', np.nan),
                }
                logger.info("S/N %s limiting magnitude: %.3f", snr, limit)
            except Exception as e:
                logger.error("Failed to calculate S/N %s limiting magnitude: %s", snr, e)
                results[f'snr_{float(snr)}'] = {
                    'limiting_mag': np.nan,
                    'snr_threshold': snr,
                    'valid': False,
                    'error': str(e)
                }
        
        # Add comparison metrics if we have multiple valid results
        valid_results = {k: v for k, v in results.items() if v.get('valid', False)}
        if len(valid_results) >= 2:
            sorted_thresholds = sorted([float(k.split('_')[1]) for k in valid_results.keys()])
            
            comparisons = {}
            for i in range(len(sorted_thresholds) - 1):
                snr_low = sorted_thresholds[i]
                snr_high = sorted_thresholds[i + 1]
                
                mag_low = valid_results[f'snr_{snr_low}']['limiting_mag']
                mag_high = valid_results[f'snr_{snr_high}']['limiting_mag']
                
                if np.isfinite(mag_low) and np.isfinite(mag_high):
                    delta_mag = mag_high - mag_low
                    comparisons[f'snr_{snr_high}_vs_{snr_low}'] = {
                        'delta_mag': delta_mag,
                        'snr_low': snr_low,
                        'snr_high': snr_high,
                        'mag_low': mag_low,
                        'mag_high': mag_high
                    }
            
            results['comparisons'] = comparisons
            logger.info("Generated %s S/N threshold comparisons", len(comparisons))
        
        # Adaptive threshold recommendation
        lim_cfg = self.input_yaml.get("limiting_magnitude") or {}
        if lim_cfg.get("adaptive_snr_selection", False):
            adaptive_threshold = 5.0 if 5.0 in snr_thresholds else max(snr_thresholds)
            results['adaptive_threshold'] = adaptive_threshold
            logger.info("Adaptive S/N threshold recommendation: %s", adaptive_threshold)
        
        if plot and all_details:
            try:
                self._plot_completeness_combined(all_details)
            except Exception as exc:
                logger.warning("Combined completeness plot failed: %s", exc)

        # Restore the primary run's calibration: the last (primed) run
        # resets ``self.last_uncal`` to None or overwrites it with its own
        # sparser sample, and downstream consumers (main.py's output-error
        # scaling) expect the calibration that gates the adopted limit.
        if _first_uncal is not None:
            self.last_uncal = _first_uncal

        return results
