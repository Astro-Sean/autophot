#!/usr/bin/env python3
"""Per-pixel significance products for kernel-convolution subtraction.

Shared machinery for the direct-difference significance map
``D / sqrt(V_D)`` written next to SFFT/HOTPANTS difference images, and
for the astrometric-noise term it shares with the ZOGY score maps and
the matched-filter detection map:

- :func:`_finite_gradient_xy` -- central-difference gradients of a
  NaN-masked image; the image is never zero-filled, non-finite
  derivative components are zeroed per-derivative.
- :func:`_astrometric_variance` -- the coherent
  ``sigma_ast^2 * |grad I|^2`` misregistration variance (the ZOGY 2016
  Sec. III.3 direct-diff analogue), evaluated on the matched reference.
- :func:`_astrometric_noise_axis` -- the shared radial-to-per-axis
  fallback ``max(floor, radial / sqrt(2))``.
- :func:`_load_sfft_matching_kernel` -- realizes the SFFT matching
  kernel from the run's SOLPATH solution FITS (one constant kernel for
  DK=0, or a 4x4 tile-centre approximation for DK>0).
- :func:`_direct_diff_significance` -- the ``D/sqrt(V_D)`` map itself.

Self-contained (numpy + scipy + astropy + logging) so it can be
unit-tested in isolation, like ``subtraction/difference_quality.py``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])


def _finite_gradient_xy(image):
    """Central-difference gradients ``(gx, gy)`` of a NaN-masked image.

    ``np.gradient`` propagates a NaN into the central difference at its
    neighbours; the *derivative* components that go non-finite at mask
    edges are zeroed (those pixels lose the astrometric term, not their
    weight).  The image itself is never zero-filled -- inventing zeros
    inside a masked hole would manufacture artificial gradients at its
    boundary.

    Returns ``(gx, gy)``: the derivatives along axis 1 (x) and axis 0
    (y), matching the ``(sigma_ast_x, sigma_ast_y)`` ordering used
    throughout the pipeline.
    """
    img = np.asarray(image, dtype=np.float64)
    gy, gx = np.gradient(img)
    gx = np.where(np.isfinite(gx), gx, 0.0)
    gy = np.where(np.isfinite(gy), gy, 0.0)
    return gx, gy


def _astrometric_variance(image, sigma_x, sigma_y):
    """Coherent misregistration variance ``sigma_ast^2 * |grad I|^2``.

    A residual registration error displaces the matched reference
    coherently, leaving a dipole ``delta * grad(ref)`` in the difference.
    The per-pixel variance term is therefore
    ``sigma_x^2 * gx^2 + sigma_y^2 * gy^2`` evaluated on the (possibly
    NaN-masked) image.  Non-positive/non-finite sigmas contribute
    nothing; the returned array is zeros when the term is disabled.
    """
    try:
        _sx = float(sigma_x)
        _sy = float(sigma_y)
    except (TypeError, ValueError):
        _sx = _sy = 0.0
    if not np.isfinite(_sx):
        _sx = 0.0
    if not np.isfinite(_sy):
        _sy = 0.0
    out = np.zeros(np.shape(image), dtype=np.float64)
    if _sx <= 0 and _sy <= 0:
        return out
    gx, gy = _finite_gradient_xy(image)
    if _sx > 0:
        out = out + _sx * _sx * gx * gx
    if _sy > 0:
        out = out + _sy * _sy * gy * gy
    return out


def _astrometric_noise_axis(radial_rms, floor=0.02, enabled=True):
    """Per-axis astrometric-noise sigma (px) from a *radial* RMS.

    ``axis = max(floor, radial / sqrt(2))``: a radial 2-D alignment RMS
    (the ALIGRMS card) spreads its variance over two axes, so the
    per-axis term for the coherent gradient variance is radial/sqrt(2),
    floored at the irreducible scintillation floor.  A missing or
    non-finite radial measures 0 (i.e. the floor); an explicitly zero
    floor is honoured; ``enabled=False`` disables the term entirely
    (returns 0).
    """
    if not enabled:
        return 0.0
    try:
        _fl = float(floor)
    except (TypeError, ValueError):
        _fl = 0.02
    if not np.isfinite(_fl) or _fl < 0:
        _fl = 0.02
    try:
        _r = float(radial_rms)
    except (TypeError, ValueError):
        _r = 0.0
    if not np.isfinite(_r) or _r < 0:
        _r = 0.0
    return max(_fl, _r / np.sqrt(2.0))


def _convolve_variance(v, kernel_spec):
    """Convolve a source-variance map with the squared matching kernel.

    ``kernel_spec`` is either a 2-D kernel (one convolution, no
    renormalisation) or a list of ``(y0, y1, x0, x1, kernel)`` tiles
    covering the image -- the numerical approximation for a spatially
    varying (DK>0) SFFT solve, where each tile is convolved with its own
    centre-realized kernel over a halo-padded slice and cropped back to
    the tile.  Negative FFT-ringing residuals are clipped to zero.
    """
    v = np.asarray(v, dtype=np.float64)
    if isinstance(kernel_spec, np.ndarray):
        k = kernel_spec
        return np.maximum(fftconvolve(v, k * k, mode="same"), 0.0)
    out = np.zeros_like(v)
    for (y0, y1, x0, x1, k) in kernel_spec:
        hy = (k.shape[0] - 1) // 2
        hx = (k.shape[1] - 1) // 2
        ys0 = max(0, y0 - hy)
        ys1 = min(v.shape[0], y1 + hy)
        xs0 = max(0, x0 - hx)
        xs1 = min(v.shape[1], x1 + hx)
        sub = fftconvolve(v[ys0:ys1, xs0:xs1], k * k, mode="same")
        out[y0:y1, x0:x1] = np.maximum(
            sub[y0 - ys0 : y1 - ys0, x0 - xs0 : x1 - xs0], 0.0
        )
    return out


def _load_sfft_matching_kernel(solpath, shape, flux_scale=None):
    """Realize the SFFT matching kernel from the run's solution FITS.

    Parameters
    ----------
    solpath : str or None
        Path to ``SFFT_Solution.fits`` (the diff header's SOLPATH card).
    shape : (ny, nx)
        Pixel grid the kernel must apply to.  The solution's N0/N1 are
        checked against nx/ny (SFFT's transposed convention).
    flux_scale : float or None
        The realised convolved-side scale (FSCAL_CONV).  For a constant
        (DK=0) kernel it is folded in as ``K *= flux_scale / K.sum()`` so
        a photometrically repaired REF product stays consistent with the
        scale the delivered difference was written at.

    Returns
    -------
    ``(spec, label)`` where ``spec`` is a 2-D kernel array (DK=0) or a
    list of ``(y0, y1, x0, x1, kernel)`` tiles (DK>0, a 4x4 tile-centre
    numerical approximation -- the kernel is only realized at each tile
    centre).  ``(None, reason)`` on any failure; the caller then falls
    back to the empirical variance model.
    """
    try:
        ny, nx = int(shape[0]), int(shape[1])
    except (TypeError, IndexError, ValueError):
        return None, "bad image shape"
    if not solpath or not os.path.isfile(str(solpath)):
        return None, "no SOLPATH solution file"
    try:
        _sh = fits.getheader(str(solpath))
        _n0 = int(_sh.get("N0", 0) or 0)
        _n1 = int(_sh.get("N1", 0) or 0)
        _dk = int(_sh.get("DK", 0) or 0)
        _l0 = int(_sh.get("L0", 0) or 0)
        _l1 = int(_sh.get("L1", 0) or 0)
    except Exception as exc:
        logger.debug("SFFT solution header unreadable: %s", exc)
        return None, f"solution header unreadable ({exc})"
    # SFFT transposes images on load (fits.getdata().T), so its internal
    # N0 counts columns (nx) and N1 rows (ny).
    if _n0 != nx or _n1 != ny:
        return None, f"solution grid N0={_n0}/N1={_n1} != image nx={nx}/ny={ny}"
    if _l0 <= 0 or _l1 <= 0 or _l0 % 2 == 0 or _l1 % 2 == 0:
        return None, f"kernel size L0={_l0} L1={_l1} is not positive-odd"
    if _dk < 0:
        return None, f"invalid kernel spatial order DK={_dk}"
    # The optional dependency is only needed once the solution header
    # itself has been validated, so grid checks stay exercisable without
    # sfft installed.
    try:
        from sfft.utils.SFFTSolutionReader import Realize_MatchingKernel
    except Exception as exc:  # sfft is an optional dependency
        logger.debug("SFFT solution reader unavailable: %s", exc)
        return None, f"SFFT solution reader unavailable ({exc})"

    def _kernels_at(xy_f1):
        """Kernels at a batch of 1-based Fortran XYs (X=column, Y=row)."""
        stack = np.asarray(
            Realize_MatchingKernel(
                np.asarray(xy_f1, dtype=np.float64)
            ).FromFITS(str(solpath)),
            dtype=float,
        )
        if stack.ndim == 2:
            stack = stack[None, :, :]
        out = []
        for entry in stack:
            # Each kernel is stored transposed (X, Y) = (col, row) with
            # shape (L0, L1); transpose back to numpy (row, col) = (L1, L0)
            # for fftconvolve on untransposed data.  No squeeze: a 1x1
            # kernel must survive intact.
            k = entry.T
            if k.shape != (_l1, _l0):
                raise ValueError(
                    f"realized kernel shape {k.shape} != ({_l1}, {_l0})"
                )
            if not np.isfinite(k).all():
                raise ValueError("realized kernel has non-finite entries")
            ks = float(k.sum())
            if ks <= 0:
                raise ValueError("realized kernel has non-positive sum")
            out.append(k)
        return out

    try:
        if _dk == 0:
            kern = _kernels_at([[(nx + 1.0) / 2.0, (ny + 1.0) / 2.0]])[0]
            try:
                _fs = float(flux_scale) if flux_scale is not None else np.nan
            except (TypeError, ValueError):
                _fs = np.nan
            if np.isfinite(_fs) and _fs > 0:
                kern = kern * (_fs / float(kern.sum()))
            return kern, "kernel"
        # DK>0: the kernel varies over the frame.  Approximate it on a
        # 4x4 grid of tile-centre realizations (1-based Fortran XY);
        # _convolve_variance applies each tile kernel locally.
        _nt = 4
        bounds = []
        xy = []
        for j in range(_nt):
            y0 = j * ny // _nt
            y1 = (j + 1) * ny // _nt if j < _nt - 1 else ny
            for i in range(_nt):
                x0 = i * nx // _nt
                x1 = (i + 1) * nx // _nt if i < _nt - 1 else nx
                bounds.append((y0, y1, x0, x1))
                xy.append([(x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0])
        kerns = _kernels_at(xy)
        tiles = [b + (k,) for b, k in zip(bounds, kerns)]
        return tiles, "kernel-tiles"
    except Exception as exc:
        logger.debug("SFFT kernel realization failed: %s", exc)
        return None, f"kernel realization failed ({exc})"


def _direct_diff_significance(
    diff,
    sci,
    tpl,
    sci_sigma,
    tpl_sigma,
    gain_sci,
    gain_tpl,
    convd_side="REF",
    sigma_ast_x=0.0,
    sigma_ast_y=0.0,
    flux_scale=None,
    invalid_mask=None,
    *,
    backend="sfft",
    kernel=None,
    reference_out=None,
):
    """Per-pixel significance D/sqrt(V_D) of a direct difference image.

    The kernel-convolution backends deliver a plain subtraction: SFFT
    writes science units for CONVD=REF and reference units for CONVD=SCI
    (the static side); HOTPANTS (-n i) always writes science units.  The
    matching significance statistic is the unfiltered difference over
    its propagated per-pixel variance:

        V_D = sigma_diff^2 + source-Poisson terms
              + sigma_ast^2 * |grad R_matched|^2

    - sigma_diff is the *measured* blank-sky diff noise (IQR-estimated on
      valid pixels).  Measuring it folds the matching kernel's net noise
      amplification -- L2 gain plus resampling correlation a
      first-principles model cannot see -- into a single scalar floor;
      it does not recover the covariance.
    - The convolved side's source-Poisson term is propagated through the
      squared matching kernel when the realised SFFT kernel is supplied
      (``kernel``; a 2-D array for DK=0 or a tile list for DK>0).
      Otherwise an empirical factor ``(sigma_diff^2 - sigma_static^2) /
      sigma_convolved^2`` recovered from that same blank-sky budget
      rescales the term; a non-positive/invalid budget falls back to the
      convolved-side scale ``f^2`` (SFFT, or the REF direction) or 1.0
      (HOTPANTS SCI) and is labelled ``empirical-fallback`` -- an
      approximate model, not an exact propagation.
    - ``flux_scale`` is the SFFT convolved-side multiplier (FSCAL_CONV)
      or the HOTPANTS template->science scale.  A non-positive/non-finite
      value falls back to 1.0 and is flagged ``flux_scale_assumed`` in
      ``reference_out`` on the HOTPANTS SCI branch.
    - The astrometric term (ZOGY 2016 Eqs. 30-33, direct-diff analogue)
      uses the gradient of the matched reference (``s - diff`` on the
      CONVD=REF branch, which cancels the science transient exactly; the
      flux-scaled template on the CONVD=SCI branch).  Same convention as
      the mf_map detection gate.

    Correct per-pixel significance but NOT a matched-filter statistic;
    multi-pixel aperture errors need the covariance.

    Parameters
    ----------
    diff, sci, tpl : (ny, nx) arrays
        Delivered difference image and the science/aligned-template
        inputs, in their respective native flux units on the shared
        pixel grid.
    sci_sigma, tpl_sigma : float
        Scalar background noise RMS of each input (finite, >= 0).
    gain_sci, gain_tpl : float
        Detector gains in e-/ADU (positive, finite).
    convd_side : "REF" or "SCI"
        Which input the backend convolved (diff header CONVD card).
    sigma_ast_x, sigma_ast_y : float
        Per-axis residual registration error in pixels.
    flux_scale : float or None
        Convolved-side flux multiplier (see above).
    invalid_mask : bool array or None
        Additional pixels to exclude (must match the image shape).
    backend : str, keyword-only
        "sfft" or "hotpants"; selects the flux-scale convention and the
        empirical-fallback factor.
    kernel : 2-D array, tile list, or None, keyword-only
        Realised matching kernel(s) from
        :func:`_load_sfft_matching_kernel`; None selects the empirical
        propagated-variance model.
    reference_out : dict or None, keyword-only
        When given, populated with ``image`` (the matched reference,
        NaN where invalid), ``variance`` (the propagated per-pixel
        variance map ``V_D``, NaN where invalid), ``model`` (the
        propagated-variance model label: "kernel", "kernel-tiles",
        "empirical" or "empirical-fallback"), ``flux_scale`` (the scale
        used), and ``flux_scale_assumed`` when the scale defaulted to
        unity.

    Returns
    -------
    (scorr, sigma_diff) : NaN outside ``valid`` and wherever the
    variance is degenerate.

    Raises
    ------
    ValueError
        On shape mismatch, invalid gains/sigmas, or a degenerate sky
        (non-positive measured diff noise).
    """
    diff = np.asarray(diff, dtype=np.float64)
    sci = np.asarray(sci, dtype=np.float64)
    tpl = np.asarray(tpl, dtype=np.float64)
    if sci.shape != diff.shape or tpl.shape != diff.shape:
        raise ValueError(
            "science/template shape mismatch vs diff: "
            f"diff{diff.shape} sci{sci.shape} tpl{tpl.shape}"
        )
    try:
        _gs = float(gain_sci)
        _gt = float(gain_tpl)
    except (TypeError, ValueError) as exc:
        raise ValueError("gains must be positive and finite") from exc
    if not (np.isfinite(_gs) and _gs > 0 and np.isfinite(_gt) and _gt > 0):
        raise ValueError(
            f"gains must be positive and finite (gain_sci={gain_sci}, "
            f"gain_tpl={gain_tpl})"
        )
    try:
        _ss = float(sci_sigma)
        _st = float(tpl_sigma)
    except (TypeError, ValueError) as exc:
        raise ValueError("noise sigmas must be finite") from exc
    if not (np.isfinite(_ss) and np.isfinite(_st)) or _ss < 0 or _st < 0:
        raise ValueError(
            f"noise sigmas must be finite and non-negative "
            f"(sci_sigma={sci_sigma}, tpl_sigma={tpl_sigma})"
        )
    _backend = str(backend or "sfft").strip().lower()
    _side = "SCI" if str(convd_side).strip().upper() == "SCI" else "REF"

    valid = np.isfinite(diff) & np.isfinite(sci) & np.isfinite(tpl)
    if invalid_mask is not None:
        _inv = np.asarray(invalid_mask, dtype=bool)
        if _inv.shape != diff.shape:
            raise ValueError(
                f"invalid_mask shape {_inv.shape} != diff shape {diff.shape}"
            )
        valid = valid & ~_inv
    if not np.any(valid):
        raise ValueError("no valid pixels for direct-diff significance")
    _fin = diff[valid]
    sigma_diff = np.subtract(*np.percentile(_fin, [75.0, 25.0])) / 1.3489795003921634
    if not np.isfinite(sigma_diff) or sigma_diff <= 0:
        # Constant/quantised diffs have a zero IQR; the plain std still
        # measures the floor.  A still-degenerate sky is a failure, not
        # a silent zero-variance map.
        sigma_diff = float(np.std(_fin))
    if not np.isfinite(sigma_diff) or sigma_diff <= 0:
        raise ValueError("degenerate blank-sky noise (sigma_diff <= 0)")
    sd2 = float(sigma_diff) ** 2

    _f = 1.0
    _f_assumed = False
    if flux_scale is not None:
        try:
            _fc = float(flux_scale)
        except (TypeError, ValueError):
            _fc = np.nan
        if np.isfinite(_fc) and _fc > 0:
            _f = _fc
        elif _backend == "hotpants" and _side == "SCI":
            _f_assumed = True
    elif _backend == "hotpants" and _side == "SCI":
        _f_assumed = True

    # Source Poisson variance in ADU^2 from the sky-subtracted inputs.
    # Median subtraction is per-side so a differing sky pedestal does not
    # bias the variance (and the CONVD=REF reference below still carries
    # the true matched background).
    s = np.where(valid, sci - float(np.median(sci[valid])), 0.0)
    r = np.where(valid, tpl - float(np.median(tpl[valid])), 0.0)
    vs = np.maximum(s, 0.0) / _gs
    vr = np.maximum(r, 0.0) / _gt

    _model = "empirical"

    def _propagated(v, conv_sigma, static_sigma):
        """Variance of the convolved side's source term.

        ``conv_sigma`` is the convolved side's scalar noise, ``static_sigma``
        the unconvolved side's.  With a realised kernel the variance map is
        convolved with k^2 directly (no renormalisation); otherwise the
        blank-sky budget factor (sigma_diff^2 - static^2)/conv^2 rescales it.
        """
        nonlocal _model
        if kernel is not None:
            _model = (
                "kernel-tiles" if isinstance(kernel, (list, tuple)) else "kernel"
            )
            return _convolve_variance(v, kernel)
        _fac = np.nan
        try:
            _cs = float(conv_sigma)
            _ts = float(static_sigma)
            if _cs > 0:
                _fac = (sd2 - _ts * _ts) / (_cs * _cs)
        except (TypeError, ValueError):
            _fac = np.nan
        if not (np.isfinite(_fac) and _fac > 0):
            # The noise budget does not explain the measured diff: fall
            # back to the convolved-side flux-scale factor (f^2 for SFFT
            # or the REF direction; the HOTPANTS SCI kernel is internally
            # normalised so 1.0).  Approximate -- labelled in the header.
            _fac = _f * _f if (_backend == "sfft" or _side == "REF") else 1.0
            _model = "empirical-fallback"
        return _fac * np.asarray(v, dtype=np.float64)

    if _side == "SCI":
        # Science was convolved to the reference PSF.  For HOTPANTS the
        # template additionally enters the diff scaled tpl->sci (a=f);
        # SFFT's convolved-side multiplier lives on the science image
        # (a=1 here; the scale enters via the fallback factor instead).
        _a = _f if _backend == "hotpants" else 1.0
        ref = _a * r
        source = _a * _a * vr + _propagated(vs, _ss, _a * _st)
    else:
        # Reference was convolved to the science PSF: the exact matched
        # reference (including background) is science - diff, which
        # cancels any science transient by construction.
        ref = s - diff
        source = vs + _propagated(vr, _st, _ss)

    ref = np.where(valid, ref, np.nan)
    V = sd2 + source + _astrometric_variance(ref, sigma_ast_x, sigma_ast_y)
    scorr = np.full(diff.shape, np.nan)
    np.divide(
        diff,
        np.sqrt(V),
        out=scorr,
        where=valid & np.isfinite(V) & (V > 0),
    )
    if reference_out is not None:
        reference_out["image"] = ref
        reference_out["variance"] = np.where(valid & np.isfinite(V) & (V > 0), V, np.nan)
        reference_out["model"] = _model
        reference_out["flux_scale"] = float(_f)
        if _f_assumed:
            reference_out["flux_scale_assumed"] = True
    return scorr, sigma_diff


def photometric_bkg_error(variance, data, gain):
    """Equivalent background-RMS map whose ``calc_total_error`` output is
    ``sqrt(V_D)``.

    The aperture/PSF photometry paths build their per-pixel error with
    ``calc_total_error(data, bkg_error, effective_gain=1)``, which adds a
    source-Poisson term ``max(data, 0)/gain`` on top of the supplied
    background map.  ``V_D`` already contains both inputs' source-Poisson
    variance, so handing it over raw would double-count the transient's
    own photons.  Pre-removing the term the fitter will re-add leaves the
    delivered per-pixel sigma at exactly ``sqrt(V_D)``:

        bkg^2 = V_D - max(data, 0) / gain   (clipped below at 0)

    Negative data pixels add nothing under ``calc_total_error``, so the
    clip keeps their effective sigma at ``sqrt(V_D)``.  ``sqrt(V_D)`` is
    not representable where ``V_D < data/gain`` (the fitter's own floor is
    ``sqrt(data/gain)``); clipping the background term at zero is the
    closest available value.  NaN where ``V_D`` is invalid.
    """
    v = np.asarray(variance, dtype=np.float64)
    d = np.asarray(data, dtype=np.float64)
    if v.shape != d.shape:
        raise ValueError(
            f"variance shape {v.shape} != data shape {d.shape}"
        )
    try:
        g = float(gain)
    except (TypeError, ValueError):
        g = np.nan
    extra = np.clip(d, 0.0, None) / g if np.isfinite(g) and g > 0 else 0.0
    b2 = np.where(
        np.isfinite(v) & (v > 0), np.maximum(v - extra, 0.0), np.nan
    )
    return np.sqrt(b2)


def scorr_variance_bkg_map(variance, data, background_rms, gain):
    """Background-RMS map for injection trials under Scorr weighting.

    Wraps :func:`photometric_bkg_error` for the limiting-magnitude
    machinery.  The trial variance model is ``rms^2 + clip(observed,0)/gain``
    - the same ``calc_total_error`` convention the delivered fits use,
    evaluated on the realized stamp - so the injected star's own Poisson
    term is added on top of the background term returned here.  ``V_D``
    already carries the kernel-noise and
    flux-correction propagation, so the smooth ``background_rms`` model
    is only a per-pixel fallback where the propagated map is invalid or
    floors at zero, then its own median.  The returned map is always
    finite and positive: the trial gate never sees a non-finite error.
    """
    bkg = photometric_bkg_error(variance, data, gain)
    if background_rms is None:
        model = np.full(bkg.shape, np.nan)
    else:
        model = np.asarray(background_rms, dtype=np.float64)
        if model.shape != bkg.shape:
            model = np.full(bkg.shape, np.nan)
    out = np.where(np.isfinite(bkg) & (bkg > 0), bkg, model)
    bad = ~np.isfinite(out) | (out <= 0)
    if np.any(bad):
        fill = float(np.nanmedian(out)) if np.any(~bad) else np.nan
        if not (np.isfinite(fill) and fill > 0):
            fill = 1.0
        logging.getLogger(__name__.rsplit(".", 1)[-1]).debug(
            "scorr_variance_bkg_map: filled %d/%d non-finite pixels "
            "with %.6g ADU.",
            int(np.count_nonzero(bad)),
            int(out.size),
            fill,
        )
        out = np.where(bad, fill, out)
    return out


def fitted_psf_adu(psf, sources, shape, *, exposure_time, gain):
    """Render signed fitted rates in the original ADU frame without
    changing the PSF.

    ``flux_PSF`` is a per-second rate in electrons; the model image is in
    ADU over ``exposure_time`` seconds at ``gain`` e-/ADU.  Each row's
    ``x_fit``/``y_fit`` position is applied to a private copy of the PSF
    (the callable Astropy model interface - analytic models need extra
    parameters for ``evaluate``), so the original model is left frozen.
    """
    if not (
        np.isfinite(exposure_time)
        and exposure_time > 0
        and np.isfinite(gain)
        and gain > 0
    ):
        raise ValueError("Expected positive exposure time and gain")
    yy, xx = np.indices(shape, dtype=float)
    model = np.zeros(shape, dtype=float)
    component = psf.copy()
    for x, y, rate in sources[["x_fit", "y_fit", "flux_PSF"]].to_numpy(
        dtype=float
    ):
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(rate)):
            continue
        component.x_0, component.y_0 = x, y
        component.flux = rate * exposure_time / gain
        model += np.asarray(component(xx, yy), dtype=float)
    return model


def residual_reweighted_error(
    variance,
    data,
    model,
    center_xy,
    radius,
    mask=None,
    gain=1.0,
    z_soft=3.0,
    z_hard=9.0,
    infl_cap=64.0,
):
    """Residual-reweighted photometric error map for a target stamp.

    ``variance`` and ``data`` are same-shaped stamp arrays in the fit's
    own geometry; ``model`` is the fitted PSF model rendered on the
    stamp.  A subtraction-corrupted site (dipoles, edge residuals)
    appears as model residuals inconsistent with the propagated
    variance, so the normalized residual ``z`` of each pixel is the
    Scorr-statistic way to find the corrupted ones - the source itself
    stays at z~0 because the fitted model explains it.

    The residual's own pedestal is removed first: the median over the
    annulus just outside ``radius`` of ``center_xy``, so the fitted
    local background does not masquerade as corruption.  Inside
    ``radius``, pixels are deweighted quadratically once ``|z|`` passes
    ``z_soft`` and hard-capped at ``infl_cap`` past ``z_hard``:

        inflation = 1 + (|z| - z_soft)^2      (z_soft < |z| <= z_hard)
                  = infl_cap                  (|z| > z_hard)

    The return is ``(bkg_map, n_deweighted, max|z|)`` where ``bkg_map``
    is the equivalent background-RMS map through
    :func:`photometric_bkg_error`, so a fitter's ``calc_total_error``
    lands exactly on ``sqrt(variance * inflation)``.  ``bkg_map`` is
    ``None`` when nothing was deweighted or too few usable pixels exist
    to judge the residuals.
    """
    v = np.asarray(variance, dtype=np.float64)
    d = np.asarray(data, dtype=np.float64)
    if v.shape != d.shape:
        raise ValueError(
            f"variance shape {v.shape} != data shape {d.shape}"
        )
    m = np.zeros_like(d) if model is None else np.asarray(
        model, dtype=np.float64
    )
    if m.shape != d.shape:
        raise ValueError(
            f"model shape {m.shape} != data shape {d.shape}"
        )
    try:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        rad = float(radius)
    except (TypeError, ValueError, IndexError):
        return None, 0, np.nan
    if not (np.isfinite(cx) and np.isfinite(cy) and rad > 0):
        return None, 0, np.nan

    resid = d - m
    ny, nx = d.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy)
    ok = np.isfinite(resid) & np.isfinite(v) & (v > 0)
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.shape != d.shape:
            raise ValueError(
                f"mask shape {mk.shape} != data shape {d.shape}"
            )
        ok &= ~mk

    ann = ok & (rr >= rad) & (rr <= 2.0 * rad)
    if int(ann.sum()) < 20:
        ann = ok & (rr >= rad)
    if int(ann.sum()) < 20:
        return None, 0, np.nan
    ped = float(np.nanmedian(resid[ann]))
    if not np.isfinite(ped):
        ped = 0.0

    region = ok & (rr <= rad)
    if int(region.sum()) < 16:
        return None, 0, np.nan
    # z is only defined inside ``region`` (where v is finite and
    # positive): masked invalid variance can never reach sqrt.
    z = np.zeros_like(v)
    z[region] = np.abs(resid[region] - ped) / np.sqrt(v[region])
    zmax = float(np.nanmax(np.where(region, z, np.nan)))

    soft = float(z_soft)
    hard = float(z_hard) if float(z_hard) > soft else soft + 6.0
    cap = max(float(infl_cap), 2.0)
    infl = np.where(z > soft, 1.0 + (z - soft) ** 2, 1.0)
    infl = np.where(z > hard, cap, np.minimum(infl, cap))
    infl = np.where(region, infl, 1.0)
    n_dew = int((infl > 1.0).sum())
    if n_dew == 0:
        return None, 0, zmax
    return (
        photometric_bkg_error(v * infl, d, gain),
        n_dew,
        zmax,
    )
