#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared SFFT kernel half-width sizing and convolution-direction resolution.

Both ``templates.py`` (which knows the vetted matched-source count) and
``run_sfft.py`` (standalone use, no source count available) must size the
delta-basis kernel with the SAME physics; two divergent formulas keyed by
one config value previously produced different kernels for the same image
pair depending on field source density.
"""

import numpy as np
from typing import Optional, Tuple


def auto_kernel_half_width(
    fwhm_sci: float,
    fwhm_ref: float,
    multiplier: float = 2.5,
    undersampled_fwhm_threshold: float = 2.5,
    floor_mult: float = 1.5,
    n_constraints: Optional[int] = None,
    pix_per_source_cap: float = 100.0,
    pix_per_source_min: float = 35.0,
    align_rms: float = 0.0,
    align_rms_qmax: float = 0.0,
    hw_min: int = 3,
    hw_max: int = 50,
) -> Tuple[int, dict]:
    """Kernel half-width (px) for an SFFT delta-basis solve.

    The solved kernel maps the narrower PSF onto the broader one; its
    support is the PSF-difference width ``fwhm_conv =
    sqrt(fwhm_broad^2 - fwhm_narrow^2)`` plus margin for non-Gaussian
    wings and residual misregistration lobes.

    Two terms:

    * ``ceil(multiplier * fwhm_conv)`` -- covers the matching kernel
      itself (~``multiplier``/2.355 sigma_conv; the default 2.5 is ~6
      sigma of the convolution kernel).
    * ``ceil(floor_mult * fwhm_broad)`` -- a physical floor guaranteeing
      margin for PSF-shape (non-Gaussian) mismatch when the quadrature
      difference is small, including the identical-FWHM case where the
      primary term vanishes.

    When ``n_constraints`` is given, the kernel cannot exceed the
    per-source constraint budget ``(2*hw+1)^2 <= pix_per_source_cap *
    n`` and never drops below the physical minimum ``ceil(1.5 *
    fwhm_broad)`` -- re-anchored to ``ceil(1.5 * fwhm_conv)`` when that
    floor alone would exceed the ``pix_per_source_min`` budget (a
    hard floor: a kernel smaller than the transform core produces
    structured residuals regardless of constraint count).

    ``align_rms``/``align_rms_qmax`` add a bounded boost for residual
    misregistration (a sub-pixel offset deposits flux in off-centre
    kernel pixels); the boost is re-capped by the constraint budget.

    Returns ``(hw, info)`` where ``info`` carries every component for
    logging/provenance.
    """
    info = {}
    fs = float(fwhm_sci)
    fr = float(fwhm_ref)
    if not (np.isfinite(fs) and fs > 0):
        fs = 3.0
    if not (np.isfinite(fr) and fr > 0):
        fr = fs
    fwhm_broad = max(fs, fr)
    fwhm_narrow = min(fs, fr)
    fwhm_conv = float(np.sqrt(max(fwhm_broad**2 - fwhm_narrow**2, 0.0)))
    info["fwhm_conv"] = fwhm_conv
    info["fwhm_broad"] = fwhm_broad
    info["fwhm_narrow"] = fwhm_narrow

    hw_min = max(1, int(hw_min))
    hw_max = max(hw_min, int(hw_max))

    try:
        mult = float(multiplier)
        if not np.isfinite(mult) or mult <= 0:
            mult = 2.5
    except (TypeError, ValueError):
        mult = 2.5
    mult = max(1.0, min(mult, 5.0))

    # Undersampled PSFs put more power in sub-pixel/wing structure than
    # the quadrature width suggests; boost both terms.
    mult_eff = mult
    if fwhm_broad < float(undersampled_fwhm_threshold or 0.0):
        mult_eff = min(mult * 1.5, 4.0)
        info["undersampled_boost"] = True
    else:
        info["undersampled_boost"] = False
    info["multiplier"] = mult
    info["multiplier_eff"] = mult_eff

    hw_primary = int(np.ceil(mult_eff * fwhm_conv))
    floor_mult_eff = float(floor_mult) * (mult_eff / mult)
    hw_floor = int(np.ceil(floor_mult_eff * fwhm_broad))
    info["hw_primary"] = hw_primary
    info["hw_floor"] = hw_floor
    info["floor_mult_eff"] = floor_mult_eff

    hw = max(hw_primary, hw_floor, hw_min)

    # Constraint-budget cap and physical floor.
    n = None
    if n_constraints is not None:
        try:
            n = max(int(n_constraints), 1)
        except (TypeError, ValueError):
            n = None
    phys_min = None
    budget_hw = None
    if n is not None:
        try:
            pps_cap = float(pix_per_source_cap)
            if not np.isfinite(pps_cap) or pps_cap <= 0:
                pps_cap = 100.0
        except (TypeError, ValueError):
            pps_cap = 100.0
        try:
            pps_min = float(pix_per_source_min)
            if not np.isfinite(pps_min) or pps_min <= 0:
                pps_min = 35.0
        except (TypeError, ValueError):
            pps_min = 35.0
        budget_hw = int(np.floor((np.sqrt(pps_cap * max(n, 5)) - 1.0) / 2.0))
        phys_min = int(np.ceil(1.5 * fwhm_broad))
        if (2 * phys_min + 1) ** 2 > pps_min * n:
            phys_min = max(hw_min, int(np.ceil(1.5 * fwhm_conv)))
        hw = max(phys_min, min(hw, budget_hw))
    info["n_constraints"] = n
    info["budget_hw"] = budget_hw
    info["phys_min"] = phys_min

    # Residual-misregistration boost: a sub-pixel offset deposits flux in
    # off-centre kernel pixels the solve otherwise cannot reach.  A large
    # quadrant/global RMS ratio means spatially-varying alignment error,
    # which needs one more pixel of reach.
    boost = 0
    try:
        rms_eff = max(
            float(align_rms or 0.0),
            float(align_rms_qmax or 0.0),
        )
        if np.isfinite(rms_eff) and rms_eff > 0.3:
            max_boost = int(np.ceil(0.5 * fwhm_broad))
            boost = min(max(1, int(np.ceil(rms_eff))), max_boost)
            if (
                np.isfinite(float(align_rms_qmax or 0.0))
                and np.isfinite(float(align_rms or 0.0))
                and float(align_rms_qmax) > 0
                and float(align_rms) > 0
                and float(align_rms_qmax) / float(align_rms) > 1.5
            ):
                boost = min(boost + 1, max_boost + 1)
            hw += boost
            if n is not None:
                hw = max(phys_min, min(hw, budget_hw))
    except (TypeError, ValueError):
        boost = 0
    info["align_boost"] = boost

    hw = int(max(hw_min, min(hw_max, hw)))
    info["hw"] = hw
    return hw, info


def resolve_forceconv(
    direction: str,
    fwhm_sci: float,
    fwhm_ref: float,
    deconv_tol_px: float = 0.1,
) -> Tuple[str, Optional[str]]:
    """Resolve SFFT ForceConv, never deconvolving the convolved image.

    SFFT semantics: REF means the reference is convolved (DIFF =
    SCI - conv(REF)); the convolved side must be the NARROWER PSF so the
    kernel broadens rather than sharpens.  AUTO resolves to the
    well-posed side by measured FWHM (matching SFFT's own
    ``ConvdSide`` logic), then the same deconvolution veto applies to
    every resolved direction -- including an explicit user choice.

    Returns ``(direction, veto_note)``; ``veto_note`` is None when the
    direction stands.
    """
    fs = float(fwhm_sci) if np.isfinite(fwhm_sci) else 0.0
    fr = float(fwhm_ref) if np.isfinite(fwhm_ref) else 0.0
    fc = str(direction or "REF").strip().upper()
    if fc not in ("REF", "SCI", "AUTO"):
        fc = "REF"
    note = None
    if fc == "AUTO":
        # Convolve the narrower image up to the broader PSF; equal FWHMs
        # keep REF (the science-PSF convention, matching templates.py).
        fc = "SCI" if fr > fs else "REF"
        note = f"AUTO resolved to {fc} (sci={fs:.2f}, ref={fr:.2f})"
    tol = max(0.0, float(deconv_tol_px))
    if fc == "REF" and fr > fs + tol:
        fc = "SCI"
        note = (
            f"REF would sharpen the broader template (ref={fr:.2f} > "
            f"sci={fs:.2f}); switched to SCI"
        )
    elif fc == "SCI" and fs > fr + tol:
        fc = "REF"
        note = (
            f"SCI would sharpen the broader science image (sci={fs:.2f} > "
            f"ref={fr:.2f}); switched to REF"
        )
    return fc, note


def kernel_edge_metrics(ker_2d: np.ndarray, annulus_frac: float = 0.8) -> dict:
    """Truncation signatures of a realized SFFT matching kernel.

    ``KERNOISE`` (wing MAD/peak) cannot separate two failure modes: an
    under-constrained solve deposits *incoherent* noise in the wings,
    while a too-small stamp leaves *coherent* real kernel mass at the
    edge.  Two extra statistics discriminate them:

    * ``keredge`` -- fraction of |kernel| mass in the outer annulus
      (r > annulus_frac * hw).  A healthy kernel has decayed there (~0);
      a truncated kernel piles real mass at the boundary; a pure-noise
      kernel sits near the annulus area fraction (~0.36 for 0.8).
    * ``kercoh`` -- |mean(wing)| / MAD(wing): the sign coherence of the
      wing pixels.  Gaussian noise gives ~sqrt(2/(pi*N)); coherent real
      kernel structure gives O(1).

    A retry that only ever shrinks the kernel repairs the first failure
    mode and worsens the second.
    """
    out = {"keredge": None, "kercoh": None}
    try:
        k = np.asarray(ker_2d, dtype=float)
        if k.ndim != 2 or k.size == 0 or not np.isfinite(k).any():
            return out
        L = k.shape[0]
        kh = (L - 1) / 2.0
        if kh <= 0:
            return out
        ky, kx = np.mgrid[0:L, 0:L]
        kr = np.hypot(ky - kh, kx - kh)
        frac = float(annulus_frac)
        if not (0.0 < frac < 1.0):
            frac = 0.8
        wing = k[kr > frac * kh]
        wing = wing[np.isfinite(wing)]
        total = float(np.nansum(np.abs(k)))
        if wing.size >= 8 and total > 0:
            out["keredge"] = float(np.nansum(np.abs(wing)) / total)
            med = float(np.median(wing))
            mad = float(1.4826 * np.median(np.abs(wing - med)))
            if mad > 0:
                out["kercoh"] = float(abs(np.nanmean(wing)) / mad)
            else:
                out["kercoh"] = float("inf")
    except Exception:
        pass
    return out
