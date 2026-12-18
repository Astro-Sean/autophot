#!/usr/bin/env python3
"""Matched-filter significance maps for point-source detection.

Backend-agnostic equivalent of the ZOGY ``S_corr`` detection map
(Zackay, Ofek & Gal-Yam 2016): the (background-subtracted) difference
image, weighted by its per-pixel variance, convolved with the
difference-image PSF and normalised by the matched-filter norm,

    S_MF(x) = sum_i w_i p_i d_i / sqrt(sum_i w_i p_i^2),  w_i = 1/var_i

evaluated at every pixel -- the Neyman-Pearson-optimal scan statistic
for a PSF-shaped source of known shape under approximately white noise
(the Mattox+ 1996 TS evaluated as a map).  For a decorrelated
difference image this is the same quantity ZOGY's S_corr measures; the
optional astrometric-noise term - a coherent misregistration dipole
``(sigma_ast * sum w_i p_i grad_i)^2`` added to the filtered numerator
variance - reproduces S_corr's bright-source de-weighting (ZOGY 2016
Sec. III.3; the LAST pipeline uses the same discriminator in
production, Konno+ 2026).

The map is used two ways: written as a per-frame QA product
(``mfsig_<image>.fits``) and sampled by the target fit for the
map-derived significance ``mf_map_snr`` and the empirical tail
fraction ``mf_map_pfalse``.  It is a *significance* map: correlated
noise the per-pixel variance does not capture still biases it, which
is why the pipeline calibrates it against the map's own blank-pixel
distribution rather than the analytic Gaussian tail.  The annulus
comparison is scan-symmetric (the target fit is a local scan maximum),
excludes zero-support holes, carries a kernel-resolution-element
trials correction, and reports the MAD-calibrated ``mf_map_zcal``.

Self-contained (numpy + scipy + astropy only) so it can be unit-tested
in isolation, like ``subtraction/difference_quality.py``.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.signal import fftconvolve
from scipy.stats import beta

from ..subtraction.significance import _finite_gradient_xy

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])


def matched_filter_snr_map(
    data,
    sigma,
    psf_kernel,
    mask=None,
    sigma_ast_xy=None,
    gradient_image=None,
    astrometric_out=None,
):
    """Matched-filter significance map of a (difference) image.

    Parameters
    ----------
    data : (ny, nx) array
        Sky-subtracted image to filter (typically a difference image;
        must already be background-flattened - a global offset biases
        the statistic).
    sigma : scalar or (ny, nx) array
        Per-pixel background noise in the same flux units as ``data``
        (the difference image's propagated RMS map: VSCALE- and
        kernel-L2-corrected where those apply).  Non-finite or
        non-positive values are treated as masked.
    psf_kernel : (ky, kx) array
        Point-spread template, normalised to unit sum; should be odd
        and centred.  This is the *detection* template - the
        difference-image PSF, not the science PSF (for ForceConv=SCI
        that is the reference PSF).
    mask : (ny, nx) bool array, optional
        True = excluded pixel (defects, NaN, saturation).
    sigma_ast_xy : (float, float), optional
        Per-axis residual registration error in pixels.  When given
        together with ``gradient_image`` the numerator statistic picks
        up the coherent dipole term (sigma_ast_x * sum w_i p_i gx_i)^2
        + (sigma_ast_y * sum w_i p_i gy_i)^2 - the S_corr
        astrometric-noise term that de-weights residuals at source
        gradients where misregistration dipoles live.  This is added
        to the *filtered* variance (the denominator of the S/N), not
        inflated into the per-pixel weights: the weight field, the
        amplitude map and the filter support stay unchanged, matching
        the direct-diff significance convention.
    gradient_image : (ny, nx) array, optional
        Matched-reference image whose intensity gradient scales the
        registration residuals (the template as it entered the
        difference, in the difference's pixel grid and flux units -
        handed off by ``Templates.subtract``; never the raw science
        image).  Non-finite pixels are NaN-masked: the gradient is
        computed on the masked image and non-finite derivative
        components are zeroed per-derivative, so an isolated NaN hole
        manufactures no artificial edge gradients.
    astrometric_out : dict or None, optional
        When given, populated with ``factor``: the per-pixel
        multiplicative de-weight the coherent term applies,
        sqrt(den2 / noise2) on the valid support and 0 elsewhere.
        Injection trials multiply the template stamp by this factor so
        they sample the same statistic the map measures.

    Returns
    -------
    snr_map : (ny, nx) float array
        Signed matched-filter significance; 0 where the filter has no
        support.
    amp_map : (ny, nx) float array
        Best-fit point-source amplitude (same units as ``data``).
    kernel_half : int
        Half-size of the kernel actually used; map pixels within this
        margin of the border have reduced filter support.
    """
    d = np.asarray(data, dtype=np.float64)
    ny, nx = d.shape
    s = np.asarray(sigma, dtype=np.float64)
    if s.ndim == 0:
        s = np.full_like(d, float(s))
    elif s.shape != d.shape:
        raise ValueError(
            f"sigma shape {s.shape} incompatible with data shape {d.shape}"
        )
    var = s * s

    bad = ~np.isfinite(d) | ~np.isfinite(var) | (var <= 0)
    if mask is not None:
        bad |= np.asarray(mask, dtype=bool)

    gx = gy = None
    if (
        sigma_ast_xy is not None
        and gradient_image is not None
        and np.shape(gradient_image) == d.shape
    ):
        # Gradients of the bad-masked reference: masked pixels are NaN'd
        # before differencing so a masked-but-finite spike cannot leak a
        # spurious gradient into its neighbours.  Derivative components
        # that go non-finite at mask edges are zeroed (the image itself
        # is never zero-filled, which would manufacture edge gradients).
        gx, gy = _finite_gradient_xy(
            np.where(
                bad, np.nan, np.asarray(gradient_image, dtype=np.float64)
            )
        )
    w = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, var))
    # NaN data must be zeroed explicitly: NaN * 0 is still NaN and an FFT
    # convolution would carry it into every output pixel.  Zeroed pixels
    # contribute nothing to either sum -- correct reduced-support
    # semantics at defects and unmapped borders.
    d = np.where(bad, 0.0, d)

    p = np.asarray(psf_kernel, dtype=np.float64)
    psum = float(np.nansum(p))
    if p.size == 0 or not np.isfinite(psum) or psum == 0:
        z = np.zeros_like(d)
        return z, np.full_like(d, np.nan), 0
    p = np.where(np.isfinite(p), p, 0.0) / psum
    p_rev = p[::-1, ::-1]  # correlation, not convolution
    kernel_half = max(p.shape) // 2

    num = fftconvolve(d * w, p_rev, mode="same")
    den2 = fftconvolve(w, p_rev * p_rev, mode="same")
    # float64 FFT ringing leaves ~1e-16-level residuals inside
    # zero-weight holes (masked defects, NaN regions); a den2 > 0 cut
    # accepts them as full-support pixels and num/sqrt(den2) spikes
    # there.  Floor the support test relative to the map maximum.
    den2_max = float(np.nanmax(den2)) if den2.size else 0.0
    den2_floor = (
        1e-12 * den2_max
        if (np.isfinite(den2_max) and den2_max > 0)
        else 0.0
    )
    # Coherent astrometric-noise variance: a residual registration
    # error delta displaces the matched reference by delta*grad R - a
    # coherent dipole - so it adds (sigma_ast * sum_i w_i p_i g_i)^2 to
    # the numerator statistic's variance.  This is applied at the
    # convolution stage, NOT inflated into the per-pixel weights: the
    # weight field, amplitude map and filter support are unchanged.
    noise2 = den2.copy()
    if gx is not None:
        try:
            _sigmas = (float(sigma_ast_xy[0]), float(sigma_ast_xy[1]))
        except (TypeError, IndexError, ValueError):
            _sigmas = (0.0, 0.0)
        for sig, g in zip(_sigmas, (gx, gy)):
            if np.isfinite(sig) and sig > 0:
                noise2 = noise2 + (
                    sig * fftconvolve(w * g, p_rev, mode="same")
                ) ** 2
    valid_den = np.isfinite(den2) & (den2 > den2_floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_map = np.where(valid_den, num / np.sqrt(noise2), 0.0)
        amp_map = np.where(valid_den, num / den2, np.nan)
    if astrometric_out is not None:
        # sqrt(den2/noise2) is the multiplicative de-weight each pixel's
        # statistic picks up from the coherent term (1 on quiet sky, <1
        # beside source gradients).  Injection trials multiply the
        # injected stamp by it so trials sample the same statistic.
        with np.errstate(divide="ignore", invalid="ignore"):
            astrometric_out["factor"] = np.where(
                valid_den, np.sqrt(den2 / noise2), 0.0
            )
    return snr_map, amp_map, kernel_half


def kernel_resel_area(psf_kernel):
    """Noise-equivalent correlation area of the matched-filter kernel.

    For white input noise the z-map correlation coefficient at lag
    ``delta`` is the normalised kernel autocorrelation.  Summing that
    autocorrelation over all lags gives the noise-equivalent area of one
    independent resolution element,

        sum_delta rho(delta) = (sum p)^2 / sum(p^2) = 1 / sum(p^2),

    where the final equality uses the same unit-sum normalisation as
    ``matched_filter_snr_map``.  The returned area is in pixel^2 and is
    the divisor that turns a count of correlated map pixels into an
    approximate number of independent trials.

    Parameters
    ----------
    psf_kernel : (ky, kx) array
        Point-spread template.  Non-finite entries are zeroed and the
        finite entries are sum-normalised exactly as in
        ``matched_filter_snr_map``.

    Returns
    -------
    float
        ``1 / sum(p^2)`` for the normalised kernel, or NaN when the
        kernel is empty, degenerate, or has zero/non-finite sum.
    """
    p = np.asarray(psf_kernel, dtype=np.float64)
    psum = float(np.nansum(p)) if p.size else np.nan
    if p.size == 0 or not np.isfinite(psum) or psum == 0:
        return np.nan
    p = np.where(np.isfinite(p), p, 0.0) / psum
    p2 = float(np.sum(p * p))
    if not np.isfinite(p2) or p2 <= 0.0:
        return np.nan
    return 1.0 / p2


def mf_amplitude_at(data, sigma, psf_kernel, x, y, mask=None, sky_pad=6,
                    min_pix=None):
    """Fixed-position matched-filter amplitude with a jointly fitted sky.

    The map-level statistic assumes a background-flattened image; a local
    offset under the target (host residual, subtraction floor) inflates
    the amplitude by ~offset/sum(p^2), which grows with kernel width.
    An annulus-median subtraction fixes that but biases low on broad
    kernels (the source's own wings land in the annulus).  Instead, solve
    the two-parameter weighted least squares ``d = A*p + sky`` on a local
    stamp - the same free-sky convention the PSF fit uses - so the
    returned amplitude is a photometry-consistent flux cross-check, not a
    detection statistic.

    With ``w = 1/sigma^2`` the normal equations give

        A     = (N0*S1d - N1*S0d) / (N0*N2 - N1^2)
        var_A = N0 / (N0*N2 - N1^2)

    where ``N0 = sum w``, ``N1 = sum w*p``, ``N2 = sum w*p^2`` and
    ``S1d = sum w*p*d``, ``S0d = sum w*d`` over valid stamp pixels.

    Parameters
    ----------
    data, sigma : (ny, nx) arrays
        Working image and its per-pixel 1-sigma (same units; the
        propagated V_D map's sqrt is the preferred photometric weight).
    psf_kernel : (ky, kx) array
        Detection template, normalised to unit sum - the same kernel the
        map was built with.
    x, y : float
        Position; evaluated at the nearest pixel centre (sub-pixel kernel
        shifts are not modelled, matching the map's per-pixel convention).
    mask : (ny, nx) bool array, optional
        True = excluded pixel (defects, NaN, invalid footprints).
    sky_pad : int
        Stamp half-width beyond the kernel half-size; the margin pixels
        constrain the fitted sky.
    min_pix : int, optional
        Minimum valid stamp pixels; defaults to the kernel pixel count.

    Returns
    -------
    (amp, sigma_amp) : float, float
        Matched-filter amplitude and its formal WLS error (diagonal noise
        model; does not include the coherent astrometric term the map's
        z carries).  Both NaN when the position has insufficient support.
    """
    d = np.asarray(data, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    if s.ndim == 0:
        s = np.full_like(d, float(s))
    p = np.asarray(psf_kernel, dtype=np.float64)
    psum = float(np.nansum(p))
    if p.size == 0 or not np.isfinite(psum) or psum == 0:
        return np.nan, np.nan
    # Same unit-sum convention as matched_filter_snr_map: the returned
    # amplitude is total flux in data units whatever the model's own
    # normalisation (e.g. photutils oversampled ePSF grids).
    p = np.where(np.isfinite(p), p, 0.0) / psum
    kh = max(p.shape) // 2
    half = kh + int(sky_pad)
    cx, cy = int(round(x)), int(round(y))
    side = 2 * half + 1
    d_st = np.full((side, side), np.nan)
    s_st = np.full((side, side), np.nan)
    m_st = np.ones((side, side), dtype=bool)
    y0, y1 = max(0, cy - half), min(d.shape[0], cy + half + 1)
    x0, x1 = max(0, cx - half), min(d.shape[1], cx + half + 1)
    oy, ox = half - (cy - y0), half - (cx - x0)
    d_st[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = d[y0:y1, x0:x1]
    s_st[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = s[y0:y1, x0:x1]
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.shape == d.shape:
            m_st[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = mk[y0:y1, x0:x1]
        else:
            m_st[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = False
    else:
        m_st[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = False
    m_st |= ~np.isfinite(d_st) | ~np.isfinite(s_st) | (s_st <= 0)
    # Align the kernel with the stamp centre (nearest-pixel convention).
    p_st = np.zeros((side, side))
    ky, kx = p.shape
    py0, px0 = half - ky // 2, half - kx // 2
    p_st[py0:py0 + ky, px0:px0 + kx] = p
    ok = ~m_st
    n_ok = int(np.count_nonzero(ok))
    if min_pix is None:
        min_pix = p.size
    if n_ok < max(int(min_pix), 4):
        return np.nan, np.nan
    w = np.where(ok, 1.0 / np.where(s_st > 0, s_st, np.inf) ** 2, 0.0)
    n0 = float(w.sum())
    n1 = float((w * p_st).sum())
    n2 = float((w * p_st * p_st).sum())
    s0d = float((w * d_st).sum())
    s1d = float((w * p_st * d_st).sum())
    det = n0 * n2 - n1 * n1
    if not (np.isfinite(det) and det > 0 and n2 > 0):
        return np.nan, np.nan
    amp = (n0 * s1d - n1 * s0d) / det
    sig_a = float(np.sqrt(n0 / det))
    if not (np.isfinite(amp) and np.isfinite(sig_a)):
        return np.nan, np.nan
    return amp, sig_a


def map_value_at(m, x, y):
    """Bilinear sample of a map at (x, y); NaN outside the array."""
    m = np.asarray(m, dtype=np.float64)
    if not (0 <= x <= m.shape[1] - 1 and 0 <= y <= m.shape[0] - 1):
        return np.nan
    return float(map_coordinates(m, [[y], [x]], order=1, mode="nearest")[0])


def map_tail_fraction(m, value, valid):
    """(+1)/(n+1) upper-tail fraction of ``value`` over valid pixels.

    Same one-sided convention as ``empirical_false_alarm_prob``: the
    fraction of valid map pixels reaching ``value``, with the target
    itself counted in numerator and denominator so the estimate is
    never zero.  Returns (p_false, n_valid).
    """
    v = np.asarray(m, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, 0
    if not np.isfinite(value):
        return np.nan, int(v.size)
    n_ge = int(np.count_nonzero(v >= value))
    return (1.0 + n_ge) / (1.0 + v.size), int(v.size)


def map_target_stats(
    m,
    x,
    y,
    r_in,
    r_out,
    mask=None,
    exclude_xy=None,
    exclude_radius=0.0,
    edge=0,
    min_valid=50,
    scan_radius=0.0,
    resel_area=1.0,
):
    """Map significance at ``(x, y)`` plus scan-aware null statistics.

    The null positions are every valid map pixel in the ``[r_in, r_out]``
    annulus around ``(x, y)`` - fully sampled rather than the ~60 random
    sites of the box-statistic FAP, and free because the map already
    exists.  Exact-zero map pixels are excluded: in this map an exact
    zero occurs only where every kernel tap has zero weight (deep NaN or
    masked holes), while a real measurement is exactly zero with
    probability zero.

    When ``scan_radius`` is positive the comparison values at those null
    positions are read from a local-maximum-filtered copy of the map.
    That makes the null scan-symmetric with the target measurement: the
    fitted target position is a soft maximum over the fit window, so the
    null must also be allowed the same positional freedom rather than
    being evaluated only at fixed pixel centres.  The maximum-filtered
    values are sampled only at the validity mask derived from the
    original, unfiltered map.

    Adjacent map pixels are correlated on the kernel scale, so the pixel
    count is not the number of independent trials.  ``resel_area`` is the
    kernel noise-equivalent area (see ``kernel_resel_area``); it converts
    both the null count and the hit count into effective binomial trials
    used for the posterior uncertainty interval.  The point estimate
    ``p_false`` remains the directly measured (+1)/(n+1) pixel tail
    fraction, while ``pfalse_lo``/``pfalse_hi`` are the central ~68%
    posterior interval for the effective-trials binomial rate.

    Parameters
    ----------
    m : (ny, nx) array  -- the significance map.
    x, y : float        -- evaluation position in map coordinates.
    r_in, r_out : float -- annulus radii in pixels.
    mask : bool array   -- excluded pixels (same frame as ``m``).
    exclude_xy : (N, 2) -- positions (x, y) to cut out of the null
                           (detected/catalogued objects).
    exclude_radius : float -- cut-out radius for ``exclude_xy``.
    edge : int          -- border margin to drop (kernel half-size;
                           reduced-support pixels inflate the null's
                           variance).
    min_valid : int     -- below this the tail fraction and its bounds
                           are NaN.
    scan_radius : float -- radius (pixels) of the scan-symmetric local
                           maximum null; 0 disables the maximum filter.
    resel_area : float  -- noise-equivalent correlation area in pixel^2,
                           floored at 1 when converting counts to
                           effective trials.

    Returns
    -------
    dict
        ``value`` is the bilinear map value at (x, y), NaN outside the
        map.  ``p_false``, ``n_valid``, and ``n_ge`` are the empirical
        tail fraction, valid null-pixel count, and number of null pixels
        reaching ``value``.  ``n_eff`` is the correlation-corrected
        number of independent trials.  ``pfalse_lo``/``pfalse_hi`` are
        the 16%/84% posterior quantiles of Beta(k_eff+1, n_eff-k_eff+1).
        ``null_width`` is the robust width (1.4826 * median absolute
        deviation) of the original-map null values and ``z_cal`` is
        ``value / null_width``.  A non-finite ``value`` or fewer than
        ``min_valid`` null pixels leaves the tail quantities NaN while
        preserving the measured counts and width diagnostics.
    """
    m = np.asarray(m, dtype=np.float64)
    ny, nx = m.shape
    value = map_value_at(m, x, y)

    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - x, yy - y)
    valid = (
        np.isfinite(m)
        & (m != 0.0)
        & (rr >= float(r_in))
        & (rr <= float(r_out))
    )
    if edge > 0:
        valid[:edge, :] = False
        valid[-edge:, :] = False
        valid[:, :edge] = False
        valid[:, -edge:] = False
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.shape == m.shape:
            valid &= ~mk
    if exclude_xy is not None and exclude_radius > 0:
        excl = np.asarray(exclude_xy, dtype=float)
        if excl.ndim == 2 and excl.shape[0]:
            excl = excl[np.isfinite(excl).all(axis=1)]
            for ex, ey in excl:
                valid &= (xx - ex) ** 2 + (yy - ey) ** 2 > exclude_radius**2

    # Width calibration always uses the original, unfiltered null values:
    # the maximum filter answers the scan-statistic trials question, but
    # it must not alter the measured per-position z scale.
    v_raw = np.asarray(m[valid], dtype=np.float64)
    v_raw = v_raw[np.isfinite(v_raw)]
    if v_raw.size:
        med = float(np.median(v_raw))
        null_width = float(1.4826 * np.median(np.abs(v_raw - med)))
    else:
        null_width = np.nan

    scan_radius = float(scan_radius)
    if scan_radius > 0:
        scan_size = 2 * int(np.ceil(scan_radius)) + 1
        # maximum_filter has no NaN-aware mode.  Non-finite input becomes
        # -inf so it can never win the local maximum; infinities produced
        # at all-empty positions are mapped back to NaN afterwards.
        m_scan_in = np.where(np.isfinite(m), m, -np.inf)
        m_scan = maximum_filter(m_scan_in, size=scan_size)
        m_scan = np.where(np.isfinite(m_scan), m_scan, np.nan)
        v_null = np.asarray(m_scan[valid], dtype=np.float64)
    else:
        v_null = v_raw.copy()
    v_null = v_null[np.isfinite(v_null)]

    n_valid = int(v_null.size)
    n_ge = int(np.count_nonzero(v_null >= value)) if n_valid else 0

    try:
        area = max(float(resel_area), 1.0)
    except (TypeError, ValueError):
        area = np.nan
    n_eff = float(n_valid / area) if area != 0 else np.nan
    k_eff = float(n_ge / area) if area != 0 else np.nan

    if (
        np.isfinite(value)
        and np.isfinite(null_width)
        and null_width > 1e-3
    ):
        z_cal = float(value / null_width)
    else:
        z_cal = np.nan

    p_false = np.nan
    pfalse_lo = np.nan
    pfalse_hi = np.nan
    if np.isfinite(value) and n_valid >= int(min_valid) and n_valid > 0:
        p_false = float((1.0 + n_ge) / (1.0 + n_valid))
        if np.isfinite(n_eff) and n_eff >= 1.0 and np.isfinite(k_eff):
            a = k_eff + 1.0
            b = n_eff - k_eff + 1.0
            if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0:
                pfalse_lo = float(beta.ppf(0.16, a, b))
                pfalse_hi = float(beta.ppf(0.84, a, b))

    return {
        "value": float(value),
        "p_false": float(p_false),
        "n_valid": int(n_valid),
        "n_ge": int(n_ge),
        "n_eff": float(n_eff),
        "pfalse_lo": float(pfalse_lo),
        "pfalse_hi": float(pfalse_hi),
        "null_width": float(null_width),
        "z_cal": float(z_cal),
    }
