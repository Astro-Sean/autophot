"""Advisory primary-target verification on subtraction products.

Two cross-checks on the delivered primary-target row:

* ``detection_check`` re-samples the production matched-filter map at
  the *requested* sky position - not the fitted position - so a fit that
  drifted onto a neighbour or an artifact cannot rescue itself.  The map
  sample is divided by the same local width the detection gate uses
  (``mf_map_snr / mf_map_zcal``), keeping the comparison on the
  calibrated-z scale.  This shares the map's pixels and gate; it is not
  an independent probability.
* ``magnitude_check`` asks whether the calibrated PSF and aperture
  magnitudes are mutually consistent for a clean detection epoch.

Stored ``mf_map_snr``/``mf_map_zcal`` are already sign-corrected for
inverted fits (production samples ``-map`` there); the raw maps keep
their native sign, so map/difference samples are sign-adjusted at the
point of sampling only.

Both checks are advisory: they add output columns and optionally a
diagnostic figure but never modify detection flags, magnitudes, limits,
``quality_flags`` or ``epoch_verdict``.
"""

import numpy as np

RESULT_FIELDS = (
    "detection_check",
    "magnitude_check",
    "verification_reasons",
    "mf_expected_zcal",
    "mf_local_width",
    "verification_dmag",
    "verification_dmag_ratio",
)


def empty_result():
    """Fresh all-unavailable result dict."""
    return dict(
        detection_check="unavailable",
        magnitude_check="unavailable",
        verification_reasons="",
        mf_expected_zcal=np.nan,
        mf_local_width=np.nan,
        verification_dmag=np.nan,
        verification_dmag_ratio=np.nan,
    )


def _row_float(row, key):
    """Coerce a row value to float; NaN when missing/unparseable."""
    try:
        v = row.get(key)
    except AttributeError:
        return np.nan
    if v is None:
        return np.nan
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in ("nan", "none", "null", "--"):
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _row_bool(row, key, default=False):
    """Coerce a row value to bool; ``default`` when missing/NaN.

    Never converts NaN to True: non-finite or unparseable input returns
    ``default`` unchanged.
    """
    try:
        v = row.get(key)
    except AttributeError:
        return default
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "t"):
            return True
        if s in ("false", "0", "no", "f"):
            return False
        return default
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(f):
        return default
    return bool(f)


def _row_text(row, key):
    try:
        v = row.get(key)
    except AttributeError:
        return ""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "" if not np.isfinite(f) else str(v)


def _cfg_float(cfg, key, default):
    """Config float with fail-closed semantics: non-finite or negative
    values fall back to ``default`` rather than disabling a gate."""
    try:
        v = float(cfg.get(key, default))
    except (TypeError, ValueError):
        v = float(default)
    if not np.isfinite(v) or v < 0.0:
        v = float(default)
    return v


def _bilinear_at(m, x, y, mask=None):
    """Bilinear sample of ``m`` at zero-based (x, y).

    All contributing (nonzero-weight) neighbours must be in-bounds,
    finite and unmasked; otherwise NaN.  An exact-zero value is returned
    as 0.0 so the caller can treat it as "no MF support".
    """
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    fx = x - x0
    fy = y - y0
    acc = 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            w = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)
            if w <= 0.0:
                continue
            xx, yy = x0 + dx, y0 + dy
            if not (0 <= xx < m.shape[1] and 0 <= yy < m.shape[0]):
                return np.nan
            if mask is not None and mask[yy, xx]:
                return np.nan
            v = float(m[yy, xx])
            if not np.isfinite(v):
                return np.nan
            acc += w * v
    return acc


def verify_target(row, difference, mf_map, expected_xy, phot_cfg, *,
                  mask=None):
    """Cross-check the primary target's detection and magnitude.

    Parameters
    ----------
    row : mapping
        Output-CSV row (values may be strings; booleans parse True/False).
    difference, mf_map : (ny, nx) arrays or None
        Difference image and matched-filter significance map, full frame.
    expected_xy : (x, y)
        Requested target position, zero-based pixels.
    phot_cfg : mapping
        ``input_yaml['photometry']``; thresholds reuse existing keys.
    mask : (ny, nx) bool array, optional
        True marks pixels invalid for map/diff sampling.

    Returns a new dict of scalars; ``row`` is never mutated.
    """
    phot_cfg = phot_cfg or {}
    res = empty_result()

    is_det = _row_bool(row, "is_detection", default=False)
    inverted = _row_bool(row, "_inverted_fit", default=False) or _row_bool(
        row, "inverted", default=False
    )
    sign = -1.0 if inverted else 1.0

    snr_min = _cfg_float(phot_cfg, "detection_mf_map_snr_min", 5.0)
    p_cap = _cfg_float(phot_cfg, "detection_empirical_max_pfalse", 0.10)
    nvalid_min = _cfg_float(phot_cfg, "detection_mf_map_fap_min_px", 200.0)
    chi2_max = _cfg_float(phot_cfg, "detection_max_chi2", 10.0)
    mag_tol = _cfg_float(phot_cfg, "verification_mag_tolerance", 3.0)

    mf_raw = _row_float(row, "mf_map_snr")
    zcal_raw = _row_float(row, "mf_map_zcal")
    p_hi = _row_float(row, "mf_map_pfalse_hi")
    nvalid = _row_float(row, "mf_map_nvalid")
    neff = _row_float(row, "mf_map_neff")
    xpix = _row_float(row, "xpix")
    ypix = _row_float(row, "ypix")

    avail = []  # tokens that make the detection check 'unavailable'

    mf = None
    if mf_map is not None:
        mf = np.asarray(mf_map)
        if mf.ndim != 2:
            mf = None
            avail.append("mf_map_ndim")
    if mf is None and "mf_map_ndim" not in avail:
        avail.append("mf_map_missing")

    diff = None
    if difference is not None:
        diff = np.asarray(difference)
        if diff.ndim != 2:
            diff = None
    if diff is None:
        avail.append("difference_missing")

    if mf is not None and diff is not None and mf.shape != diff.shape:
        avail.append("mf_map_shape_mismatch")
        mf = None

    msk = None
    if mask is not None:
        msk = np.asarray(mask, dtype=bool)
        if mf is not None and msk.shape != mf.shape:
            avail.append("mask_shape_mismatch")
            msk = None

    # Local robust width: the same production normalization the gate
    # uses (stored sign-corrected raw MF / calibrated z).  No second scan.
    width = np.nan
    if np.isfinite(mf_raw) and np.isfinite(zcal_raw) and zcal_raw != 0.0:
        width = mf_raw / zcal_raw
    if np.isfinite(width) and width > 1e-3:
        res["mf_local_width"] = float(width)
    else:
        width = np.nan
        if mf is not None:
            avail.append("mf_width_unavailable")

    try:
        ex, ey = float(expected_xy[0]), float(expected_xy[1])
    except (TypeError, ValueError, IndexError):
        ex = ey = np.nan
    if not (np.isfinite(ex) and np.isfinite(ey)):
        avail.append("invalid_expected_xy")
    if not (np.isfinite(xpix) and np.isfinite(ypix)):
        avail.append("fit_coords_missing")

    z_expected = np.nan
    d_exp = np.nan
    if (
        mf is not None
        and diff is not None
        and np.isfinite(width)
        and np.isfinite(ex)
        and np.isfinite(ey)
        and np.isfinite(xpix)
        and np.isfinite(ypix)
    ):
        mf_exp = _bilinear_at(mf, ex, ey, msk)
        if not np.isfinite(mf_exp):
            avail.append("expected_off_support")
        elif mf_exp == 0.0:
            avail.append("no_mf_support")
        else:
            z_expected = sign * mf_exp / width
            res["mf_expected_zcal"] = float(z_expected)

        d_exp = _bilinear_at(diff, ex, ey, msk)
        if not np.isfinite(d_exp):
            avail.append("expected_diff_unsampled")

        mf_fit = _bilinear_at(mf, xpix, ypix, msk)
        fx_i, fy_i = int(round(xpix)), int(round(ypix))
        if (
            msk is not None
            and 0 <= fy_i < msk.shape[0]
            and 0 <= fx_i < msk.shape[1]
            and msk[fy_i, fx_i]
        ):
            avail.append("fit_masked")
        elif not np.isfinite(mf_fit):
            avail.append("fit_unsampled")
        elif np.isfinite(mf_raw) and not np.isclose(
            sign * mf_fit, mf_raw, atol=0.01, rtol=0.001
        ):
            # Stored mf_map_snr (already sign-corrected) disagrees with
            # the sign-adjusted map at the stored fit position -> the
            # row's map statistics belong to a different frame state.
            avail.append("stale_coords")

    if not (np.isfinite(nvalid) and nvalid >= nvalid_min):
        avail.append("insufficient_nvalid")
    if not (np.isfinite(neff) and neff >= 1.0):
        avail.append("low_neff")
    if not (np.isfinite(p_hi) and 0.0 <= p_hi <= 1.0):
        avail.append("invalid_pfalse_hi")

    reasons = list(avail)
    if avail:
        res["detection_check"] = "unavailable"
    else:
        gate = []
        if not (np.isfinite(z_expected) and z_expected >= snr_min):
            gate.append("expected_mf_weak")
        if not (np.isfinite(zcal_raw) and zcal_raw >= snr_min):
            gate.append("calibrated_mf_weak")
        if p_hi > p_cap:
            gate.append("pfalse_hi_above_cap")
        if sign * d_exp <= 0.0:
            gate.append("expected_diff_negative")
        if not is_det:
            # Never promote a non-detection, however strong the map is;
            # still describe what the map shows at the requested position.
            res["detection_check"] = "not_detected"
            reasons.extend(gate if gate else ["map_supported"])
        else:
            reasons.extend(gate)
            res["detection_check"] = "review" if gate else "supported"

    # ---- magnitude consistency ------------------------------------
    verdict = _row_text(row, "epoch_verdict").strip().lower()
    mag_psf = _row_float(row, "mag_psf")
    mag_psf_err = _row_float(row, "mag_psf_err")
    mag_ap = _row_float(row, "mag_ap")
    mag_ap_err = _row_float(row, "mag_ap_err")
    flux_psf = _row_float(row, "flux_psf")
    flux_ap = _row_float(row, "flux_ap")
    chi2 = _row_float(row, "reduced_chi2")
    zp = _row_float(row, "zp_psf")
    zp_err = _row_float(row, "zp_psf_err")
    unvalidated = _row_bool(row, "detection_unvalidated", default=None)

    if np.isfinite(mag_psf) and np.isfinite(mag_ap):
        dmag = mag_psf - mag_ap
        res["verification_dmag"] = float(dmag)
        if (
            np.isfinite(mag_psf_err)
            and mag_psf_err > 0
            and np.isfinite(mag_ap_err)
            and mag_ap_err > 0
        ):
            res["verification_dmag_ratio"] = float(
                abs(dmag) / np.hypot(mag_psf_err, mag_ap_err)
            )

    if verdict == "no_result":
        res["magnitude_check"] = "no_result"
        reasons.append("epoch_no_result")
    elif not is_det:
        res["magnitude_check"] = "not_detected"
    elif not (
        np.isfinite(mag_psf)
        and np.isfinite(mag_psf_err)
        and mag_psf_err > 0
    ):
        res["magnitude_check"] = "unavailable"
        reasons.append("psf_mag_unavailable")
    else:
        mreasons = []
        if res["detection_check"] != "supported":
            mreasons.append("detection_not_supported")
        if verdict != "ok":
            mreasons.append("epoch_degraded")
        if unvalidated is not False:
            mreasons.append("detection_unvalidated")
        if not (np.isfinite(flux_psf) and flux_psf > 0):
            mreasons.append("psf_flux_invalid")
        if not np.isfinite(chi2) or chi2 <= 0:
            mreasons.append("chi2_invalid")
        elif chi2 > chi2_max:
            mreasons.append("chi2_high")
        if not np.isfinite(zp):
            mreasons.append("zp_invalid")
        if not (np.isfinite(zp_err) and zp_err > 0):
            mreasons.append("zp_err_invalid")
        if _row_text(row, "diff_quality").strip().lower() != "pass":
            mreasons.append("diff_quality_flagged")
        if _row_text(row, "photometry_flags").strip().lower() not in (
            "",
            "nan",
            "none",
        ):
            mreasons.append("photometry_flagged")
        if inverted:
            mreasons.append("inverted_fit")
        if not (
            np.isfinite(flux_ap)
            and flux_ap > 0
            and np.isfinite(mag_ap)
            and np.isfinite(mag_ap_err)
            and mag_ap_err > 0
        ):
            mreasons.append("ap_unavailable")
        elif (
            np.isfinite(res["verification_dmag_ratio"])
            and res["verification_dmag_ratio"] > mag_tol
        ):
            mreasons.append("ap_psf_disagree")
        res["magnitude_check"] = "consistent" if not mreasons else "review"
        reasons.extend(mreasons)

    res["verification_reasons"] = "; ".join(reasons)
    return res
