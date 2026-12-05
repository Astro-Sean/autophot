"""Unified detection-decision logic, shared by pipeline and completeness.

The detection decision is the pipeline's selection function: it decides
which forced-photometry measurements count as detections and which become
upper limits.  Limiting-magnitude injection/recovery trials must evaluate
the *same* function, or the measured completeness answers a different
question than the one the light curve is subject to.  Both therefore call
``decide_detection`` from this module - one selection function, one source
of truth.

Injection trials cannot populate every field (they do not run the matched
filter, the empirical-FAP annulus measurement, or a centroid comparison),
so the rescue branches (5, 5b) and vetoes (6, 7) structurally cannot fire
there.  The residual bias is NOT one-sided and should not be quoted as
strictly conservative:

  * Rescue branches fire only in production, so production can detect a
    marginal real source the trial would count as missed -- that term
    alone pushes the reported limit shallower (conservative).
  * The FAP veto (6) and centroid veto (7) fire only in production too,
    and they *remove* marginal detections the trial counts as recovered.
    On difference images the FAP veto exists precisely to kill
    threshold-edge sources -- that term pushes the reported limit deeper
    (anti-conservative).

Which term wins is unmeasured and image-dependent; treat the reported
limit as a bound with an unquantified gap, not a guaranteed
conservative number.  Trials DO carry flux_psf/flux_ap/snr_ap/
reduced_chi2, so the chi2 veto, PSF/AP sign-consistency check, and
AP-rescue branch are exercised identically in both contexts.
"""

from __future__ import annotations

import logging

import numpy as np


def matched_filter_rescue(output: dict, det_cfg: dict) -> bool:
    """Matched-filter detection rescue predicate.

    The photometric SNR carries every error-budget term (kernel model,
    flux-scale discrepancy, subtraction quality floors), so a real signal
    can fall below the SNR gate purely because the reported error is
    inflated.  The matched-filter statistic is the detection-optimal
    quantity for a known-PSF source on a difference image and is
    insensitive to multiplicative scale systematics.

    A rescue is only credible when the matched filter is not contradicted
    by the same quality gates: positive PSF flux, PSF/AP sign agreement,
    an acceptable PSF fit, and a positive source-model chi2 improvement.
    Re-using the vetoes here keeps a strong mf_snr from re-promoting a
    row the quality gates already rejected (e.g. reduced_chi2 > max).
    The empirical-FAP and centroid vetoes still apply downstream.

    Config keys (under photometry):
      detection_mf_snr_min: float (default 5.0) -- matched-filter SNR floor
      detection_mf_prob_min: float (default 0.9) -- prob_detect floor
    """
    _mf_snr = float(output.get("mf_snr", np.nan))
    _p_det = float(output.get("prob_detect", np.nan))
    _mf_min = float(det_cfg.get("detection_mf_snr_min", 5.0))
    _mf_pmin = float(det_cfg.get("detection_mf_prob_min", 0.9))
    _flux_psf_val = float(output.get("flux_psf", np.nan))
    _flux_ap_val = float(output.get("flux_ap", np.nan))
    _chi2 = float(output.get("reduced_chi2", np.nan))
    _dchi2 = float(output.get("delta_chi2", np.nan))
    _fc_raw = det_cfg.get("detection_flux_consistency", True)
    _flux_consistency = (
        str(_fc_raw).lower() in ("true", "1", "yes")
        if not isinstance(_fc_raw, bool)
        else _fc_raw
    )
    _max_chi2 = float(det_cfg.get("detection_max_chi2", 10.0))
    return bool(
        np.isfinite(_mf_snr)
        and _mf_snr >= _mf_min
        and np.isfinite(_p_det)
        and _p_det >= _mf_pmin
        and np.isfinite(_flux_psf_val)
        and _flux_psf_val > 0
        and (not np.isfinite(_chi2) or _chi2 <= _max_chi2)
        and (not np.isfinite(_dchi2) or _dchi2 > 0)
        and not (
            _flux_consistency
            and np.isfinite(_flux_psf_val)
            and np.isfinite(_flux_ap_val)
            and abs(_flux_psf_val) > 0
            and abs(_flux_ap_val) > 0
            and _flux_psf_val * _flux_ap_val < 0
        )
    )


def decide_detection(
    output: dict,
    det_cfg: dict,
    detection_limit: float,
    do_aperture_only: bool,
    is_inverted: bool,
) -> bool:
    """Apply the detection criteria to one epoch's photometry output.

    1. SNR threshold: primary SNR (PSF preferred, AP fallback at source
       selection) must exceed detection_limit.
    2. Positive flux: the primary flux must be >0 (we are looking for a
       brightening, i.e. positive residual on the difference image).
       Inverted-fit rows flip the sign convention and skip this check.
    3. Fit quality: reduced_chi2 must be reasonable (a failed PSF model
       makes the flux unreliable).
    4. PSF/AP consistency: for detections, PSF and AP flux should agree in
       sign.  A detection where PSF is positive but AP is strongly negative
       (or vice versa) is likely a subtraction artifact.
    5. AP SNR fallback: when PSF SNR is marginal but AP SNR is clearly
       above threshold, flag as detection (AP is less sensitive to PSF
       model mismatch for faint sources).
    5b. Matched-filter rescue: the photometric SNR includes systematic
       error terms (flux-scale discrepancy, kernel model, subtraction
       quality floors) that have no bearing on whether a signal exists.
       A strong mf_snr + prob_detect promotes the point back to a
       detection; the empirical-FAP and centroid vetoes still apply.
    6. Empirical FAP veto and 7. centroid-offset veto (see below).

    Config keys (under photometry):
      detection_limit: float (default 3.0) -- SNR threshold
      detection_max_chi2: float (default 10.0) -- max reduced chi2
      detection_flux_consistency: bool (default True) -- PSF/AP signs
      detection_ap_fallback_ratio: float (default 1.5) -- AP SNR / threshold
      detection_mf_snr_min: float (default 5.0) -- matched-filter SNR floor
      detection_mf_prob_min: float (default 0.9) -- prob_detect floor
    """
    best_snr = float(output.get("snr", np.nan))
    det_thresh = float(detection_limit)
    _max_chi2 = float(det_cfg.get("detection_max_chi2", 10.0))
    _fc_raw = det_cfg.get("detection_flux_consistency", True)
    _flux_consistency = (
        str(_fc_raw).lower() in ("true", "1", "yes")
        if not isinstance(_fc_raw, bool)
        else _fc_raw
    )
    _ap_fallback_ratio = float(det_cfg.get("detection_ap_fallback_ratio", 1.5))

    # --- Criterion 1: SNR threshold ---
    is_det = bool(np.isfinite(best_snr) and best_snr >= det_thresh)

    # --- Criterion 2: Positive flux (not oversubtraction) ---
    if is_det and not is_inverted:
        _flux_psf_val = float(output.get("flux_psf", np.nan))
        _flux_ap_val = float(output.get("flux_ap", np.nan))
        # Primary flux must be positive (we're looking for a transient
        # that brightened, i.e., positive on the difference image).
        # For inverted fits, the sign is reversed so we skip this check.
        _primary_flux = _flux_psf_val if not do_aperture_only else _flux_ap_val
        if np.isfinite(_primary_flux) and _primary_flux < 0:
            is_det = False
            logging.info(
                "Detection rejected: primary flux negative (%.4f) -- "
                "likely oversubtraction or noise dip, not a real "
                "detection.",
                _primary_flux,
            )

    # --- Criterion 3: Fit quality (reduced chi2) ---
    if is_det and not do_aperture_only:
        _chi2 = float(output.get("reduced_chi2", np.nan))
        if np.isfinite(_chi2) and _chi2 > _max_chi2:
            is_det = False
            logging.info(
                "Detection rejected: reduced_chi2=%.1f > %.1f -- "
                "PSF fit quality too poor for reliable detection.",
                _chi2,
                _max_chi2,
            )

    # --- Criterion 4: PSF/AP flux consistency ---
    if is_det and _flux_consistency and not do_aperture_only:
        _flux_psf_val = float(output.get("flux_psf", np.nan))
        _flux_ap_val = float(output.get("flux_ap", np.nan))
        if (
            np.isfinite(_flux_psf_val)
            and np.isfinite(_flux_ap_val)
            and abs(_flux_psf_val) > 0
            and abs(_flux_ap_val) > 0
        ):
            # Both must be positive for a normal detection
            if _flux_psf_val < 0 and _flux_ap_val > 0:
                is_det = False
                logging.info(
                    "Detection rejected: PSF flux negative (%.4f) but "
                    "AP flux positive (%.4f) -- inconsistent, likely "
                    "subtraction artifact.",
                    _flux_psf_val,
                    _flux_ap_val,
                )
            elif _flux_psf_val > 0 and _flux_ap_val < 0:
                is_det = False
                logging.info(
                    "Detection rejected: PSF flux positive (%.4f) but "
                    "AP flux negative (%.4f) -- inconsistent, likely "
                    "subtraction artifact.",
                    _flux_psf_val,
                    _flux_ap_val,
                )

    # --- Criterion 5: AP SNR fallback ---
    if not is_det and not do_aperture_only:
        ap_snr = float(output.get("snr_ap", np.nan))
        if np.isfinite(ap_snr) and ap_snr >= det_thresh * _ap_fallback_ratio:
            # Re-check positive flux for the fallback
            _flux_ap_val = float(output.get("flux_ap", np.nan))
            if np.isfinite(_flux_ap_val) and _flux_ap_val > 0:
                is_det = True
                logging.info(
                    "Detection fallback: PSF SNR=%.2f < %.1f but AP "
                    "SNR=%.2f >= %.1f (flux_ap=%.4f > 0); flagging "
                    "as detection.",
                    best_snr,
                    det_thresh,
                    ap_snr,
                    det_thresh * _ap_fallback_ratio,
                    _flux_ap_val,
                )

    # --- Criterion 5b: matched-filter rescue ---
    # The photometric SNR carries every error-budget term
    # (kernel model, flux-scale discrepancy, subtraction
    # systematics), so a real signal can fall below the SNR
    # threshold purely because the reported error is inflated.
    # The matched-filter statistic is the detection-optimal
    # quantity for a known-PSF source on a difference image and
    # is insensitive to multiplicative scale systematics; a
    # strong mf_snr with a confident prob_detect rescues such
    # points.  The empirical-FAP and centroid vetoes below still
    # apply to rescued detections.
    if not is_det and not is_inverted and not do_aperture_only:
        if matched_filter_rescue(output, det_cfg):
            is_det = True
            logging.info(
                "Detection rescue: photometric SNR=%.2f missed the "
                "gate but matched-filter SNR=%.2f >= %.1f with "
                "prob_detect=%.3f >= %.2f and consistent positive "
                "flux (%.4f); flagging as detection.",
                best_snr,
                float(output.get("mf_snr", np.nan)),
                float(det_cfg.get("detection_mf_snr_min", 5.0)),
                float(output.get("prob_detect", np.nan)),
                float(det_cfg.get("detection_mf_prob_min", 0.9)),
                float(output.get("flux_psf", np.nan)),
            )

    # --- Criterion 6: empirical false-alarm rate ---
    # The analytic matched-filter sigma ignores correlated
    # difference-image noise; empirical_p_false is the fraction
    # of blank annulus sites on THIS image whose prob_detect
    # reaches the target's value.  Veto borderline detections
    # whose statistic is commonly reproduced by this image's own
    # noise/artifacts.  Above detection_empirical_snr_max the
    # finite trial count cannot resolve small FAP anyway.
    if is_det:
        _emp_p = float(output.get("empirical_p_false", np.nan))
        _emp_max_pf = float(det_cfg.get("detection_empirical_max_pfalse", 0.10))
        _emp_snr_hi = float(det_cfg.get("detection_empirical_snr_max", 10.0))
        if (
            np.isfinite(_emp_p)
            and np.isfinite(best_snr)
            and best_snr <= _emp_snr_hi
            and _emp_p > _emp_max_pf
        ):
            is_det = False
            logging.info(
                "Detection rejected: empirical FAP=%.3f > %.3f "
                "(blank-position prob_detect exceeds target's at "
                ">=%.0f%% of %d sites; SNR=%.2f) -- noise/"
                "artifacts on this image reproduce the signal.",
                _emp_p,
                _emp_max_pf,
                100.0 * _emp_p,
                int(output.get("empirical_n_sites", 0) or 0),
                best_snr,
            )

    # --- Criterion 7: centroid offset ---
    # Forced photometry lets the PSF fit recentre to absorb small
    # WCS/centroiding errors.  When the fitted centroid lands far from
    # the target position the fit has locked onto something else
    # (a moving object, a subtraction residual, a neighbour); the
    # measured flux is not the target's and must not be reported as
    # a target detection.
    if is_det:
        _sep_as = float(output.get("separation", np.nan))
        _max_sep_as = float(det_cfg.get("detection_max_offset_arcsec", 2.0) or 0.0)
        if _max_sep_as > 0 and np.isfinite(_sep_as) and _sep_as > _max_sep_as:
            is_det = False
            logging.info(
                'Detection rejected: fitted centroid is %.2f" from '
                'the target (max %.2f") -- fit locked onto an '
                "offset source/artifact, not the target.",
                _sep_as,
                _max_sep_as,
            )

    return is_det
