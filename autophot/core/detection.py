"""Unified detection-decision logic, shared by pipeline and completeness.

The detection decision is the pipeline's selection function: it decides
which forced-photometry measurements count as detections and which become
upper limits.  Limiting-magnitude injection/recovery trials must evaluate
the *same* function, or the measured completeness answers a different
question than the one the light curve is subject to.  Both therefore call
``decide_detection`` from this module - one selection function, one source
of truth.

Injection trials cannot populate every field (they do not run the analytic
matched filter, the empirical-FAP annulus measurement, or a centroid
comparison), so the analytic rescue leg of 5b and the centroid veto (7)
structurally cannot fire there.  When the frame carries a matched-filter
significance map, trials DO populate the scan-map fields
(mf_map_snr/pfalse/zcal/...) from z_frame + z_stamp, so the map leg of 5b
and the map-FAP veto of 6 fire identically to production; frames without a
map keep the legacy behaviour.  The residual bias is NOT one-sided and
should not be quoted as strictly conservative:

  * The analytic rescue leg fires only in production, so production can
    detect a marginal real source the trial would count as missed -- that
    term alone pushes the reported limit shallower (conservative).
  * The blank-site FAP veto and centroid veto (7) fire only in production
    too, and they *remove* marginal detections the trial counts as
    recovered.  On difference images the FAP veto exists precisely to kill
    threshold-edge sources -- that term pushes the reported limit deeper
    (anti-conservative).  The map-derived halves of 5b/6 no longer
    contribute to the gap when a significance map is supplied.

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
    Re-using the vetoes here keeps a strong matched-filter statistic from
    re-promoting a row the quality gates already rejected (e.g.
    reduced_chi2 > max).  The empirical-FAP and centroid vetoes still
    apply downstream.

    Two independent evaluations of the matched-filter statistic can each
    fire the rescue, under the same quality gates:

    * Analytic leg: the per-box statistic -- mf_z_eff (chi2-deflated, or
      raw mf_snr when z_eff is unavailable) reaching the floor,
      corroborated by the prob_detect heuristic.
    * Map leg: the full-frame scan-map significance reaching its floor.
      The null-width-calibrated mf_map_zcal is used when finite, with the
      raw mf_map_snr as the fallback for rows written before the
      calibration existed.  The scan statistic carries no chi2 deflation
      or shape weight, so it must be corroborated by measured evidence --
      the upper ~68% credible bound mf_map_pfalse_hi (fallback
      mf_map_pfalse) below the empirical-FAP cap.

    Config keys (under photometry):
      detection_mf_snr_min: float (default 5.0) -- calibrated matched-
          filter significance floor (mf_z_eff when available, else mf_snr)
      detection_mf_prob_min: float (default 0.9) -- prob_detect floor
      detection_mf_map_snr_min: float (default 5.0) -- scan-map floor on
          mf_map_zcal when available, otherwise mf_map_snr
      detection_empirical_max_pfalse: float (default 0.10) -- FAP cap for
        the map leg
    """
    _mf_snr = float(output.get("mf_snr", np.nan))
    _mf_z_eff = float(output.get("mf_z_eff", np.nan))
    _mf_stat = _mf_z_eff if np.isfinite(_mf_z_eff) else _mf_snr
    _p_det = float(output.get("prob_detect", np.nan))
    _mf_min = float(det_cfg.get("detection_mf_snr_min", 5.0))
    _mf_pmin = float(det_cfg.get("detection_mf_prob_min", 0.9))
    _mf_map_min = float(det_cfg.get("detection_mf_map_snr_min", 5.0))
    _map_pf_max = float(det_cfg.get("detection_empirical_max_pfalse", 0.10))
    _mf_map_zcal = float(output.get("mf_map_zcal", np.nan))
    _mf_map_stat = (
        _mf_map_zcal
        if np.isfinite(_mf_map_zcal)
        else float(output.get("mf_map_snr", np.nan))
    )
    _mf_map_pf = float(output.get("mf_map_pfalse", np.nan))
    _mf_map_pf_hi = float(output.get("mf_map_pfalse_hi", np.nan))
    _mf_map_pf_rescue = (
        _mf_map_pf_hi if np.isfinite(_mf_map_pf_hi) else _mf_map_pf
    )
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
    _quality_ok = bool(
        np.isfinite(_flux_psf_val)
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
    if not _quality_ok:
        return False
    _analytic_leg = bool(
        np.isfinite(_mf_stat)
        and _mf_stat >= _mf_min
        and np.isfinite(_p_det)
        and _p_det >= _mf_pmin
    )
    _map_leg = bool(
        np.isfinite(_mf_map_stat)
        and _mf_map_stat >= _mf_map_min
        and np.isfinite(_mf_map_pf_rescue)
        and _mf_map_pf_rescue <= _map_pf_max
    )
    return _analytic_leg or _map_leg


def decide_detection(
    output: dict,
    det_cfg: dict,
    detection_limit: float,
    do_aperture_only: bool,
    is_inverted: bool,
    reason_out: dict | None = None,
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
       Either matched-filter leg can promote the point back: the analytic
       box statistic (mf_z_eff, raw mf_snr fallback) plus prob_detect, or
       the scan-map statistic (mf_map_zcal when available, otherwise
       mf_map_snr) corroborated by the upper credible bound on its
       measured annulus tail fraction (mf_map_pfalse_hi, falling back to
       mf_map_pfalse).  The empirical-FAP and centroid vetoes still apply.
    6. Empirical FAP veto (on empirical_p_false or the map-derived
       mf_map_pfalse; the map entry uses its lower credible bound
       mf_map_pfalse_lo when finite, so the veto fires only when even the
       uncertainty-aware lower bound exceeds the cap).
    6b. Marginal-claim corroboration: a primary-SNR detection below
       detection_mf_corroborate_snr_max must carry positive evidence
       that the image's own null rarely reproduces its scan statistic -
       mf_map_pfalse_hi (the same upper credible bound the map rescue
       leg needs) at or under detection_empirical_max_pfalse.  A claim
       whose tail interval merely straddles the cap survives criterion 6
       unresolved, not innocent; for marginal SNR the claim is otherwise
       only the photometric SNR.  Fails open when the bound is absent
       (no subtraction map, LUTRA, unpopulated trials).
    7. Centroid-offset veto (see below).

    Config keys (under photometry):
      detection_limit: float (default 3.0) -- SNR threshold
      detection_max_chi2: float (default 10.0) -- max reduced chi2
      detection_flux_consistency: bool (default True) -- PSF/AP signs
      detection_ap_fallback_ratio: float (default 1.5) -- AP SNR / threshold
      detection_mf_snr_min: float (default 5.0) -- matched-filter SNR floor
      detection_mf_prob_min: float (default 0.9) -- prob_detect floor
      detection_mf_map_snr_min: float (default 5.0) -- scan-map floor on
        mf_map_zcal when available, otherwise mf_map_snr
      detection_mf_corroborate_snr_max: float (default 5.0) -- SNR
        ceiling below which a primary detection must additionally show
        mf_map_pfalse_hi <= detection_empirical_max_pfalse

    When ``reason_out`` is supplied, it is populated with
    ``detection_reason`` (primary/rescue/veto provenance) and
    ``detection_unvalidated`` (a rescue promoted without a finite empirical
    FAP).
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
    reason = "non_detection"
    if reason_out is not None:
        reason_out["detection_reason"] = reason
        reason_out["detection_unvalidated"] = False

    # --- Criterion 1: SNR threshold ---
    is_det = bool(np.isfinite(best_snr) and best_snr >= det_thresh)
    if is_det:
        reason = "primary_snr"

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
            reason = "negative_primary_flux"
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
            reason = "bad_chi2"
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
                reason = "flux_sign_inconsistent"
                logging.info(
                    "Detection rejected: PSF flux negative (%.4f) but "
                    "AP flux positive (%.4f) -- inconsistent, likely "
                    "subtraction artifact.",
                    _flux_psf_val,
                    _flux_ap_val,
                )
            elif _flux_psf_val > 0 and _flux_ap_val < 0:
                is_det = False
                reason = "flux_sign_inconsistent"
                logging.info(
                    "Detection rejected: PSF flux positive (%.4f) but "
                    "AP flux negative (%.4f) -- inconsistent, likely "
                    "subtraction artifact.",
                    _flux_psf_val,
                    _flux_ap_val,
                )

    # --- Criterion 5: AP SNR fallback ---
    # This is a rescue for a low primary S/N only.  It must not
    # re-promote rows already rejected by flux-sign or fit-quality
    # vetoes; otherwise the fallback silently undoes the artifact gates.
    if not is_det and reason == "non_detection" and not do_aperture_only:
        ap_snr = float(output.get("snr_ap", np.nan))
        if np.isfinite(ap_snr) and ap_snr >= det_thresh * _ap_fallback_ratio:
            # Re-run the vetoes against the promoted row: the fallback is a
            # low-S/N rescue, not an override of fit-quality or artifact gates.
            _flux_psf_val = float(output.get("flux_psf", np.nan))
            _flux_ap_val = float(output.get("flux_ap", np.nan))
            _chi2 = float(output.get("reduced_chi2", np.nan))
            _vetoed = (
                (
                    _flux_consistency
                    and np.isfinite(_flux_psf_val)
                    and np.isfinite(_flux_ap_val)
                    and abs(_flux_psf_val) > 0
                    and abs(_flux_ap_val) > 0
                    and _flux_psf_val * _flux_ap_val < 0
                )
                or (np.isfinite(_chi2) and _chi2 > _max_chi2)
            )
            if (
                not _vetoed
                and np.isfinite(_flux_ap_val)
                and _flux_ap_val > 0
            ):
                is_det = True
                reason = "ap_fallback"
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
    # strong calibrated matched-filter significance with a confident
    # prob_detect rescues such points.  The empirical-FAP and centroid
    # vetoes below still apply to rescued detections.
    if not is_det and not is_inverted and not do_aperture_only:
        if matched_filter_rescue(output, det_cfg):
            is_det = True
            reason = "matched_filter_rescue"
            _mf_z_eff_log = float(output.get("mf_z_eff", np.nan))
            _mf_stat_log = (
                _mf_z_eff_log
                if np.isfinite(_mf_z_eff_log)
                else float(output.get("mf_snr", np.nan))
            )
            _mf_map_zcal_log = float(output.get("mf_map_zcal", np.nan))
            _mf_map_stat_log = (
                _mf_map_zcal_log
                if np.isfinite(_mf_map_zcal_log)
                else float(output.get("mf_map_snr", np.nan))
            )
            _mf_map_pf_hi_log = float(output.get("mf_map_pfalse_hi", np.nan))
            _mf_map_pf_log = (
                _mf_map_pf_hi_log
                if np.isfinite(_mf_map_pf_hi_log)
                else float(output.get("mf_map_pfalse", np.nan))
            )
            _mf_map_pf_name = (
                "mf_map_pfalse_hi"
                if np.isfinite(_mf_map_pf_hi_log)
                else "mf_map_pfalse"
            )
            logging.info(
                "Detection rescue: photometric SNR=%.2f missed the "
                "gate but a matched-filter leg fired -- box "
                "significance=%.2f >= %.1f (mf_z_eff preferred, raw "
                "mf_snr=%.2f) with prob_detect=%.3f >= %.2f; "
                "scan significance=%.2f >= %.1f (mf_map_zcal preferred, "
                "raw mf_map_snr=%.2f) with %s=%.4f <= %.2f; consistent "
                "positive flux (%.4f); flagging as detection.",
                best_snr,
                _mf_stat_log,
                float(det_cfg.get("detection_mf_snr_min", 5.0)),
                float(output.get("mf_snr", np.nan)),
                float(output.get("prob_detect", np.nan)),
                float(det_cfg.get("detection_mf_prob_min", 0.9)),
                _mf_map_stat_log,
                float(det_cfg.get("detection_mf_map_snr_min", 5.0)),
                float(output.get("mf_map_snr", np.nan)),
                _mf_map_pf_name,
                _mf_map_pf_log,
                float(det_cfg.get("detection_empirical_max_pfalse", 0.10)),
                float(output.get("flux_psf", np.nan)),
            )

    # --- Criterion 6: empirical false-alarm rate ---
    # The analytic matched-filter sigma ignores correlated
    # difference-image noise; empirical_p_false is the fraction
    # of blank annulus sites on THIS image whose prob_detect
    # reaches the target's value.  mf_map_pfalse is the same
    # quantity over the scan-map's fully-sampled null field; for
    # the veto its lower credible bound (mf_map_pfalse_lo) is used
    # when available, so a detection is not demoted when only binomial
    # uncertainty in the tail estimate puts the point value over the cap.
    # Veto borderline detections whose statistic is commonly
    # reproduced by this image's own noise/artifacts.  Above
    # detection_empirical_snr_max the finite trial count cannot
    # resolve small FAP anyway.
    if is_det:
        _emp_max_pf = float(det_cfg.get("detection_empirical_max_pfalse", 0.10))
        _emp_snr_hi = float(det_cfg.get("detection_empirical_snr_max", 10.0))
        # A matched-filter-rescued row can carry snr=NaN (the flux-error
        # budget never produced one); a missing SNR must fail the
        # ceiling, not bypass the veto.
        if not np.isfinite(best_snr) or best_snr <= _emp_snr_hi:
            for _p_name, _n_name in (
                ("empirical_p_false", "empirical_n_sites"),
                ("mf_map_pfalse", "mf_map_nvalid"),
            ):
                _emp_p = float(output.get(_p_name, np.nan))
                _p_label = _p_name
                if _p_name == "mf_map_pfalse":
                    # The veto is deliberately harder to fire than the
                    # point-estimate comparison: it requires the lower
                    # credible bound to exceed the cap.  Rows without the
                    # new interval columns retain the old behaviour.
                    _mf_pf_lo = float(output.get("mf_map_pfalse_lo", np.nan))
                    if np.isfinite(_mf_pf_lo):
                        _emp_p = _mf_pf_lo
                        _p_label = "mf_map_pfalse_lo"
                if np.isfinite(_emp_p) and _emp_p > _emp_max_pf:
                    is_det = False
                    reason = "empirical_fap_veto"
                    logging.info(
                        "Detection rejected: %s=%.3f > %.3f "
                        "(false-alarm gate statistic from %d null sites; "
                        "SNR=%.2f) -- noise/artifacts on this image "
                        "reproduce the signal.",
                        _p_label,
                        _emp_p,
                        _emp_max_pf,
                        int(output.get(_n_name, 0) or 0),
                        best_snr,
                    )
                    break

    # --- Criterion 6b: marginal-claim scan-map corroboration ---
    # The criterion-6 veto needs the tail fraction's lower credible
    # bound over the cap, so a claim whose interval straddles it
    # survives unresolved - the image cannot bound how often it fakes
    # the detection statistic, and the claim rests on the photometric
    # SNR alone.  For a marginal primary detection the burden flips to
    # the rescue leg's standard: positive evidence that this image
    # rarely reproduces the scan statistic (mf_map_pfalse_hi under the
    # same cap).  Verification reports the failure as
    # ``pfalse_hi_above_cap``; injection trials populate
    # mf_map_pfalse_hi through the same scan-statistic linearity as the
    # rescue legs, so the gate fires identically there, while rows with
    # no map (direct images, LUTRA, missing annulus) leave the bound
    # non-finite and the leg cannot fire.  Scoped to primary_snr: the
    # AP fallback exists for PSF-model-mismatch cases where the
    # point-source MF legitimately underestimates, and a matched-filter
    # rescue already met its own corroboration standard.
    if is_det and reason == "primary_snr" and np.isfinite(best_snr):
        # ``null`` in YAML means "default", never "disable" -- a raw
        # float() would raise and the caller's fallback would demote
        # every row to evaluation_failed.
        _cor_raw = det_cfg.get("detection_mf_corroborate_snr_max", 5.0)
        _cor_snr_max = 5.0 if _cor_raw is None else float(_cor_raw)
        if np.isfinite(_cor_snr_max) and best_snr < _cor_snr_max:
            _pf_hi = float(output.get("mf_map_pfalse_hi", np.nan))
            if np.isfinite(_pf_hi) and _pf_hi > _emp_max_pf:
                is_det = False
                reason = "mf_map_corroboration_veto"
                logging.info(
                    "Detection rejected: marginal primary claim "
                    "(SNR=%.2f < %.1f) with mf_map_pfalse_hi=%.3f > "
                    "%.3f -- the image's null field cannot bound how "
                    "often it reproduces the detection statistic, so "
                    "the claim rests on the photometric SNR alone.",
                    best_snr,
                    _cor_snr_max,
                    _pf_hi,
                    _emp_max_pf,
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
            reason = "centroid_offset_veto"
            logging.info(
                'Detection rejected: fitted centroid is %.2f" from '
                'the target (max %.2f") -- fit locked onto an '
                "offset source/artifact, not the target.",
                _sep_as,
                _max_sep_as,
            )

    if reason_out is not None:
        reason_out["detection_reason"] = reason
        reason_out["detection_unvalidated"] = bool(
            is_det
            and reason in ("ap_fallback", "matched_filter_rescue")
            and not np.isfinite(
                float(output.get("empirical_p_false", np.nan))
            )
            and not np.isfinite(
                float(output.get("mf_map_pfalse", np.nan))
            )
        )
    return is_det
