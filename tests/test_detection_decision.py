"""Regression tests for ``main._decide_detection``.

The per-image detection gate decides whether a forced-photometry row is a
detection or an upper limit.  The SN2024pba run reported genuine ~12-sigma
matched-filter signals as limiting magnitudes because the photometric SNR
was suppressed by an inflated error budget; the matched-filter rescue
(criterion 5b) recovers those rows while the false-alarm and centroid
vetoes still apply.
"""

import numpy as np
import pytest

from autophot.pipeline.main import _decide_detection


def _out(**kw):
    """Minimal output dict for _decide_detection."""
    base = {
        "snr": np.nan,
        "snr_ap": np.nan,
        "flux_psf": np.nan,
        "flux_ap": np.nan,
        "mf_snr": np.nan,
        "prob_detect": np.nan,
        "reduced_chi2": np.nan,
        "empirical_p_false": np.nan,
        "empirical_n_sites": 0,
        "separation": np.nan,
    }
    base.update(kw)
    return base


class TestDecideDetectionPrimary:
    """Conventional gates keep working unchanged."""

    def test_high_snr_positive_flux_detects(self):
        out = _out(snr=6.0, flux_psf=120.0, flux_ap=110.0)
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_low_snr_is_nondetection(self):
        out = _out(snr=1.0, flux_psf=5.0, flux_ap=4.0)
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_negative_flux_rejected(self):
        out = _out(snr=8.0, flux_psf=-80.0, flux_ap=-70.0)
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_bad_chi2_rejected(self):
        out = _out(
            snr=6.0, flux_psf=120.0, flux_ap=110.0, reduced_chi2=50.0
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_ap_fallback(self):
        out = _out(snr=2.0, snr_ap=6.0, flux_psf=4.0, flux_ap=30.0)
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_ap_fallback_does_not_rescue_sign_veto(self):
        # The fallback is only for a marginal primary S/N.  A negative
        # PSF flux with positive AP flux was already rejected as an
        # inconsistent subtraction artifact; the AP branch must not undo it.
        out = _out(snr=1.0, snr_ap=6.0, flux_psf=-50.0, flux_ap=30.0)
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_ap_fallback_does_not_rescue_bad_chi2(self):
        out = _out(
            snr=2.0,
            snr_ap=6.0,
            flux_psf=4.0,
            flux_ap=30.0,
            reduced_chi2=50.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_detection_reason_reported(self):
        reason = {}
        out = _out(snr=2.0, snr_ap=6.0, flux_psf=4.0, flux_ap=30.0)
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "ap_fallback"
        assert reason["detection_unvalidated"]

        reason = {}
        out = _out(snr=6.0, flux_psf=120.0, flux_ap=110.0)
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "primary_snr"
        assert not reason["detection_unvalidated"]


class TestDecideDetectionMfRescue:
    """Criterion 5b: strong matched-filter statistics rescue a real
    signal whose photometric SNR was crushed by systematic error terms."""

    def test_sn2024pba_epoch_rescued(self):
        # 2024-08-09 g-band: photometric SNR 1.4 from an inflated error
        # budget, but mf_snr 12.3 / prob_detect 1.0 / positive flux.
        out = _out(
            snr=1.42,
            snr_ap=2.1,
            flux_psf=88.88,
            flux_ap=95.0,
            mf_snr=12.26,
            prob_detect=1.0,
            reduced_chi2=1.3,
        )
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_rescue_needs_prob_detect(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=0.5,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_rescue_needs_mf_floor(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=3.0,
            prob_detect=1.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_rescue_uses_calibrated_mf_statistic(self):
        # mf_snr is the raw matched-filter statistic; when the
        # chi2-deflated mf_z_eff exists it is the calibrated significance
        # and must control the rescue floor.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            mf_z_eff=3.0,
            prob_detect=1.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        out["mf_z_eff"] = 6.0
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_negative_dip_never_rescued(self):
        # A deep negative residual can score a large |mf_snr|; it is a
        # noise dip or oversubtraction, not a detection.
        out = _out(
            snr=1.4,
            flux_psf=-90.0,
            flux_ap=-85.0,
            mf_snr=15.0,
            prob_detect=0.99,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_empirical_fap_still_vetoes_rescue(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=1.0,
            empirical_p_false=0.5,
            empirical_n_sites=60,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_centroid_veto_still_applies(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=1.0,
            separation=5.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_rescue_configurable(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=6.0,
            prob_detect=1.0,
        )
        assert _decide_detection(out, {}, 3.0, False, False)
        assert not _decide_detection(
            out, {"detection_mf_snr_min": 10.0}, 3.0, False, False
        )

    def test_inverted_fit_not_rescued(self):
        out = _out(
            snr=1.4,
            flux_psf=-90.0,
            flux_ap=-85.0,
            mf_snr=15.0,
            prob_detect=1.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, True)

    def test_aperture_only_skips_rescue(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=15.0,
            prob_detect=1.0,
        )
        assert not _decide_detection(out, {}, 3.0, True, False)

    def test_bad_chi2_not_rescued(self):
        # 2025-02-10 g-band: snr 4.1 passes the SNR gate outright and
        # mf_snr 20.9 is huge, but reduced_chi2=15.5 means the PSF fit
        # failed -- the quality veto stands and the rescue must not
        # re-promote the row.
        out = _out(
            snr=4.08,
            snr_ap=1.6,
            flux_psf=126.2,
            flux_ap=33.3,
            mf_snr=20.94,
            prob_detect=1.0,
            delta_chi2=438.7,
            reduced_chi2=15.52,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_inconsistent_flux_not_rescued(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=-40.0,
            mf_snr=12.0,
            prob_detect=1.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        # With the consistency check disabled the same row rescues.
        assert _decide_detection(
            out, {"detection_flux_consistency": False}, 3.0, False, False
        )

    def test_negative_delta_chi2_not_rescued(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=1.0,
            delta_chi2=-3.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)


class TestDecideDetectionMapStats:
    """Scan-map leg of the matched-filter rescue and the map-derived
    FAP veto (criterion 5b map leg + criterion 6 mf_map_pfalse)."""

    def test_map_leg_rescues(self):
        # Photometric SNR misses the gate; the per-frame significance
        # map sees the signal (mf_map_snr) and its measured annulus
        # tail fraction says this image rarely fakes it.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=0.02,
            mf_map_nvalid=4000,
            reduced_chi2=1.3,
        )
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_map_leg_needs_measured_fap(self):
        # The raw scan statistic carries no chi2 deflation or shape
        # weight, so unlike the analytic leg it must be corroborated
        # by the map's own measured tail fraction; a missing
        # mf_map_pfalse means the map leg cannot fire.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_map_leg_needs_fap_below_cap(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=0.5,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_map_leg_configurable(self):
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=6.0,
            mf_map_pfalse=0.02,
        )
        assert _decide_detection(out, {}, 3.0, False, False)
        assert not _decide_detection(
            out, {"detection_mf_map_snr_min": 10.0}, 3.0, False, False
        )

    def test_map_leg_respects_quality_gates(self):
        out = _out(
            snr=1.4,
            flux_psf=-90.0,
            flux_ap=-85.0,
            mf_map_snr=12.0,
            mf_map_pfalse=0.01,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=12.0,
            mf_map_pfalse=0.01,
            reduced_chi2=50.0,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_map_fap_vetoes_primary_detection(self):
        # A passing primary detection whose scan-map significance is
        # commonly reproduced by the image's own null field is an
        # artifact, not a detection.
        out = _out(
            snr=4.0,
            flux_psf=120.0,
            flux_ap=110.0,
            mf_map_pfalse=0.5,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_map_fap_veto_respects_snr_ceiling(self):
        out = _out(
            snr=15.0,
            flux_psf=1200.0,
            flux_ap=1100.0,
            mf_map_pfalse=0.5,
        )
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_map_floor_uses_null_width_calibrated_z(self):
        # mf_map_zcal is the per-frame calibrated scan statistic.  When
        # finite it, rather than the raw mf_map_snr, controls the floor.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_zcal=3.0,
            mf_map_pfalse=0.02,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        out["mf_map_zcal"] = 6.0
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_map_rescue_requires_upper_credible_bound(self):
        # Correlated map pixels inflate the apparent null sample.  The
        # rescue therefore uses the upper credible bound whenever the new
        # interval column is present, not the point tail fraction alone.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=0.02,
            mf_map_pfalse_hi=0.20,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        out["mf_map_pfalse_hi"] = 0.03
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_map_rescue_upper_bound_can_substitute_for_missing_point(self):
        # A missing point estimate does not bypass the cap: a finite high
        # upper bound rejects the rescue, while a finite low upper bound
        # supplies the required measured corroboration.
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=np.nan,
            mf_map_pfalse_hi=0.20,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)
        out["mf_map_pfalse_hi"] = 0.03
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_map_fap_veto_requires_lower_credible_bound_over_cap(self):
        # The veto is intentionally harder to fire than the point-value
        # comparison: binomial uncertainty must not demote a detection
        # unless even the lower credible bound exceeds the cap.
        out = _out(
            snr=4.0,
            flux_psf=120.0,
            flux_ap=110.0,
            mf_map_pfalse=0.5,
            mf_map_pfalse_lo=0.02,
        )
        assert _decide_detection(out, {}, 3.0, False, False)
        out["mf_map_pfalse_lo"] = 0.2
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_map_rescue_marks_validated(self):
        # A rescue promoted on the map leg carries a finite measured
        # FAP by construction -- it is validated, not unvalidated.
        reason = {}
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=0.02,
        )
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "matched_filter_rescue"
        assert not reason["detection_unvalidated"]

    def test_analytic_rescue_validated_by_map_fap(self):
        # The analytic leg fired but the box-FAP annulus measurement
        # is missing; the map's measured tail fraction corroborates,
        # so the rescue is not unvalidated.
        reason = {}
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=8.0,
            prob_detect=1.0,
            mf_map_pfalse=0.03,
        )
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "matched_filter_rescue"
        assert not reason["detection_unvalidated"]

    def test_nan_snr_rescue_still_empirical_fap_vetoed(self):
        # A matched-filter-rescued row can carry snr=NaN when the flux
        # error budget never produced a photometric SNR; a missing SNR
        # must fail the veto's SNR ceiling, not bypass it.
        out = _out(
            snr=np.nan,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_map_snr=8.0,
            mf_map_pfalse=0.02,
            mf_map_nvalid=4000,
            empirical_p_false=0.5,
            empirical_n_sites=60,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)

    def test_nan_snr_rescue_still_map_fap_vetoed(self):
        out = _out(
            snr=np.nan,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=1.0,
            mf_map_pfalse=0.5,
            mf_map_nvalid=4000,
        )
        assert not _decide_detection(out, {}, 3.0, False, False)


class TestDecideDetectionCorroboration:
    """Criterion 6b: a marginal primary-SNR claim needs positive
    scan-map corroboration -- the image's measured null tail must be
    bounded under the FAP cap.

    The SN2024pba 2024-07-16 r-band epoch (SNR 3.14 on a PSF fit
    collapsed to FWHM 1.3 px on a noise peak) survived every veto
    because its tail interval only straddled the cap
    (lo=0.065 < 0.10 < hi=0.150): the veto needs the lower bound over
    the cap, so the claim was emitted as a real detection while
    verification independently reported pfalse_hi_above_cap.  For a
    marginal claim the burden is the rescue leg's standard -- the
    upper credible bound must sit under the cap.
    """

    def _july16(self, **kw):
        """Column values of the false-detection epoch, overridable."""
        out = _out(
            snr=3.135966,
            snr_ap=1.633652,
            flux_psf=25.57,
            flux_ap=12.0,
            mf_snr=3.781671,
            mf_z_eff=3.781671,
            prob_detect=0.999922,
            mf_map_snr=2.327242,
            mf_map_zcal=2.210327,
            mf_map_nvalid=4000,
            mf_map_pfalse=0.092593,
            mf_map_pfalse_lo=0.065306,
            mf_map_pfalse_hi=0.150079,
            empirical_p_false=0.045455,
            empirical_n_sites=21,
            reduced_chi2=0.93,
        )
        out.update(kw)
        return out

    def test_sn2024pba_july16_false_positive_vetoed(self):
        reason = {}
        out = self._july16()
        assert not _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "mf_map_corroboration_veto"

    def test_genuine_marginal_detection_kept(self):
        # 2025-01-11 r-band, SNR 3.45: the null tail's upper bound sits
        # firmly under the cap, so the marginal claim is corroborated.
        reason = {}
        out = self._july16(
            snr=3.453873,
            mf_map_pfalse=0.000470,
            mf_map_pfalse_lo=0.003096,
            mf_map_pfalse_hi=0.032069,
        )
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "primary_snr"

    def test_corroboration_scoped_to_marginal_claims(self):
        # Above the ceiling a straddling tail interval stays a
        # criterion-6 question; this leg is only for marginal claims.
        out = self._july16(snr=6.0)
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_missing_bound_fails_open(self):
        # No scan map (direct image, LUTRA, trial without map fields):
        # the leg cannot fire.
        out = self._july16(mf_map_pfalse_hi=np.nan)
        assert _decide_detection(out, {}, 3.0, False, False)

    def test_corroboration_configurable(self):
        out = self._july16()
        assert not _decide_detection(
            out,
            {"detection_mf_corroborate_snr_max": 5.0},
            3.0,
            False,
            False,
        )
        # A ceiling at/below the detection threshold disables the leg.
        assert _decide_detection(
            out,
            {"detection_mf_corroborate_snr_max": 2.0},
            3.0,
            False,
            False,
        )

    def test_rescue_not_recorroborated(self):
        # A matched-filter rescue already met its own corroboration
        # standard; the marginal-primary leg must not re-gate it even
        # when the straddling bound is present.
        reason = {}
        out = _out(
            snr=1.4,
            flux_psf=90.0,
            flux_ap=90.0,
            mf_snr=12.0,
            prob_detect=1.0,
            mf_map_pfalse=0.02,
            mf_map_pfalse_hi=0.20,
        )
        assert _decide_detection(out, {}, 3.0, False, False, reason)
        assert reason["detection_reason"] == "matched_filter_rescue"
