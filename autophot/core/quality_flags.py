"""Unified quality flag system for AutoPhOT photometry.

Provides a composable bitmask that distinguishes all failure modes
identified in the photometry pipeline.  This does NOT replace existing
flags (photutils flags, is_detection); it provides
an additional structured field that unifies them.

Flag bits are organised into sections:
  0x0000_0001 - 0x0000_00FF: Data/validation flags
  0x0000_0100 - 0x0000_FFFF: PSF flags
  0x0001_0000 - 0x00FF_FFFF: Fitting flags
  0x0100_0000 - 0xFFFF_FFFF: Pipeline/calibration flags

Scientific motivation:  A single ``quality_flags`` integer lets downstream
consumers (light-curve code, automated pipelines, users) quickly assess
measurement quality without parsing multiple independent flag systems.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntFlag, auto
from typing import Iterable, Optional


class QualityFlag(IntFlag):
    """Composable quality flags for photometric measurements.

    Use ``QualityFlag.OK`` for a clean measurement.  Multiple flags can
    be combined: ``QualityFlag.LOW_SN | QualityFlag.CROWDED``.

    The ``is_fatal()`` method returns True for flags that indicate the
    measurement should not be trusted at all.
    """

    OK = 0

    # ---- Data / validation (0x01 - 0xFF) ----
    NON_FINITE_PIXELS = auto()        # Non-finite pixels in fitting region
    HIGH_MASK_FRACTION = auto()       # > 20% of pixels masked
    EDGE_PROXIMITY = auto()           # Source near image boundary
    SATURATED = auto()                # Source is saturated or in non-linear regime
    BAD_BACKGROUND = auto()           # Background estimation unreliable

    # ---- PSF (0x100 - 0xFFFF) ----
    PSF_FEW_STARS = 1 << 8            # Too few PSF stars for reliable model
    PSF_POOR_FIT = 1 << 9             # PSF held-out validation failed
    PSF_SPATIAL_VARIATION = 1 << 10   # Significant PSF variation across field
    PSF_UNDERSAMPLED = 1 << 11        # PSF built from undersampled data
    PSF_MODEL_MISMATCH = 1 << 12      # Residuals indicate PSF model mismatch
    PSF_DEFECT_POOL = 1 << 13         # PSF-star pool appeared defect-dominated
                                      # (hot-pixel/CR locus; ensemble-relative
                                      # vetoes cannot see it)

    # ---- Fitting (0x10000 - 0xFFFFFF) ----
    LOW_SN = 1 << 16                  # S/N below detection threshold
    OPTIMIZER_NON_CONVERGENCE = 1 << 17  # Optimizer did not converge
    MCMC_NON_CONVERGENCE = 1 << 18    # MCMC did not converge (R-hat > 1.1)
    MCMC_LOW_ESS = 1 << 19            # MCMC effective sample size too low
    PARAMETER_AT_BOUND = 1 << 20      # Fitted parameter hit boundary
    SUSPICIOUS_RESIDUALS = 1 << 21    # Residuals show structure (high chi2)
    CROWDED = 1 << 22                 # Source is blended/crowded
    NEGATIVE_FLUX = 1 << 23           # Fitted flux is negative
    MCMC_FALLBACK = 1 << 24           # MCMC fell back to deterministic fit
    POSTERIOR_DEGENERACY = 1 << 25    # Strong parameter degeneracy detected

    # ---- Pipeline / calibration (0x1000000+) ----
    NO_ZEROPOINT = 1 << 26            # No zeropoint available
    ZEROPOINT_FEW_STARS = 1 << 27     # Too few stars for zeropoint
    DETECTION_UNVALIDATED = 1 << 28   # Detection rescue lacked an empirical null
    SUBTRACTION_TARGET_RISK = 1 << 29 # Subtraction-side residual/defect/ban
                                      # indicator local to the target
    ALIGNMENT_POOR = 1 << 30          # Template/difference-image quality poor
    # Bit 31 reserved (sign bit in some contexts)

    # ---- Convenience groupings ----
    @classmethod
    def fatal_flags(cls) -> "QualityFlag":
        """Flags that indicate the measurement should not be trusted."""
        return (
            cls.SATURATED
            | cls.PSF_POOR_FIT
            | cls.OPTIMIZER_NON_CONVERGENCE
            | cls.MCMC_NON_CONVERGENCE
            | cls.NEGATIVE_FLUX
        )

    @classmethod
    def degraded_flags(cls) -> "QualityFlag":
        """Flags that indicate degraded but potentially usable quality."""
        return (
            cls.LOW_SN
            | cls.HIGH_MASK_FRACTION
            | cls.EDGE_PROXIMITY
            | cls.BAD_BACKGROUND
            | cls.PSF_FEW_STARS
            | cls.PSF_SPATIAL_VARIATION
            | cls.PSF_UNDERSAMPLED
            | cls.PSF_MODEL_MISMATCH
            | cls.PSF_DEFECT_POOL
            | cls.MCMC_LOW_ESS
            | cls.PARAMETER_AT_BOUND
            | cls.SUSPICIOUS_RESIDUALS
            | cls.CROWDED
            | cls.MCMC_FALLBACK
            | cls.POSTERIOR_DEGENERACY
            | cls.NO_ZEROPOINT
            | cls.ZEROPOINT_FEW_STARS
            | cls.DETECTION_UNVALIDATED
            | cls.SUBTRACTION_TARGET_RISK
            | cls.ALIGNMENT_POOR
        )

    def is_fatal(self) -> bool:
        """True if any fatal flag is set."""
        return bool(self & self.fatal_flags())

    def is_degraded(self) -> bool:
        """True if any degraded flag is set (but no fatal flags)."""
        return bool(self & self.degraded_flags()) and not self.is_fatal()

    def is_ok(self) -> bool:
        """True if no flags are set (clean measurement)."""
        return self == QualityFlag.OK

    def flag_names(self) -> list[str]:
        """Return list of flag names that are set."""
        names = []
        for member in QualityFlag:
            if member == QualityFlag.OK:
                continue
            if self & member:
                names.append(member.name)
        return names

    def to_dict(self) -> dict:
        """Return a dictionary representation for serialization."""
        return {
            "quality_flags": int(self),
            "quality_status": (
                "fatal" if self.is_fatal()
                else "degraded" if self.is_degraded()
                else "ok"
            ),
            "quality_flag_names": self.flag_names(),
        }


# ---------------------------------------------------------------------------
# Mapping from existing pipeline flags to QualityFlag
# ---------------------------------------------------------------------------

def from_photutils_flags(flags: int) -> QualityFlag:
    """Map photutils PSF photometry flags to QualityFlag.

    photutils >=3.1 flag registry (photutils.psf.flags.PSF_FLAGS):
    - 1 n_pixels_fit_partial: fitted fewer pixels than the fit region
    - 2 position_outside_image
    - 4 non_positive_flux
    - 8 no_convergence
    - 16 no_covariance (no QualityFlag equivalent; left unmapped)
    - 32 parameter_near_bound
    - 64 no_overlap
    - 128 fully_masked
    - 256 too_few_pixels
    - 512 non_finite_position
    - 1024 non_finite_flux
    - 2048 non_finite_local_bkg
    - 4096 position_outside_fit_region
    """
    qf = QualityFlag.OK
    if flags & 8:
        qf |= QualityFlag.OPTIMIZER_NON_CONVERGENCE
    if flags & 32:
        qf |= QualityFlag.PARAMETER_AT_BOUND
    if flags & 4:
        qf |= QualityFlag.NEGATIVE_FLUX
    if flags & (512 | 1024):
        qf |= QualityFlag.NON_FINITE_PIXELS
    if flags & 2048:
        qf |= QualityFlag.BAD_BACKGROUND
    if flags & (128 | 256):
        qf |= QualityFlag.HIGH_MASK_FRACTION
    # position_outside_fit_region usually means the fit walked onto a
    # neighbour; the remaining edge bits mark sources clipped by the frame.
    if flags & 4096:
        qf |= QualityFlag.CROWDED
    if flags & (1 | 2 | 64):
        qf |= QualityFlag.EDGE_PROXIMITY
    return qf


def from_snr(snr: float, detection_limit: float = 3.0) -> QualityFlag:
    """Map S/N to quality flag."""
    # A NaN S/N is not a valid measurement: without this guard the comparison
    # ``NaN < limit`` is False and the row is flagged OK.
    if snr is None or not np.isfinite(snr):
        return QualityFlag.LOW_SN
    if snr < detection_limit:
        return QualityFlag.LOW_SN
    return QualityFlag.OK


def from_chi2(reduced_chi2: float, threshold: float = 5.0) -> QualityFlag:
    """Map reduced chi-squared to quality flag."""
    # A non-finite chi-squared must not pass as OK (``NaN > threshold`` is
    # False).
    if reduced_chi2 is None or not np.isfinite(reduced_chi2):
        return QualityFlag.SUSPICIOUS_RESIDUALS
    if reduced_chi2 > threshold:
        return QualityFlag.SUSPICIOUS_RESIDUALS
    return QualityFlag.OK


def from_mcmc_diagnostics(
    rhat: float | None = None,
    n_eff: float | None = None,
    acc_frac: float | None = None,
    converged: bool | None = None,
) -> QualityFlag:
    """Map MCMC convergence diagnostics to quality flags.

    Parameters
    ----------
    rhat : float
        Gelman-Rubin R-hat statistic.  Should be < 1.1 for convergence.
    n_eff : float
        Effective sample size.  Should be > 100 for reliable posteriors.
    acc_frac : float
        Acceptance fraction.  Should be in [0.15, 0.8] for emcee.
    converged : bool
        Explicit convergence flag from the sampler.
    """
    qf = QualityFlag.OK
    if converged is False:
        qf |= QualityFlag.MCMC_NON_CONVERGENCE
    if rhat is not None and np.isfinite(rhat) and rhat > 1.1:
        qf |= QualityFlag.MCMC_NON_CONVERGENCE
    if n_eff is not None and np.isfinite(n_eff) and n_eff < 100:
        qf |= QualityFlag.MCMC_LOW_ESS
    if acc_frac is not None and np.isfinite(acc_frac):
        if acc_frac < 0.15 or acc_frac > 0.8:
            qf |= QualityFlag.MCMC_NON_CONVERGENCE
    return qf


import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# Per-epoch aggregation
# ---------------------------------------------------------------------------

def _coerce_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def aggregate_epoch_flags(
    out: Mapping,
    *,
    fitter_flags: Optional[int] = None,
    photometry_flags: Iterable[str] = (),
) -> "QualityFlag":
    """Combine per-epoch verdicts into a single ``QualityFlag`` bitmask.

    Gates fall into two classes:

    - ``claimed-measurement gates`` (``LOW_SN``, ``SUSPICIOUS_RESIDUALS``,
      ``NEGATIVE_FLUX``): applied only when ``out["is_detection"]`` is
      true.  On non-detections the product is the limiting magnitude, not
      the flux; a low or negative forced flux there is the expected noise
      realisation, not a defect - flagging it would mark routine upper
      limits as fatal and teach consumers to drop the designed product.
    - ``structural gates`` (fitter flags, mask fraction, background,
      zeropoint availability, subtraction quality): applied
      to every row, because they compromise the upper limit as much as a
      detection.

    Missing inputs are skipped (that aspect cannot be assessed); present
    but non-finite inputs keep the pessimistic semantics inside the
    ``from_*`` helpers.
    """
    qf = QualityFlag.OK

    if fitter_flags is not None:
        try:
            qf |= from_photutils_flags(int(fitter_flags))
        except (TypeError, ValueError):
            pass

    if out.get("is_detection"):
        try:
            thr = float(
                out.get(
                    "detection_limit",
                    out.get("detection_snr_limit", 3.0),
                )
            )
        except (TypeError, ValueError):
            thr = 3.0
        if not np.isfinite(thr):
            thr = 3.0
        qf |= from_snr(
            _coerce_float(out.get("snr")), detection_limit=thr
        )
        chi2 = _coerce_float(out.get("reduced_chi2"))
        # Only gate on chi2 when an LSQ chi2 exists: the MCMC/Poisson
        # fitters legitimately produce no LSQ metrics.
        if np.isfinite(chi2):
            qf |= from_chi2(chi2)
        for fc in ("flux_psf", "flux_ap"):
            fv = _coerce_float(out.get(fc))
            if np.isfinite(fv) and fv <= 0:
                qf |= QualityFlag.NEGATIVE_FLUX
                break
        if bool(out.get("detection_unvalidated")):
            qf |= QualityFlag.DETECTION_UNVALIDATED

    tmf = _coerce_float(out.get("target_mask_frac"))
    if np.isfinite(tmf) and tmf > 0.2:
        qf |= QualityFlag.HIGH_MASK_FRACTION
    if "target_annulus_mask_gt50" in set(photometry_flags or ()):
        qf |= QualityFlag.BAD_BACKGROUND
    if bool(out.get("background_fallback")) or bool(
        out.get("background_sparse_nodes")
    ):
        qf |= QualityFlag.BAD_BACKGROUND
    resid_ratio = _coerce_float(out.get("background_residual_ratio"))
    if np.isfinite(resid_ratio) and (resid_ratio > 1.5 or resid_ratio < 0.5):
        qf |= QualityFlag.BAD_BACKGROUND
    zp_finite = any(
        np.isfinite(_coerce_float(out.get(zk))) for zk in ("zp_psf", "zp_ap")
    )
    if not zp_finite:
        qf |= QualityFlag.NO_ZEROPOINT
    if str(out.get("diff_quality") or "") in ("downgrade", "fail"):
        qf |= QualityFlag.ALIGNMENT_POOR
    # The ePSF build's defect-dominance diagnostic is structural: a pool
    # piled at the FWHM floor means the model may be fit to defect
    # cutouts regardless of what the delivered fit residuals show.
    # ``== True`` rather than bool(): a NaN/None column value must not
    # read as defect-dominated (bool(nan) is True).
    if out.get("psf_pool_defect_dominated") == True:
        qf |= QualityFlag.PSF_DEFECT_POOL
    # Subtraction-stage target-local verdicts: elevated/structured annulus
    # residuals, a convolved-side defect inside the kernel footprint, or a
    # verifiably incomplete prior-ban at the target.
    if set(photometry_flags or ()) & {
        "target_subtraction_resid_hot",
        "target_subtraction_resid_asym",
        "target_subtraction_resid_peak",
        "target_subtraction_resid_line",
        "target_convd_defect_within_kernel",
        "target_exposed_in_kernel_solve",
        "subtraction_prior_ban_incomplete",
        "scorr_resid_failed",
        "scorr_variance_failed",
    }:
        qf |= QualityFlag.SUBTRACTION_TARGET_RISK
    return qf


# ---------------------------------------------------------------------------
# Per-epoch verdict (compound-degradation accounting)
# ---------------------------------------------------------------------------

def count_flag_bits(flags_value) -> int:
    """Number of set bits in a ``quality_flags`` value; NaN/invalid -> 0."""
    try:
        v = int(flags_value)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(_coerce_float(flags_value)):
        return 0
    return len(QualityFlag(v).flag_names())


def compute_epoch_verdict(
    quality_flags_value,
    *,
    is_detection=None,
    psf_relaxed_cuts: int = 0,
    max_degradations: int = 8,
) -> tuple:
    """Compound-degradation verdict for one epoch.

    ``quality_flags`` counts the failure modes that reach the bitmask;
    ``psf_relaxed_cuts`` counts ePSF vetting cuts skipped/relaxed to keep
    the pool (PSFNCUTR in the PSF FITS header) - these relaxations never
    enter the bitmask, so the sum is the per-epoch degradation load.

    Verdicts:

    - ``"no_result"``: the epoch should not be consumed as a measurement
      at all.  Triggered by (a) a fatal flag on a claimed detection, or
      (b) a degradation load at/above ``max_degradations`` regardless of
      detection status - the latter is the compound-failure case where
      correlated gate relaxations defeat the per-gate flags.
    - ``"degraded"``: usable with caution (any flag or any relaxed cut).
      On non-detections a fatal fitter flag lands here rather than
      ``no_result`` because the delivered product is the upper limit,
      which the failed target fit does not produce.
    - ``"ok"``: nothing flagged.
    - ``"unknown"``: ``quality_flags`` itself is missing/non-finite, so
      the load cannot be assessed; a CSV truncation or aggregation
      failure must not read as a clean epoch.

    Returns ``(verdict, degradation_count)``; the count is NaN when the
    bitmask is missing.
    """
    flags_f = _coerce_float(quality_flags_value)
    if not np.isfinite(flags_f):
        return "unknown", np.nan
    qf = QualityFlag(int(flags_f))
    n_load = len(qf.flag_names()) + int(psf_relaxed_cuts or 0)
    if n_load >= int(max_degradations):
        return "no_result", n_load
    if bool(is_detection) and qf.is_fatal():
        return "no_result", n_load
    if n_load > 0:
        return "degraded", n_load
    return "ok", n_load
