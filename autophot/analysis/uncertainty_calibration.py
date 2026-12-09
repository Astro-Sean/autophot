"""Empirical uncertainty calibration for AutoPhOT photometry.

Compares reported flux uncertainties to the empirical scatter observed
in injection/recovery experiments.  If the reported errors are systematically
underestimated or overestimated, a calibration factor is computed and
can be applied to correct future measurements.

The key diagnostic is the normalized residual:
    z_i = (F_measured_i - F_true_i) / sigma_F_i

For well-calibrated uncertainties, z should have:
    - mean ~ 0 (no systematic bias)
    - std ~ 1 (errors match empirical scatter)

If std(z) > 1: errors are underestimated (overconfident)
If std(z) < 1: errors are overestimated (conservative)

Scientific motivation:  Formal (optimizer-derived) errors assume the
model is perfect and the noise model is correct.  In practice, PSF
mismatch, correlated noise, and background errors inflate the true
scatter.  Empirical calibration catches these effects that formal
errors miss.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__.rsplit(".", 1)[-1])


@dataclass
class UncertaintyCalibrationResult:
    """Results of uncertainty calibration analysis.

    Attributes
    ----------
    n_sources : int
        Number of sources used for calibration.
    z_mean : float
        Mean of normalized residuals (F_meas - F_true) / sigma_F.
        Should be ~0 for unbiased measurements.
    z_std : float
        Standard deviation of normalized residuals.
        Should be ~1 for well-calibrated uncertainties.
    z_median : float
        Median of normalized residuals (resistant to outliers).
    z_mad_std : float
        MAD-based standard deviation of normalized residuals.
    calibration_factor : float
        Factor by which to multiply reported errors.
        = z_mad_std (so that calibrated z has unit scatter).
    bias_frac : float
        Systematic flux bias fraction (median of (F_meas - F_true) / F_true).
    fraction_within_1sigma : float
        Fraction of sources with |z| < 1.  Should be ~68% for Gaussian.
    fraction_within_2sigma : float
        Fraction of sources with |z| < 2.  Should be ~95% for Gaussian.
    coverage_1sigma_ok : bool
        True if 1-sigma coverage is within [0.60, 0.76] (68% +/- 8%).
    coverage_2sigma_ok : bool
        True if 2-sigma coverage is within [0.90, 0.99] (95% +/- 4%).
    errors_underestimated : bool
        True if z_std > 1.2 (errors too small by > 20%).
    errors_overestimated : bool
        True if z_std < 0.8 (errors too large by > 20%).
    passed : bool
        True if uncertainty calibration is acceptable.
    """

    n_sources: int = 0
    n_trials: int = 0
    n_invalid: int = 0
    invalid_fraction: float = np.nan
    subgroup_factor_min: float = np.nan
    subgroup_factor_max: float = np.nan
    subgroup_factor_ratio: float = np.nan
    subgroup_uniform: bool = True
    z_mean: float = np.nan
    z_std: float = np.nan
    z_median: float = np.nan
    z_mad_std: float = np.nan
    calibration_factor: float = np.nan
    bias_frac: float = np.nan
    fraction_within_1sigma: float = np.nan
    fraction_within_2sigma: float = np.nan
    coverage_1sigma_ok: bool = False
    coverage_2sigma_ok: bool = False
    fraction_within_1sigma_scaled: float = np.nan
    fraction_within_2sigma_scaled: float = np.nan
    shrink_safe: bool = False
    errors_underestimated: bool = False
    errors_overestimated: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "uncal_n_sources": self.n_sources,
            "uncal_n_trials": self.n_trials,
            "uncal_n_invalid": self.n_invalid,
            "uncal_invalid_fraction": self.invalid_fraction,
            "uncal_subgroup_factor_min": self.subgroup_factor_min,
            "uncal_subgroup_factor_max": self.subgroup_factor_max,
            "uncal_subgroup_factor_ratio": self.subgroup_factor_ratio,
            "uncal_subgroup_uniform": self.subgroup_uniform,
            "uncal_z_mean": self.z_mean,
            "uncal_z_std": self.z_std,
            "uncal_z_median": self.z_median,
            "uncal_z_mad_std": self.z_mad_std,
            "uncal_calibration_factor": self.calibration_factor,
            "uncal_bias_frac": self.bias_frac,
            "uncal_frac_1sigma": self.fraction_within_1sigma,
            "uncal_frac_2sigma": self.fraction_within_2sigma,
            "uncal_coverage_1sigma_ok": self.coverage_1sigma_ok,
            "uncal_coverage_2sigma_ok": self.coverage_2sigma_ok,
            "uncal_frac_1sigma_scaled": self.fraction_within_1sigma_scaled,
            "uncal_frac_2sigma_scaled": self.fraction_within_2sigma_scaled,
            "uncal_shrink_safe": self.shrink_safe,
            "uncal_errors_underestimated": self.errors_underestimated,
            "uncal_errors_overestimated": self.errors_overestimated,
            "uncal_passed": self.passed,
        }

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"Uncertainty Calibration: {status} ({self.n_sources} sources)",
            f"  z mean: {self.z_mean:.3f} (target: ~0)",
            f"  z std: {self.z_std:.3f} (target: ~1)",
            f"  z MAD std: {self.z_mad_std:.3f}",
            f"  Calibration factor: {self.calibration_factor:.3f}",
            f"  Bias: {self.bias_frac*100:.2f}%",
            f"  1-sigma coverage: {self.fraction_within_1sigma*100:.0f}% (target: 68%)",
            f"  2-sigma coverage: {self.fraction_within_2sigma*100:.0f}% (target: 95%)",
        ]
        if self.errors_underestimated:
            lines.append("  WARNING: Errors underestimated (z_std > 1.2)")
        if self.errors_overestimated:
            lines.append("  NOTE: Errors overestimated (z_std < 0.8)")
        if not self.subgroup_uniform:
            lines.append(
                "  WARNING: Per-S/N subgroup factors differ by "
                f"{self.subgroup_factor_ratio:.2f}x "
                f"({self.subgroup_factor_min:.2f}-"
                f"{self.subgroup_factor_max:.2f}); a single pooled factor "
                "does not describe the miscalibration."
            )
        if np.isfinite(self.invalid_fraction) and self.invalid_fraction > 0:
            lines.append(
                f"  Invalid trials: {self.n_invalid}/{self.n_trials} "
                f"({100.0 * self.invalid_fraction:.0f}%) - calibration "
                "sample may be biased toward well-behaved fits"
            )
        return "\n".join(lines)


def calibrate_uncertainties(
    flux_true: np.ndarray,
    flux_measured: np.ndarray,
    flux_error: np.ndarray,
    min_sources: int = 10,
    coverage_1sigma_range: tuple[float, float] = (0.60, 0.76),
    coverage_2sigma_range: tuple[float, float] = (0.90, 0.99),
    error_ratio_threshold: float = 0.2,
    n_trials: Optional[int] = None,
    group_min_sources: Optional[int] = None,
    max_group_factor_ratio: Optional[float] = None,
    max_invalid_fraction: Optional[float] = None,
) -> UncertaintyCalibrationResult:
    """Analyse uncertainty calibration from injection/recovery results.

    Parameters
    ----------
    flux_true : array
        True injected fluxes.
    flux_measured : array
        Measured (recovered) fluxes.
    flux_error : array
        Reported flux uncertainties.
    min_sources : int
        Minimum number of sources for reliable calibration.
    coverage_1sigma_range : (lo, hi)
        Acceptable range for 1-sigma coverage fraction.
    coverage_2sigma_range : (lo, hi)
        Acceptable range for 2-sigma coverage fraction.
    error_ratio_threshold : float
        Threshold for flagging under/overestimated errors (fractional
        deviation from unit scatter).
    n_trials : int or None
        Total injection trials the valid rows were drawn from.  When
        given, ``n_trials - n_sources`` is the count dropped on
        non-finite flux or error -- a large invalid fraction means the
        calibration sample is biased toward well-behaved fits.
    group_min_sources : int or None
        If set, split the valid sample into S/N quantile groups with at
        least this many sources each and compute a per-group MAD-std(z)
        factor.  ``subgroup_uniform`` is False when the spread across
        groups exceeds ``max_group_factor_ratio``.
    max_group_factor_ratio : float or None
        Largest allowed max/min ratio of the per-group factors.  None
        disables the uniformity gate (diagnostics still computed when
        ``group_min_sources`` is set).
    max_invalid_fraction : float or None
        If set and the invalid fraction exceeds it, ``passed`` is False:
        too much of the trial ensemble failed to produce an error for
        the pooled factor to describe the measurement.

    Returns
    -------
    UncertaintyCalibrationResult
    """
    result = UncertaintyCalibrationResult()

    ft = np.asarray(flux_true, float)
    fm = np.asarray(flux_measured, float)
    fe = np.asarray(flux_error, float)

    valid = (
        np.isfinite(ft) & np.isfinite(fm) & np.isfinite(fe)
        & (ft != 0) & (fe > 0)
    )
    n = int(valid.sum())
    result.n_sources = n
    result.n_trials = int(n_trials) if n_trials is not None else n
    result.n_invalid = max(result.n_trials - n, 0)
    if result.n_trials > 0:
        result.invalid_fraction = result.n_invalid / result.n_trials

    if n < min_sources:
        log.warning(
            "Uncertainty calibration: only %d valid sources (< %d minimum)",
            n, min_sources,
        )
        result.passed = False
        return result

    ft_v = ft[valid]
    fm_v = fm[valid]
    fe_v = fe[valid]

    # Normalized residuals
    z = (fm_v - ft_v) / fe_v

    result.z_mean = float(np.mean(z))
    result.z_std = float(np.std(z))
    result.z_median = float(np.median(z))
    result.z_mad_std = float(1.4826 * np.median(np.abs(z - np.median(z))))
    result.calibration_factor = float(result.z_mad_std) if result.z_mad_std > 0 else 1.0

    result.bias_frac = float(np.median((fm_v - ft_v) / ft_v))

    result.fraction_within_1sigma = float(np.mean(np.abs(z) < 1.0))
    result.fraction_within_2sigma = float(np.mean(np.abs(z) < 2.0))

    result.coverage_1sigma_ok = (
        coverage_1sigma_range[0] <= result.fraction_within_1sigma <= coverage_1sigma_range[1]
    )
    result.coverage_2sigma_ok = (
        coverage_2sigma_range[0] <= result.fraction_within_2sigma <= coverage_2sigma_range[1]
    )

    # Post-scaling coverage: applying the calibration factor k rescales
    # z -> z/k, so the 2-sigma coverage of the SCALED errors is the
    # fraction of raw z within +/- 2k.  When k < 1 (shrinking) this is the
    # decisive test: a uniform overestimate shrinks cleanly and coverage
    # stays high, but a compressed-core/heavy-tail mixture (structured-
    # background injection sites) fails - the core tightens while the
    # tails fall further outside the smaller errors.  Shrinking under
    # heavy tails is the harmful direction and must be refused.
    k = result.calibration_factor
    if np.isfinite(k) and k > 0:
        result.fraction_within_1sigma_scaled = float(np.mean(np.abs(z) < k))
        result.fraction_within_2sigma_scaled = float(np.mean(np.abs(z) < 2.0 * k))
    if k < 1.0:
        result.shrink_safe = bool(
            np.isfinite(result.fraction_within_2sigma_scaled)
            and result.fraction_within_2sigma_scaled >= coverage_2sigma_range[0]
        )
    else:
        # Inflating errors is the conservative direction; no tail gate needed.
        result.shrink_safe = True

    result.errors_underestimated = result.z_mad_std > (1.0 + error_ratio_threshold)
    result.errors_overestimated = result.z_mad_std < (1.0 - error_ratio_threshold)

    # S/N-stratified subgroup check: a single pooled factor is only an
    # adequate description when the per-group factors agree.  Groups are
    # quantile bins on the trial S/N proxy |F_true|/sigma_F.
    if group_min_sources is not None and n >= 2 * int(group_min_sources):
        snr_proxy = np.abs(ft_v) / fe_v
        n_groups = min(3, n // int(group_min_sources))
        if n_groups >= 2:
            edges = np.quantile(
                snr_proxy, np.linspace(0.0, 1.0, n_groups + 1)
            )
            edges[0], edges[-1] = -np.inf, np.inf
            gfac = []
            for gi in range(n_groups):
                sel = (snr_proxy >= edges[gi]) & (snr_proxy < edges[gi + 1])
                if gi == n_groups - 1:
                    sel = sel | (snr_proxy == edges[gi + 1])
                zg = z[sel]
                if zg.size >= int(group_min_sources):
                    gfac.append(1.4826 * np.median(np.abs(zg - np.median(zg))))
            gfac = np.asarray(gfac, dtype=float)
            gfac = gfac[np.isfinite(gfac) & (gfac > 0)]
            if gfac.size >= 2:
                result.subgroup_factor_min = float(np.min(gfac))
                result.subgroup_factor_max = float(np.max(gfac))
                result.subgroup_factor_ratio = float(
                    result.subgroup_factor_max / result.subgroup_factor_min
                )
                if max_group_factor_ratio is not None:
                    result.subgroup_uniform = bool(
                        result.subgroup_factor_ratio <= float(max_group_factor_ratio)
                    )

    result.passed = (
        result.coverage_1sigma_ok
        and result.coverage_2sigma_ok
        and abs(result.z_median) < 0.5  # No severe bias
        and not result.errors_underestimated
        and result.subgroup_uniform
        and (
            max_invalid_fraction is None
            or not np.isfinite(result.invalid_fraction)
            or result.invalid_fraction <= float(max_invalid_fraction)
        )
    )

    return result


def apply_calibration(
    flux_error: np.ndarray | float,
    calibration_factor: float,
) -> np.ndarray | float:
    """Apply uncertainty calibration factor to reported errors.

    Parameters
    ----------
    flux_error : array or float
        Reported flux uncertainties.
    calibration_factor : float
        Factor from ``UncertaintyCalibrationResult.calibration_factor``.
        Typically > 1 if errors were underestimated.

    Returns
    -------
    Calibrated uncertainties (flux_error * calibration_factor).
    """
    if not np.isfinite(calibration_factor) or calibration_factor <= 0:
        log.warning(
            "Invalid calibration factor %.3f; returning uncalibrated errors",
            calibration_factor,
        )
        return flux_error
    return flux_error * calibration_factor


def scale_error_columns(
    df,
    factor: float,
    method: str,
    filt: str,
) -> list[str]:
    """Scale a photometry row's error columns by an empirical factor in place.

    The injection/recovery calibration factor applies to the *measurement*
    error only, so flux and instrumental-magnitude errors scale linearly
    while calibrated magnitude errors grow by the quadrature delta

        mag_err^2  ->  mag_err^2 + (factor^2 - 1) * inst_err^2

    which leaves the zeropoint/systematic terms untouched (they are not
    exercised by same-image injections).

    Parameters
    ----------
    df : DataFrame
        Photometry table to update in place (typically the 1-row target table).
    factor : float
        Calibration factor (``UncertaintyCalibrationResult.calibration_factor``).
    method : str
        Recovery method the factor was measured with: "PSF"/"EMCEE"/"MCMC"
        scale the PSF-fit columns, "AP" scales the aperture columns.
    filt : str
        Image filter name used in the calibrated-magnitude column names
        (``{filt}_PSF_err``, ``inst_{filt}_PSF_err``, ...).

    Returns
    -------
    list of str
        Names of the columns that were modified.
    """
    if df is None or len(df) == 0:
        return []
    f = float(factor)
    if not np.isfinite(f) or f <= 0 or np.isclose(f, 1.0):
        return []

    psf_family = str(method).strip().upper() in ("PSF", "EMCEE", "MCMC")
    filt = str(filt)
    scaled: list[str] = []

    def _num(col: str) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(float)

    def _scale(col: str, factor=None) -> None:
        if col in df.columns:
            fac = f if factor is None else factor
            df[col] = _num(col) * fac
            scaled.append(col)

    # The calibration factor k is measured against the *exercised* error
    # component (``*_err_stat``: fitter noise + empirical noise factor).
    # Terms the injection trials do not exercise -- PSF-model fraction,
    # kernel-model fraction, flux-scale discrepancy, LPI infill -- live
    # only in the sys-inclusive ``*_err`` columns and must be preserved,
    # not multiplied by k.  For each (total, stat) pair the rescaled total
    # is sqrt((k*stat)^2 + max(total^2 - stat^2, 0)); without a stat column
    # the old linear scaling is the only option.
    def _scale_mixed(total_col: str, stat_col: str | None):
        if total_col not in df.columns:
            return None
        total = _num(total_col)
        if stat_col is not None and stat_col in df.columns:
            stat = _num(stat_col)
            sys_var = np.clip(total**2 - stat**2, 0.0, None)
            new_total = np.where(
                np.isfinite(total) & np.isfinite(stat),
                np.sqrt(stat**2 * f**2 + sys_var),
                total * f,
            )
            df[stat_col] = np.where(
                np.isfinite(stat), stat * f, stat
            )
            scaled.append(stat_col)
        else:
            new_total = total * f
        df[total_col] = new_total
        scaled.append(total_col)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                np.isfinite(total) & (total > 0) & np.isfinite(new_total),
                new_total / total,
                f,
            )
        return ratio

    if psf_family:
        primary = _scale_mixed("flux_PSF_err", "flux_PSF_err_stat")
        ratio_normal = _scale_mixed(
            "flux_PSF_err_normal", "flux_PSF_err_normal_stat"
        )
        ratio_inv = _scale_mixed(
            "flux_PSF_err_inverted", "flux_PSF_err_inverted_stat"
        )
    else:
        primary = _scale_mixed("flux_AP_err", "flux_AP_err_stat")
        ratio_normal = None
        ratio_inv = _scale_mixed("flux_AP_err_inverted", None)

    inst_col = f"inst_{filt}_{'PSF' if psf_family else 'AP'}_err"
    cal_col = f"{filt}_{'PSF' if psf_family else 'AP'}_err"

    # Calibrated magnitude error: grow only the instrumental measurement
    # term exercised by the injections.  When the inst column also carries
    # systematic terms, estimate its stat component via stat/total of the
    # primary flux pair so the added variance is (f^2-1)*inst_stat^2.
    # inst_err must be read BEFORE the column is rescaled below.
    if inst_col in df.columns and cal_col in df.columns:
        inst_err = _num(inst_col).copy()
        cal_err = _num(cal_col)
        inst_stat = inst_err
        stat_pair = (
            "flux_PSF_err_stat" if psf_family else "flux_AP_err_stat"
        )
        total_pair = "flux_PSF_err" if psf_family else "flux_AP_err"
        if (
            primary is not None
            and stat_pair in df.columns
            and total_pair in df.columns
        ):
            # stat column was already rescaled above; undo f to recover the
            # original stat fraction of the pre-scaling total.
            stat_pre = _num(stat_pair) / f
            tot_pre = np.where(
                np.isfinite(primary) & (primary > 0),
                _num(total_pair) / primary,
                np.nan,
            )
            frac = np.where(
                np.isfinite(stat_pre) & np.isfinite(tot_pre) & (tot_pre > 0),
                stat_pre / tot_pre,
                1.0,
            )
            inst_stat = inst_err * np.clip(frac, 0.0, 1.0)
        new_err = np.sqrt(
            np.clip(cal_err**2 + (f**2 - 1.0) * inst_stat**2, 0.0, None)
        )
        df[cal_col] = new_err
        scaled.append(cal_col)

    # inst mag err is proportional to 1/SNR, i.e. to the flux error: it
    # scales by the same per-row ratio as its flux column so embedded
    # systematic terms are preserved rather than multiplied by k.
    _scale(inst_col, primary)
    if psf_family:
        _scale(f"inst_{filt}_PSF_normal_err", ratio_normal)
        _scale("inst_inverted_err", ratio_inv)

    if not psf_family:
        # Aperture SNR columns are flux/error ratios: scale inversely.
        for col in ("SNR", "SNR_AP_inverted"):
            if col in df.columns:
                df[col] = _num(col) / (primary if primary is not None else f)
                scaled.append(col)

    return scaled
