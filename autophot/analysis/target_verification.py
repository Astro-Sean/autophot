"""Diagnostic figure and pipeline orchestration for the advisory
primary-target verification implemented in ``target_checks.py``.

``plot_target_verification`` draws the three-panel difference / Scorr /
matched-filter comparison; ``run_target_verification`` wires the numeric
check and the optional figure into the per-image output.  Both are
advisory and never modify the row they report on.
"""

import logging
import os

import numpy as np
from astropy.io import fits

from .target_checks import (
    RESULT_FIELDS,
    _row_bool,
    _row_float,
    empty_result,
    verify_target,
)

__all__ = [
    "RESULT_FIELDS",
    "empty_result",
    "verify_target",
    "plot_target_verification",
    "run_target_verification",
]

logger = logging.getLogger(__name__)

_CUT_HALF = 18
_CUT_SIDE = 2 * _CUT_HALF + 1


def _robust_sigma(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 8:
        return np.nan
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def _cutout(arr, cx, cy, mask=None):
    """37x37 NaN-padded cutout centred on (cx, cy); masked pixels -> NaN."""
    out = np.full((_CUT_SIDE, _CUT_SIDE), np.nan)
    if arr is None:
        return out
    a = np.asarray(arr)
    if a.ndim != 2:
        return out
    y0, y1 = max(0, cy - _CUT_HALF), min(a.shape[0], cy + _CUT_HALF + 1)
    x0, x1 = max(0, cx - _CUT_HALF), min(a.shape[1], cx + _CUT_HALF + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    oy = y0 - (cy - _CUT_HALF)
    ox = x0 - (cx - _CUT_HALF)
    out[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = np.asarray(
        a[y0:y1, x0:x1], dtype=np.float64
    )
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.shape == a.shape:
            mcut = np.zeros_like(out)
            mcut[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = mk[y0:y1, x0:x1]
            out = np.where(mcut, np.nan, out)
    return out


def _fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def plot_target_verification(path, row, difference, scorr, mf_map,
                             expected_xy, check, *, mask=None,
                             scormeth="direct-diff"):
    """Three-panel diagnostic: difference | Scorr | MF / local width.

    37x37 native-pixel cutouts centred on the requested position, drawn
    in the shared autophot figure style: signed maps use a symmetrised
    RdBu_r scale, the requested position is marked in the transient
    marker colour and the fitted position with a cyan cross.  Panels are
    left blank rather than showing an unrelated sky patch when the
    expected position is not finite.  Advisory only - safe on missing
    products and edge positions.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    from ..core.plotting_utils import (
        PLOT_COLORS,
        apply_autophot_mplstyle,
        ransac_savefig,
    )

    path = str(path)
    apply_autophot_mplstyle()
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap = cmap.with_extremes(bad="none")

    try:
        ex, ey = float(expected_xy[0]), float(expected_xy[1])
    except (TypeError, ValueError, IndexError):
        ex = ey = np.nan
    centre_ok = np.isfinite(ex) and np.isfinite(ey)
    cx, cy = (int(round(ex)), int(round(ey))) if centre_ok else (0, 0)
    extent = (-_CUT_HALF - 0.5, _CUT_HALF + 0.5,
              -_CUT_HALF - 0.5, _CUT_HALF + 0.5)
    exp_off = (ex - cx, ey - cy) if centre_ok else (np.nan, np.nan)
    fx = _row_float(row, "xpix")
    fy = _row_float(row, "ypix")
    fit_off = (fx - cx, fy - cy) if centre_ok else (np.nan, np.nan)
    inverted = _row_bool(row, "_inverted_fit", default=False) or _row_bool(
        row, "inverted", default=False
    )

    diff_cut = _cutout(difference, cx, cy, mask) if centre_ok else None
    scorr_cut = _cutout(scorr, cx, cy, mask) if centre_ok else None
    mf_cut = _cutout(mf_map, cx, cy, mask) if centre_ok else None

    try:
        width = float(check.get("mf_local_width", np.nan))
    except (TypeError, ValueError):
        width = np.nan
    mf_cal = None
    if mf_cut is not None and np.isfinite(width) and width > 1e-3:
        mf_cal = mf_cut / width

    # Square cutout cells, sized the same way as subtraction_check so each
    # panel keeps equal aspect with tight horizontal spacing; extra bottom
    # space is reserved for the horizontal colorbars.
    ax_h = 2.9
    left, right, top, bottom = 0.055, 0.99, 0.93, 0.28
    wspace = 0.05
    fig_w = 3 * ax_h * (1 + wspace) / (right - left)
    fig_h = ax_h / (top - bottom)
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h))
    fig.subplots_adjust(
        left=left, right=right, top=top, bottom=bottom, wspace=wspace
    )

    diff_title = "Difference"
    if inverted:
        diff_title += " (inverted fit)"
    scorr_title = (
        "ZOGY Scorr" if str(scormeth).lower() == "zogy" else "Direct Scorr"
    )

    vlim = 7.0 * _robust_sigma(diff_cut)
    if not np.isfinite(vlim) or vlim <= 0:
        vlim = 7.0 * _robust_sigma(difference)
    if not np.isfinite(vlim) or vlim <= 0:
        vlim = None

    if mf_cal is not None:
        mf_panel = (mf_cal, "MF significance",
                    "MF / local width", -7.0, 7.0)
    elif mf_cut is not None:
        mlim = 7.0 * _robust_sigma(mf_cut)
        ok = np.isfinite(mlim) and mlim > 0
        mf_panel = (mf_cut, "MF significance (width unavailable)",
                    "raw MF", -mlim if ok else None, mlim if ok else None)
    else:
        mf_panel = (None, "MF significance",
                    "MF / local width", -7.0, 7.0)

    panels = [
        (diff_cut, diff_title, "Difference units",
         -vlim if vlim else None, vlim),
        (scorr_cut, scorr_title, "Score / local noise", -5.0, 5.0),
        mf_panel,
    ]

    exp_color = PLOT_COLORS.get("transient_marker", "#FF00FF")
    fit_color = PLOT_COLORS.get("matched_box", "#00CFFF")

    for ax, (data, title, clabel, vmin, vmax) in zip(axes, panels):
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_xlabel("x offset [pixel]", fontsize=9)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        if data is None or not np.isfinite(data).any():
            ax.imshow(
                np.full((_CUT_SIDE, _CUT_SIDE), np.nan),
                extent=extent, origin="lower", cmap=cmap,
                vmin=-1, vmax=1,
            )
            ax.text(0, 0, "unavailable", ha="center", va="center",
                    fontsize=10, color="0.3")
            continue
        im = ax.imshow(
            data, extent=extent, origin="lower", aspect="equal",
            cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
        )
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                            pad=0.12, fraction=0.05, shrink=1.0)
        cbar.set_label(clabel, fontsize=9)
        ax.add_patch(
            Circle(exp_off, 3.0, fill=False, edgecolor=exp_color, lw=1.0)
        )
        if np.isfinite(fit_off[0]) and np.isfinite(fit_off[1]):
            ax.plot(
                *fit_off, marker="x", color=fit_color, ms=6, mew=1.2,
                linestyle="none",
            )
    axes[0].set_ylabel("y offset [pixel]", fontsize=9)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)

    ransac_savefig(fig, path)
    plt.close(fig)
    logger.debug("Saved target verification figure: %s", path)


def run_target_verification(row, difference, mf_map, expected_xy,
                            input_yaml, header, output_csv_path, *,
                            mask=None):
    """Run the advisory check and the optional diagnostic figure.

    Returns the result dict (``RESULT_FIELDS`` keys); the figure is a
    separate failure domain - its failure is logged but never erases the
    numerical verdicts.
    """
    input_yaml = input_yaml or {}
    phot_cfg = input_yaml.get("photometry") or {}
    try:
        check = verify_target(
            row, difference, mf_map, expected_xy, phot_cfg, mask=mask
        )
    except Exception as exc:
        logger.warning("Target verification failed: %s", exc)
        check = empty_result()
        check["verification_reasons"] = "verification_error"
    logger.info(
        "Target verification: detection=%s magnitude=%s "
        "(z_expected=%.2f, dmag=%.3f, ratio=%.2f)%s",
        check["detection_check"],
        check["magnitude_check"],
        _fnum(check["mf_expected_zcal"]),
        _fnum(check["verification_dmag"]),
        _fnum(check["verification_dmag_ratio"]),
        (
            "  reasons: " + check["verification_reasons"]
            if check["verification_reasons"]
            else ""
        ),
    )

    if not (
        bool(input_yaml.get("save_cutout_plot", True))
        and bool(phot_cfg.get("plot_target_verification", True))
    ):
        return check

    try:
        scorr = None
        scor_path = header.get("DIFFSCOR") if header is not None else None
        if scor_path:
            try:
                sc_data = fits.getdata(str(scor_path), memmap=False)
            except Exception as exc:
                logger.warning(
                    "Cannot read DIFFSCOR %s: %s", scor_path, exc
                )
                sc_data = None
            if sc_data is not None:
                if np.shape(sc_data) == np.shape(difference):
                    scorr = np.asarray(sc_data)
                else:
                    logger.warning(
                        "DIFFSCOR %s shape %s != difference %s; "
                        "verification figure drawn without Scorr.",
                        scor_path, np.shape(sc_data), np.shape(difference),
                    )
        from ..core.plotting_utils import get_plot_ext

        plot_target_verification(
            os.path.join(
                os.path.dirname(str(output_csv_path)),
                "Target_Verification_"
                + str(input_yaml.get("base", "image"))
                + get_plot_ext(input_yaml),
            ),
            row,
            difference,
            scorr,
            mf_map,
            expected_xy,
            check,
            mask=mask,
            scormeth=(
                str(header.get("SCORMETH", "") or "direct-diff")
                if header is not None
                else "direct-diff"
            ),
        )
    except Exception as exc:
        logger.warning("Target verification figure failed: %s", exc)
    return check
