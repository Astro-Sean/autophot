"""
Centralized plotting utilities for consistent figure formatting across autophot.
Color scheme follows Plante & Cushman (2020), "Choosing color palettes for
scientific figures" (Res Pract Thromb Haemost, doi:10.1002/rth2.12308): a
small designed palette (the RPTH palette) reused consistently across all
figures, extended with tints/shades of the core hues where extra categories
are needed, and high lightness contrast for colorblind accessibility.
"""

import os

import numpy as np
from typing import Optional, Union

HEADLESS_PLOTS_ENV = "AUTOPHOT_HEADLESS_PLOTS"


def force_headless_plots():
    """Declare this process non-interactive for plotting.

    Set at pipeline entry so no code path in the per-image work can pop a
    GUI window, even if a ``show=True`` flag leaks into a plot call.
    Inherited by subprocesses.
    """
    os.environ[HEADLESS_PLOTS_ENV] = "1"


def interactive_display_allowed() -> bool:
    """True unless the pipeline has declared this process headless."""
    return os.environ.get(HEADLESS_PLOTS_ENV, "") != "1"

# RPTH palette (Plante & Cushman 2020, Table 1) plus derived swatches.
# The paper recommends pairing a base color with swatches of that color
# (e.g. navy + sky blue) rather than unrelated hues, so the extra named
# shades below are tints/shades of the six core colors.
RPTH = {
    'blue':          '#003366',  # RPTH Blue (navy)
    'medium_blue':   '#005CAB',  # RPTH Medium Blue
    'light_blue':    '#DCEEF3',  # RPTH Light Blue
    'red':           '#E31B23',  # RPTH Red
    'accent_yellow': '#FFC325',  # RPTH Accent Yellow
    'cool_gray':     '#E6F1EE',  # RPTH Cool Gray
    # Derived swatches
    'sky_blue':      '#5B9BD5',  # mid swatch between medium and light blue
    'steel':         '#8FA9BD',  # light steel swatch (shading / error bands)
    'deep_yellow':   '#D9A020',  # shaded accent yellow, readable on white
    'sage':          '#4E857B',  # deep shade of the cool-gray family
    'deep_sage':     '#35655E',  # darker sage swatch (pair partner for 'sage')
    'deep_red':      '#8F1D22',  # shaded red (secondary rejection/limit roles)
    'slate':         '#4E5B7A',  # desaturated navy swatch
    'deep_gray':     '#8C9B97',  # shaded cool gray (error bars, neutrals)
    'faint_gray':    '#B9CCC7',  # light cool-gray swatch (background data)
}

# Named-hue lookup (replaces the old Okabe-Ito palette).  All hues are RPTH
# colors or swatches; 'green'/'red' aliases included because limits.py
# requests them.
OKABE_ITO = {
    'orange':          '#D9A020',
    'sky_blue':        '#5B9BD5',
    'bluish_green':    '#4E857B',
    'green':           '#4E857B',
    'yellow':          '#FFC325',
    'blue':            '#005CAB',
    'navy':            '#003366',
    'vermilion':       '#E31B23',
    'red':             '#8F1D22',
    'reddish_purple':  '#4E5B7A',
    'gray':            '#8C9B97',
}

# Simplified scientific palette for main data categories
SCIENTIFIC_PALETTE = {
    'all_sources': '#B9CCC7',  # Faint cool gray for background/all data
    'inliers': '#005CAB',  # RPTH medium blue for good data points
    'outliers': '#E31B23',  # RPTH red for rejected points
    'fit': '#000000',  # Black for fit lines
    'robust': '#4E857B',  # Sage swatch for vetted/kept candidates
    'error_region': '#000000',  # Black with alpha for error regions
}

# Per-plot inlier primary colors - each RANSAC plot type gets a distinct color
# drawn from the RPTH palette/swatches.  Dark-mid lightness inliers contrast
# strongly with the red outliers per the paper's accessibility guidance.
RANSAC_PLOT_COLORS = {
    'zeropoint_ap':      '#005CAB',  # Medium blue   - Zeropoint scatter, aperture
    'zeropoint_psf':     '#009E73',  # Green         - Zeropoint scatter, PSF
    'zeropoint_hist_ap': '#005CAB',  # Medium blue   - Zeropoint histogram, aperture
    'zeropoint_hist_psf':'#009E73',  # Green         - Zeropoint histogram, PSF
    'color_term':        '#D9A020',  # Deep yellow   - Color-term polynomial plot
    'color_term_piece':  '#5B9BD5',  # Sky blue      - Piecewise color-term plot
    'linearity':         '#4E857B',  # Sage          - Linearity check plot
    'flux_comparison':   '#5B9BD5',  # Sky blue      - Template flux comparison plot
    'alignment':         '#5B9BD5',  # Sky blue      - Pre-SCAMP alignment match plot
    'outliers':          '#E31B23',  # RPTH red      - Outliers (all plots)
    'fit':               '#000000',  # Black         - Fit lines (all plots)
    'error_band':        '#8FA9BD',  # Steel swatch  - Error shading (all plots)
}

# Divergent color palette for source check plots
# Blue-white-red divergent scheme (both endpoints from the RPTH palette):
# blue = negative deviation, white = neutral, red = positive deviation
DIVERGENT_PALETTE = {
    'negative': '#005CAB',  # RPTH medium blue for negative deviations
    'neutral': '#FFFFFF',  # White for neutral/center
    'positive': '#E31B23',  # RPTH red for positive deviations
    # Source-check marker colors - RPTH hues for readability on images
    'target': '#E31B23',    # RPTH red
    'psf': '#4E857B',       # Sage
    'reference': '#005CAB', # RPTH medium blue (matches PLOT_COLORS)
    'fwhm_low': '#005CAB',  # RPTH medium blue for low FWHM
    'fwhm_mid': '#F7F7F7',  # Light gray for mid FWHM
    'fwhm_high': '#E31B23',  # RPTH red for high FWHM
    'cross': '#D9A020',  # Deep yellow for cross markers and labels (distinct from red target)
}

# =============================================================================
# Unified semantic palette for plot.py
# =============================================================================
# Every plotting function in plot.py should look up colors here instead of
# hardcoding hex strings or matplotlib named colors.  This ensures that the
# same semantic role (e.g. "target marker", "zero line", "error bar") always
# uses the same color across all diagnostic plots.
PLOT_COLORS = {
    # --- Source markers (overlays on images) ---
    'target':          '#E31B23',   # RPTH red - target aperture / target marker
    'target_secondary':'#005CAB',   # RPTH medium blue - non-primary targets
    'additional_target':'#17A2B8',  # Teal - additional transient positions (distinct from red primary and blue catalog)
    'psf':             '#4E857B',   # Sage - PSF source markers
    'reference':       '#005CAB',   # RPTH medium blue - catalog / reference source markers
    'matched':         '#005CAB',   # RPTH medium blue - matched source circles (same as reference)
    'unmatched':       '#E31B23',   # RPTH red - unmatched source crosses
    'variable':        '#FFC325',   # RPTH accent yellow - variable source crosses and labels
    'variable_label':  '#D9A020',   # Deep yellow - variable source text labels
    'fwhm_sources':    'Oranges',   # Colormap name for FWHM-scaled circles
    'epsf_aperture':   '#D9A020',   # Deep yellow - ePSF aperture / input-position circles (distinct from blue 'reference' bounds in the same figure)
    'aperture_marker': '#4E857B',   # Sage - photometry aperture circles (vs 'fit'-coloured annulus bounds in the same figure)
    'scamp_matched':   '#4E857B',   # Sage - SCAMP matched markers
    'matched_box':     '#00CFFF',   # Cyan - matched-source boxes in subtraction_check (high contrast on gray)
    'match_label':     '#D94F4F',   # Soft red - per-source index labels on matched-source figures
    'transient_marker':'#FF00FF',   # Magenta - transient star marker (contrasts with cell colors and gray images)
    'fit':             '#D94F4F',   # Soft red - model/fit overlay lines on data stamps

    # --- Scatter / offset plots ---
    'scatter_primary':  '#005CAB',  # RPTH medium blue - fallback scatter when no color-coding
    'scatter_cmap':     'viridis',  # Colormap for distance-colored scatter
    'quiver_cmap':      'autumn_r', # Residual-vector arrows - warm palette contrasts with the grey image underlay
    'distortion_cmap':  'inferno',  # Smoothed residual-magnitude surface in the alignment-vectors panel
    'error_bar':        '#8C9B97',  # Deep cool gray - error bars on offset plots
    'zero_line':        '#E31B23',  # RPTH red - zero reference lines on offset plots
    'today_line':       '#C97B74',  # Soft red - "today" marker line on lightcurves
    'background_level': '#D9A020',  # RPTH deep yellow - background-level line on cut profiles
    'median_line':      '#D9A020',  # Deep yellow - median offset lines
    'positive':         '#E31B23',  # RPTH red - positive deviation markers
    'negative':         '#005CAB',  # RPTH medium blue - negative deviation markers

    # --- Per-plot single-colour markers (distinct RPTH-family hues so each
    #     diagnostic figure has its own recognisable accent) ---
    'fwhm_scatter':     '#5B9BD5',  # Sky blue - FWHM vs instrumental mag
    'fwhm_catalog':     '#2CA02C',  # Green - catalog background layer in FWHM vs instrumental mag
    'fwhm_rejected':    '#E31B23',  # RPTH red - FWHM-rejected markers
    'sfft_scatter':     '#4E857B',  # Sage - SFFT_Matching scatter
    'hist_primary':     '#005CAB',  # Medium blue - single-colour histograms
    'snr_mag_scatter':  '#4E857B',  # Sage - S/N vs magnitude scatter
    'injection_site':   '#00E5FF',  # Bright cyan - injection-site markers (high contrast on gray images)
    'epsf_recovery':    '#003366',  # Navy - ePSF injection-recovery markers
    'threshold_line':   '#D9A020',  # Deep yellow - median/threshold guide lines

    # --- Image display ---
    'image_cmap':       'gray',     # Default colormap for image display
    'image_cmap_alt':   'viridis',  # Alternate colormap (crowding plot)
    'nan_color':        'magenta',  # Hatch/overlay color for NaN/masked pixels (see overlay_mask_hatch)
    'mask_overlay':     'magenta',  # Hatch color for defect masks (matches NaN 'nan_color')
    'mask_overlay_alt': 'magenta',  # Hatch color for source masks (source_check)

    # --- Figure chrome ---
    'figure_facecolor': 'white',    # Figure background
    'legend_facecolor': 'white',    # Legend background
    'legend_edgecolor': '#999999',  # Legend border (grey)
    'stats_bbox':       'white',    # Stats text box background
    'spine_color':      '#000000',  # Inset spine color

    # --- Segmentation contours ---
    'segmentation':     '#4E857B',  # Sage - segmentation contours
}


def get_plot_color(name: str, default: str = '#000000') -> str:
    """Get a semantic color from the unified PLOT_COLORS palette."""
    return PLOT_COLORS.get(name, default)


# Consistent marker sizes
MARKER_SIZES = {
    'small': 4,
    'medium': 6,
    'large': 10,
}

# Consistent line widths
LINE_WIDTHS = {
    'thin': 0.5,
    'medium': 1.0,
    'thick': 1.5,
}
# Consistent alpha values
ALPHA_VALUES = {
    'very_light': 0.15,
    'light': 0.25,
    'medium': 0.5,
    'dark': 0.85,
    'very_dark': 0.95,
}


def get_color(palette_name):
    """Get color from scientific palette."""
    return SCIENTIFIC_PALETTE.get(palette_name, '#000000')


def get_ransac_color(plot_type):
    """Get the designated inlier color for a named RANSAC plot type."""
    return RANSAC_PLOT_COLORS.get(plot_type, SCIENTIFIC_PALETTE['inliers'])


def get_okabe_color(color_name):
    """Get a named hue from the RPTH-derived palette (legacy accessor name)."""
    return OKABE_ITO.get(color_name, '#000000')


def get_rpth_color(color_name):
    """Get a color from the RPTH palette (Plante & Cushman 2020) incl. swatches."""
    return RPTH.get(color_name, '#000000')


def get_marker_size(size_name):
    """Get marker size from predefined sizes."""
    return MARKER_SIZES.get(size_name, MARKER_SIZES['medium'])


def get_line_width(width_name):
    """Get line width from predefined widths."""
    return LINE_WIDTHS.get(width_name, 0.5)


def get_alpha(alpha_name):
    """Get alpha value from predefined values."""
    return ALPHA_VALUES.get(alpha_name, 0.75)


def get_divergent_color(color_name):
    """Get color from divergent palette."""
    return DIVERGENT_PALETTE.get(color_name, '#000000')


def autophot_mplstyle_path():
    """Path to ``autophot.mplstyle``, or None when it is not installed.

    The style sheet ships inside ``autophot.data`` so it survives
    both editable and regular installs; the module-adjacent lookup covers
    checkouts where the file still sits next to this module.
    """
    import os

    try:
        from importlib import resources

        p = resources.files("autophot.data").joinpath("autophot.mplstyle")
        if p.is_file():
            return str(p)
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "autophot.mplstyle")
    if os.path.exists(p):
        return p
    return None


def apply_autophot_mplstyle():
    """
    Use ``autophot.mplstyle`` when present, else matplotlib defaults.
    Call at the start of figure construction for consistent RANSAC / calibration plots.
    """
    import matplotlib.pyplot as plt

    p = autophot_mplstyle_path()
    if p is not None:
        plt.style.use(p)


def autophot_sci_axes(fig, *, powerlimits=(-1, 15)):
    """
    Apply scientific-notation offsets to the y axes of ``fig``.

    Every linear y axis still carrying matplotlib's default ScalarFormatter
    gets a ``ScalarFormatter(useMathText=True)`` with ``powerlimits`` so
    values outside ``10**a .. 10**b`` print as ``x10^n`` tick math, matching
    the colorbar convention in :func:`autophot_colorbar`. The default
    (-1, 15) means only ranges smaller than 0.1 pick up an offset.

    Colorbar axes (handled by :func:`autophot_colorbar`), non-linear y
    scales, axes whose formatter is not a ScalarFormatter (FuncFormatter,
    StrMethodFormatter, log formatters, ...), axes with offsets disabled,
    and axes that already set custom ``powerlimits`` are all left alone.
    """
    from matplotlib.ticker import ScalarFormatter

    for ax in fig.get_axes():
        if getattr(ax, "_colorbar", None) is not None:
            continue
        if ax.get_yscale() != "linear":
            continue
        cur = ax.yaxis.get_major_formatter()
        if not isinstance(cur, ScalarFormatter):
            continue
        if not cur.get_useOffset():
            continue
        if list(getattr(cur, "_powerlimits", [-5, 6])) != [-5, 6]:
            continue
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits(powerlimits)
        ax.yaxis.set_major_formatter(fmt)


def safe_tight_layout(fig=None, **kwargs):
    """
    ``fig.tight_layout()`` without the "Axes not compatible" UserWarning.

    Any GridSpec built with explicit subplot params (hspace, wspace, ...)
    is reported as locally modified, so matplotlib marks every Axes on it
    as incompatible: tight_layout warns and adjusts nothing. The warning
    is expected noise for this codebase, so it is filtered here while any
    genuinely compatible axes still get adjusted. With fig=None the call
    applies to the current figure (``plt.tight_layout`` equivalent).
    """
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible",
            category=UserWarning,
        )
        if fig is None:
            import matplotlib.pyplot as plt
            plt.tight_layout(**kwargs)
        else:
            fig.tight_layout(**kwargs)


def ransac_legend_top_outside(ax, *, ncol: int = 2, fontsize: Optional[Union[int, str]] = 8):
    """Shared legend placement for RANSAC / photometry comparison figures."""
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=ncol,
        fontsize=fontsize,
    )


def ransac_grid(ax):
    """Consistent grid style for all RANSAC / calibration plots."""
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4, zorder=0)


def format_log_colorbar_ticks(cb, vmin, vmax, max_ticks=6):
    """Give a LogNorm colorbar plain-number ticks (10, 100, 1000, ...).

    Picks 'nice' tick values inside [vmin, vmax] and formats them with %g
    so labels read as normal numbers rather than 10^n mathtext or
    scientific notation.
    """
    from matplotlib.ticker import FuncFormatter, NullLocator

    candidates = np.array(
        [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500,
         750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 15000, 20000,
         30000, 50000, 100000],
        dtype=float,
    )
    ticks = candidates[(candidates >= vmin) & (candidates <= vmax)]
    if ticks.size == 0:
        ticks = np.array([vmin, vmax], dtype=float)
    elif ticks.size > max_ticks:
        step = int(np.ceil(ticks.size / max_ticks))
        ticks = ticks[::step]
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    cb.ax.yaxis.set_minor_locator(NullLocator())


def autophot_colorbar(mappable, cax=None, ax=None, *, powerlimits=(-2, 2), **kwargs):
    """Colorbar with plain tick labels and a x10^n offset tag.

    Values outside [10^-2, 10^2] switch the whole bar to the
    ePSF-style scientific-notation convention (plain digits plus a
    x10^n offset tag at the bar's end). An explicit ``format`` kwarg
    keeps the caller's formatter instead.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    cbar = plt.colorbar(mappable, cax=cax, ax=ax, **kwargs)
    from matplotlib.colors import LogNorm
    if kwargs.get("format") is None and not isinstance(
        getattr(mappable, "norm", None), LogNorm
    ):
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits(powerlimits)
        fmt.set_scientific(True)
        axis = cbar.ax.yaxis if cbar.orientation == "vertical" else cbar.ax.xaxis
        axis.set_major_formatter(fmt)
        # set_ticks()/update_ticks() restore cbar.formatter onto the axis;
        # point it at the sci formatter so later re-ticking keeps it.
        cbar.formatter = fmt
    if cbar.orientation == "horizontal":
        # The x10^n offset text sits at the bar's right end, on the same
        # line as a top-positioned axis label on narrow bars.  Lifting the
        # label keeps the two on separate rows.
        cbar.ax.xaxis.labelpad = max(float(cbar.ax.xaxis.labelpad), 12.0)
    return cbar


PLOT_FORMATS = ("png", "svg")


def get_plot_format(input_yaml=None) -> str:
    """Return the configured diagnostic-plot format: 'png' or 'svg'.

    Reads the top-level ``plot_format`` key from the pipeline input yaml.
    Unset or unrecognised values fall back to 'png'.
    """
    try:
        fmt = str((input_yaml or {}).get("plot_format", "png") or "png")
    except Exception:
        fmt = "png"
    fmt = fmt.strip().lower().lstrip(".")
    return fmt if fmt in PLOT_FORMATS else "png"


def get_plot_ext(input_yaml=None) -> str:
    """Return the configured plot filename extension, e.g. '.png'."""
    return "." + get_plot_format(input_yaml)


def ransac_savefig(fig, path):
    """Consistent save settings for all RANSAC / calibration plots."""
    autophot_sci_axes(fig)
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=PLOT_COLORS.get('figure_facecolor', 'white'))


def set_mag_axes_inverted_xy(ax):
    """Standard magnitude axis orientation (brighter up/left) for x and y."""
    ax.invert_xaxis()
    ax.invert_yaxis()


def add_clean_legend(ax, labels=None, *, loc="best", bbox_to_anchor=None, **kwargs):
    """Place a legend with automatic ``ncol`` and a non-overlapping layout.

    Picks the number of columns from the handle count so wide legends stay
    compact (>=8 handles -> 3 cols, >=5 -> 2 cols, else 1 col), and defaults
    to a frameless legend.  Any caller-supplied ``kwargs`` (e.g. ``fontsize``,
    ``ncol``, ``frameon``) override the defaults.  Use ``bbox_to_anchor`` to
    move the legend outside the axes when it would otherwise cover titles,
    labels, or key features.

    Returns the created ``Legend`` (or ``None`` if there are no handles).
    """
    handles, leg_labels = ax.get_legend_handles_labels()
    if labels is not None:
        leg_labels = labels
    if not handles:
        return None
    n = len(handles)
    ncol = 3 if n >= 8 else (2 if n >= 5 else 1)
    defaults = dict(
        loc=loc,
        frameon=False,
        fontsize=8,
        ncol=ncol,
    )
    if bbox_to_anchor is not None:
        defaults["bbox_to_anchor"] = bbox_to_anchor
    defaults.update(kwargs)
    return ax.legend(handles, leg_labels, **defaults)


MASK_HATCH = "/////"
MASK_FILL_ALPHA = 0.0


def _image_background_color(ax):
    """Median colour of the last image on the axes.

    Transparent bad pixels reveal the axes facecolor; painting it with the
    image's own background tone keeps masked gaps from showing as a flat
    white band while staying distinguishable from real pixels.
    """
    for im in reversed(ax.images):
        try:
            arr = np.ma.filled(im.get_array(), np.nan)
            if arr.ndim != 2:
                continue
            finite = arr[np.isfinite(arr)]
            if finite.size:
                return im.cmap(im.norm(np.nanmedian(finite)))
        except Exception:
            continue
    return None


def overlay_mask_hatch(ax, mask, color=None, hatch=MASK_HATCH,
                       fill_alpha=MASK_FILL_ALPHA, zorder=6, extent=None):
    """Overlay masked/non-finite pixels with a transparent hatch.

    Replaces the old solid-``nan_color`` rendering: masked regions keep the
    underlying image visible under a ``/////`` hatch, which also reads in
    grayscale prints.  ``mask`` is a boolean array in image coordinates
    (``mask[i, j]`` at pixel ``(j, i)``) matching ``imshow(origin="lower")``.
    ``extent`` may be given when the underlying imshow uses one - the hatch
    is then drawn in those coordinates.  No-op when nothing is masked.
    """
    import matplotlib.pyplot as plt

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    color = color or PLOT_COLORS.get("nan_color", "magenta")
    bg = _image_background_color(ax)
    if bg is not None:
        ax.set_facecolor(bg)
    z = mask.astype(float)
    cf_args = [z]
    if extent is not None:
        # Cell centers matching imshow(extent=[x0, x1, y0, y1]).
        ny, nx = mask.shape
        dx = (extent[1] - extent[0]) / nx
        dy = (extent[3] - extent[2]) / ny
        xs = extent[0] + (np.arange(nx) + 0.5) * dx
        ys = extent[2] + (np.arange(ny) + 0.5) * dy
        cf_args = [xs, ys, z]
    if fill_alpha > 0:
        ax.contourf(
            *cf_args,
            levels=[0.5, 1.5],
            colors=[color],
            alpha=fill_alpha,
            zorder=zorder,
        )
    with plt.rc_context({"hatch.color": color}):
        ax.contourf(
            *cf_args,
            levels=[0.5, 1.5],
            colors="none",
            hatches=[hatch],
            zorder=zorder,
        )
    # Boundary line so the masked region's edge stays visible where the
    # sparse hatch meets unmasked pixels.
    ax.contour(
        *cf_args,
        levels=[0.5],
        colors=color,
        linewidths=0.8,
        zorder=zorder,
    )


def mask_legend_patch(color=None, hatch=MASK_HATCH,
                      fill_alpha=MASK_FILL_ALPHA, **kwargs):
    """Legend patch matching :func:`overlay_mask_hatch` styling."""
    import matplotlib.patches as mpatches
    from matplotlib.colors import to_rgba

    color = color or PLOT_COLORS.get("nan_color", "magenta")
    face = to_rgba(color, fill_alpha) if fill_alpha > 0 else "#d9d9d9"
    return mpatches.Patch(
        facecolor=face,
        hatch=hatch,
        edgecolor=color,
        linewidth=0,
        **kwargs,
    )
