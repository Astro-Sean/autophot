"""Regression tests for the shared plotting style contract.

Each test corresponds to a divergence found in the style-consistency audit:
invalid palette entries ('yellow.'), a prop_cycle contradicting the RPTH
palette, marker-iterator exhaustion past 5 bands, scatter/errorbar size
units confusion, and PLOT_COLORS.get() fallbacks drifting from the palette.
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors

from autophot.core.plotting_utils import (
    PLOT_COLORS,
    RPTH,
    apply_autophot_mplstyle,
    get_marker_size,
)
from autophot.analysis.lightcurve import BAND_COLORS, plot_lightcurve
from autophot.analysis.plot import Plot


# ---------------------------------------------------------------------------
# Palette validity: every shipped color must parse
# ---------------------------------------------------------------------------

def test_plot_colors_all_valid():
    import matplotlib.pyplot as plt

    bad_colors, bad_cmaps = {}, {}
    for k, v in PLOT_COLORS.items():
        if mcolors.is_color_like(v):
            continue
        try:  # colormap-name entries (image_cmap, scatter_cmap, ...)
            plt.get_cmap(v)
        except Exception:
            bad_colors[k] = v
    assert not bad_colors, f"invalid PLOT_COLORS entries: {bad_colors}"
    assert not bad_cmaps, f"invalid PLOT_COLORS cmaps: {bad_cmaps}"


def test_rpth_swatches_all_valid():
    bad = {k: v for k, v in RPTH.items() if not mcolors.is_color_like(v)}
    assert not bad, f"invalid RPTH entries: {bad}"


def test_band_colors_all_valid():
    bad = {k: v for k, v in BAND_COLORS.items() if not mcolors.is_color_like(v)}
    assert not bad, f"invalid BAND_COLORS entries: {bad}"


def test_filters_yml_colors_valid():
    from autophot.analysis.lightcurve import _load_filter_colors_from_db

    colors = _load_filter_colors_from_db()
    if not colors:  # filters.yml absent -> loader returns {}
        pytest.skip("filters.yml not resolvable")
    bad = {k: v for k, v in colors.items() if not mcolors.is_color_like(v)}
    assert not bad, f"invalid filters.yml colors: {bad}"


# ---------------------------------------------------------------------------
# rcParams contract after the style is applied
# ---------------------------------------------------------------------------

def test_mplstyle_prop_cycle_is_rpth():
    import matplotlib.pyplot as plt

    apply_autophot_mplstyle()
    cycle = [c["color"].lower() for c in plt.rcParams["axes.prop_cycle"]]
    palette = {v.lower() for v in RPTH.values()} | {
        v.lower() for v in PLOT_COLORS.values()
    }
    stray = [c for c in cycle if c.lstrip("#") not in {p.lstrip("#") for p in palette}]
    assert not stray, f"prop_cycle contains non-palette colors: {stray}"


def test_mplstyle_chrome():
    import matplotlib.pyplot as plt

    apply_autophot_mplstyle()
    assert mcolors.to_hex(plt.rcParams["figure.facecolor"]).lower() == "#ffffff"
    assert plt.rcParams["axes.grid"] is False  # Tufte-style: off by default
    assert all(plt.rcParams[f"axes.spines.{s}"] for s in ("top", "right", "left", "bottom"))
    assert plt.rcParams["errorbar.capsize"] > 0


# ---------------------------------------------------------------------------
# PLOT_COLORS.get() fallbacks must match the palette values
# ---------------------------------------------------------------------------

_FALLBACK_RE = re.compile(
    r"PLOT_COLORS\.get\(\s*['\"]([A-Za-z_]+)['\"]\s*,\s*['\"](#[0-9A-Fa-f]{6})['\"]"
)


def test_no_stale_plot_color_fallbacks():
    """A PLOT_COLORS.get('k', '#hex') fallback must equal PLOT_COLORS['k']."""
    import autophot
    from pathlib import Path

    root = Path(autophot.__file__).resolve().parent
    mismatches = []
    for path in root.rglob("*.py"):
        try:
            text = path.read_text()
        except OSError:
            continue
        for key, fallback in _FALLBACK_RE.findall(text):
            actual = PLOT_COLORS.get(key)
            if actual is not None and actual.lower() != fallback.lower():
                mismatches.append(f"{path.name}: {key} fallback {fallback} != {actual}")
    assert not mismatches, "stale fallbacks:\n" + "\n".join(mismatches)


# ---------------------------------------------------------------------------
# Marker-size units: scatter s (pt^2) vs errorbar markersize (pt diameter)
# ---------------------------------------------------------------------------

def _write_lc_csv(path, bands, n_per_band=3):
    rng = np.random.default_rng(3)
    rows = []
    for i, b in enumerate(bands):
        for j in range(n_per_band):
            inst = -7.0 - i * 0.5 + rng.normal(0.0, 0.01)
            rows.append(
                {
                    "mjd": 60000.0 + j * 2.0 + i * 0.3,
                    "filter": b,
                    "mag_psf": inst + 25.0,
                    "mag_psf_err": 0.02,
                    "inst_mag_psf": inst,
                    "inst_mag_psf_err": 0.01,
                    "zp_psf": 25.0,
                    "zp_psf_err": 0.01,
                    "snr_psf": 100.0,
                    "flux_psf": 700.0,
                    "flux_psf_err": 7.0,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_plot_lightcurve_many_bands_no_stopiteration(tmp_path):
    """A 7-band lightcurve must not exhaust the marker iterator.

    Plot.plot_lightcycle renders and returns; a StopIteration raised by the
    per-band `next(marker_iterator)` fails this test directly.
    """
    csv_path = _write_lc_csv(tmp_path / "LightCurve_Output.csv", list("grizUBV"))
    assert Plot.plot_lightcurve(str(csv_path), method="PSF", show=False) is None


def test_limits_and_detections_same_visual_size(tmp_path, monkeypatch):
    """Upper-limit triangles and detections must use the same diameter.

    scatter(s=) is area in pt^2; errorbar(markersize=) is diameter in pt.
    The lightcurve must therefore pass s = diameter**2.
    """
    import matplotlib.axes as mpl_axes

    scatter_s, errbar_ms = [], []
    orig_scatter = mpl_axes.Axes.scatter
    orig_errbar = mpl_axes.Axes.errorbar

    def cap_scatter(self, *a, **kw):
        if "s" in kw:
            scatter_s.append(float(np.ravel(kw["s"])[0]))
        return orig_scatter(self, *a, **kw)

    def cap_errbar(self, *a, **kw):
        if kw.get("marker") == "v":
            errbar_ms.append(kw.get("markersize", 0.0))
        return orig_errbar(self, *a, **kw)

    monkeypatch.setattr(mpl_axes.Axes, "scatter", cap_scatter)
    monkeypatch.setattr(mpl_axes.Axes, "errorbar", cap_errbar)

    # force the upper-limit branch: huge errors push rows to limits
    csv_path = _write_lc_csv(tmp_path / "LightCurve_Output.csv", ["g"])
    df = pd.read_csv(csv_path)
    df.loc[df.index[-1], "mag_psf_err"] = 9.9  # excluded as detection -> limit
    df.loc[df.index[-1], "snr_psf"] = 0.5
    df.to_csv(csv_path, index=False)

    plot_lightcurve(str(csv_path), method="PSF", format="png", show=False)

    assert scatter_s and errbar_ms
    det_diam = float(np.sqrt(np.median(scatter_s)))
    lim_diam = float(np.median(errbar_ms))
    assert det_diam == pytest.approx(lim_diam, rel=0.25)
