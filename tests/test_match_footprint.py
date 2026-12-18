"""Tests for the matched-source overlap footprint overlay."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from autophot.analysis.match_footprint import (
    draw_projected_footprint,
    draw_wcs_footprints,
    wcs_projector,
)


def _ax():
    fig, ax = plt.subplots()
    return fig, ax


def _collect_polygons(ax):
    return [p for p in ax.patches if not p.get_fill()]


def _bounds(vertices):
    return vertices[:, 0].min(), vertices[:, 0].max(), vertices[:, 1].min(), vertices[:, 1].max()


def test_partial_translation_clips_to_frame():
    fig, ax = _ax()
    # Template (200x200) is shifted +50 px in x relative to science (100x100):
    # template pixel x=0 lands on science x=50, so the overlap in science is
    # x in [49.5, 99.5], full y extent.
    shift = lambda xy: np.column_stack((xy[:, 0] + 50.0, xy[:, 1]))

    drew = draw_projected_footprint(ax, (100, 100), (200, 200), shift)

    assert drew
    polys = _collect_polygons(ax)
    assert len(polys) == 1
    x0, x1, y0, y1 = _bounds(polys[0].get_xy())
    assert x0 == pytest.approx(49.5, abs=1.0)
    assert x1 == pytest.approx(99.5, abs=0.01)
    assert y0 == pytest.approx(-0.5, abs=0.01)
    assert y1 == pytest.approx(99.5, abs=0.01)
    plt.close(fig)


def test_disjoint_footprint_draws_nothing():
    fig, ax = _ax()
    shift = lambda xy: xy + 500.0

    drew = draw_projected_footprint(ax, (100, 100), (100, 100), shift)

    assert not drew
    assert _collect_polygons(ax) == []
    plt.close(fig)


def test_nested_frame_clips_to_smaller_boundary():
    fig, ax = _ax()
    # Larger other-image (400x400) entirely covers the 100x100 panel; its
    # projected footprint is clipped to the panel's full pixel boundary.
    shift = lambda xy: xy - 150.0

    drew = draw_projected_footprint(ax, (100, 100), (400, 400), shift)

    assert drew
    polys = _collect_polygons(ax)
    assert len(polys) == 1
    x0, x1, y0, y1 = _bounds(polys[0].get_xy())
    assert (x0, y0) == pytest.approx((-0.5, -0.5), abs=0.01)
    assert (x1, y1) == pytest.approx((99.5, 99.5), abs=0.01)
    plt.close(fig)


def test_smaller_footprint_marks_location_on_larger_panel():
    fig, ax = _ax()
    # Smaller other-image (60x80) sits entirely inside the 200x200 panel at
    # an offset of (+70,+50) native px: the outline is its full boundary,
    # unclipped, so the larger panel shows where the smaller frame lands.
    shift = lambda xy: xy + np.array([70.0, 50.0])

    drew = draw_projected_footprint(ax, (200, 200), (80, 60), shift)

    assert drew
    polys = _collect_polygons(ax)
    assert len(polys) == 1
    x0, x1, y0, y1 = _bounds(polys[0].get_xy())
    assert (x0, y0) == pytest.approx((69.5, 49.5), abs=0.01)
    assert (x1, y1) == pytest.approx((129.5, 129.5), abs=0.01)
    plt.close(fig)


def test_rotated_footprint_is_quadrilateral():
    fig, ax = _ax()
    theta = np.deg2rad(20.0)
    c, s = np.cos(theta), np.sin(theta)
    centre = np.array([50.0, 50.0])

    def rotate(xy):
        return (xy - centre) @ np.array([[c, -s], [s, c]]) + centre

    drew = draw_projected_footprint(ax, (100, 100), (300, 300), rotate)

    assert drew
    polys = _collect_polygons(ax)
    assert polys
    x0, x1, y0, y1 = _bounds(np.vstack([p.get_xy() for p in polys]))
    # Rotated 300x300 frame centred on the panel covers it entirely.
    assert (x0, y0) == pytest.approx((-0.5, -0.5), abs=0.01)
    assert (x1, y1) == pytest.approx((99.5, 99.5), abs=0.01)
    plt.close(fig)


def _shift_header(dx_pix):
    from astropy.io import fits

    h = fits.Header()
    h["WCSAXES"] = 2
    h["CTYPE1"] = "RA---TAN"
    h["CTYPE2"] = "DEC--TAN"
    h["CRVAL1"] = 150.0
    h["CRVAL2"] = 2.0
    h["CRPIX1"] = 50.5 - dx_pix  # image shifted +dx_pix in x on the sky
    h["CRPIX2"] = 50.5
    h["CD1_1"] = -0.0002778
    h["CD1_2"] = 0.0
    h["CD2_1"] = 0.0
    h["CD2_2"] = 0.0002778
    return h


def test_wcs_footprint_honours_display_scale():
    fig, (ax1, ax2) = plt.subplots(1, 2)
    # Native frames are 100x100 and 200x200, displayed at 1/4 resolution.
    h1 = _shift_header(0.0)
    h2 = _shift_header(32.0)  # 32 native px -> 8 displayed px at scale 0.25

    draw_wcs_footprints(
        ax1, ax2, (25, 25), (50, 50), h1, h2, display_scale=0.25
    )

    polys1 = _collect_polygons(ax1)
    assert polys1
    x0, x1, _, _ = _bounds(np.vstack([p.get_xy() for p in polys1]))
    assert x0 == pytest.approx(8.0 - 0.5, abs=0.3)
    assert x1 == pytest.approx(24.5, abs=0.01)
    plt.close(fig)


def test_wcs_projector_maps_shifted_frame():
    h1 = _shift_header(0.0)
    h2 = _shift_header(32.0)

    proj = wcs_projector(h2, h1)

    assert proj is not None
    out = proj(np.array([[0.0, 0.0], [10.0, 10.0]]))
    # Frame 2's CRPIX is shifted -32 px, so its x=0 maps to x=+32 in
    # frame 1.
    assert out[:, 0] == pytest.approx([32.0, 42.0], abs=1e-3)
    assert out[:, 1] == pytest.approx([0.0, 10.0], abs=1e-3)


def test_wcs_projector_rejects_missing_wcs():
    from astropy.io import fits

    assert wcs_projector(fits.Header(), _shift_header(0.0)) is None


def test_mask_boundary_traces_valid_region():
    from autophot.analysis.match_footprint import draw_mask_boundary

    fig, ax = _ax()
    mask = np.zeros((100, 100), bool)
    mask[20:60, 10:70] = True
    mask[30:40, 30:40] = False  # interior hole must not spawn a contour

    drew = draw_mask_boundary(ax, mask)

    assert drew
    assert len(ax.collections) == 1
    verts = np.vstack(
        [p for c in ax.collections for p in c.get_paths()[0].vertices]
        if ax.collections[0].get_paths()
        else np.empty((0, 2))
    )
    assert verts[:, 0].min() == pytest.approx(10.0, abs=1.5)
    assert verts[:, 0].max() == pytest.approx(69.0, abs=1.5)
    assert verts[:, 1].min() == pytest.approx(20.0, abs=1.5)
    assert verts[:, 1].max() == pytest.approx(59.0, abs=1.5)
    plt.close(fig)


def test_mask_boundary_empty_and_full():
    from autophot.analysis.match_footprint import draw_mask_boundary

    fig, ax = _ax()
    assert not draw_mask_boundary(ax, np.zeros((10, 10), bool))
    assert not draw_mask_boundary(ax, np.ones((10, 10), bool))
    plt.close(fig)
