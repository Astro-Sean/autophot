"""Projected image-footprint overlays for matched-source panels."""

import logging

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import Polygon
from matplotlib.transforms import Bbox

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])


def footprint_edge_xy(shape, n_per_edge=64):
    """Sample the pixel-boundary perimeter of a (ny, nx) image."""
    ny, nx = shape
    if ny <= 0 or nx <= 0:
        return np.empty((0, 2))
    x0, x1 = -0.5, nx - 0.5
    y0, y1 = -0.5, ny - 0.5
    u = np.linspace(0.0, 1.0, int(n_per_edge), endpoint=False)
    return np.vstack(
        (
            np.column_stack((x0 + u * (x1 - x0), np.full_like(u, y0))),
            np.column_stack((np.full_like(u, x1), y0 + u * (y1 - y0))),
            np.column_stack((x1 - u * (x1 - x0), np.full_like(u, y1))),
            np.column_stack((np.full_like(u, x0), y1 - u * (y1 - y0))),
        )
    )


def draw_projected_footprint(ax, shape, other_shape, project):
    """Draw the other image's boundary, projected into this panel's pixels.

    ``project`` maps an (N, 2) array of 0-based pixel-centre coordinates in
    the *other* image to coordinates in this panel.  The projected closed
    path is clipped to this panel's pixel boundaries, so it outlines the
    shared region on this panel whether the other image is larger,
    smaller, rotated, or only partially overlapping.
    """
    ny, nx = shape
    if ny <= 0 or nx <= 0 or project is None:
        return False
    xy = np.asarray(project(footprint_edge_xy(other_shape)), dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        logger.warning("Skipped overlap footprint: non-finite projection")
        return False
    path = Path(np.vstack((xy, xy[0])), closed=True)
    bounds = Bbox.from_extents(-0.5, -0.5, nx - 0.5, ny - 0.5)
    corners = np.array(
        [[-0.5, -0.5], [nx - 0.5, -0.5], [nx - 0.5, ny - 0.5], [-0.5, ny - 0.5]]
    )
    if path.contains_points(corners).all():
        # The other image covers the whole panel: the shared region is the
        # panel boundary itself.  Take it directly rather than relying on
        # clip_to_bbox's behaviour for fully-enclosing paths.
        polygons = [np.vstack((corners, corners[0]))]
    else:
        polygons = path.clip_to_bbox(bounds).to_polygons()
    drew = False
    for vertices in polygons:
        x, y = vertices.T
        if abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) < 1e-9:
            continue
        ax.add_patch(
            Polygon(
                vertices,
                fill=False,
                edgecolor="#FFA500",
                linestyle="--",
                linewidth=0.8,
                zorder=8,
                clip_on=False,
            )
        )
        drew = True
    return drew


def draw_mask_boundary(ax, mask, smooth_sigma=1.0):
    """Outline the boundary of a boolean valid-data mask on one panel.

    Fills interior holes first so the outline follows the outer footprint
    of the valid region (masked stars etc. stay interior), then contours
    the lightly smoothed mask at 0.5.  Returns False for empty or fully
    covered masks, where no informative boundary exists.
    """
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any() or m.all():
        return False
    m = ndimage.binary_fill_holes(m)
    sm = (
        ndimage.gaussian_filter(m.astype(np.float32), smooth_sigma)
        if smooth_sigma > 0
        else m.astype(np.float32)
    )
    ax.contour(
        sm,
        levels=[0.5],
        colors="#FFA500",
        linewidths=0.8,
        linestyles="--",
        zorder=8,
    )
    return True


def wcs_projector(header_from, header_to):
    """Return a callable mapping 0-based pixel coords between two frames.

    The callable takes an (N, 2) array of native pixel coordinates in
    ``header_from``'s frame and returns coordinates in ``header_to``'s
    frame via WCS.  Returns None when either header lacks a usable
    celestial WCS.
    """
    from astropy.wcs.utils import pixel_to_pixel

    from ..pipeline.wcs import get_wcs

    w_from = get_wcs(header_from)
    w_to = get_wcs(header_to)
    if (
        w_from is None
        or w_to is None
        or not w_from.has_celestial
        or not w_to.has_celestial
    ):
        return None
    w_from = w_from.celestial
    w_to = w_to.celestial

    def _map(xy):
        x, y = np.asarray(xy, float).T
        px, py = pixel_to_pixel(w_from, w_to, x, y)
        return np.column_stack((px, py))

    return _map


def draw_wcs_footprints(
    ax1,
    ax2,
    shape1,
    shape2,
    header1,
    header2,
    display_scale=1.0,
):
    """Outline each panel's shared WCS footprint in displayed coordinates.

    ``display_scale`` is the displayed/native pixel factor used by the
    caller's ``imshow`` arrays (1.0 when unbinned).  Both directions are
    drawn so the smaller field still shows its full boundary while the
    larger panel localises the smaller frame's footprint.
    """
    try:
        proj21 = wcs_projector(header2, header1)
        proj12 = wcs_projector(header1, header2)
        if proj21 is None or proj12 is None:
            logger.warning("Skipped overlap footprint: missing celestial WCS")
            return

        def _native_to_display(xy):
            return (np.asarray(xy, float) + 0.5) * display_scale - 0.5

        def _display_to_native(xy):
            return (np.asarray(xy, float) + 0.5) / display_scale - 0.5

        def _wrap(project):
            def _map(xy):
                return _native_to_display(project(_display_to_native(xy)))

            return _map

        draw_projected_footprint(ax1, shape1, shape2, _wrap(proj21))
        draw_projected_footprint(ax2, shape2, shape1, _wrap(proj12))
    except Exception as e:
        logger.warning("Skipped WCS overlap footprint: %s", e)
