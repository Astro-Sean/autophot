"""LUTRA driver for autophot.

Implements the image-set handling around the vendored LUTRA library
(Schlanger & Zackay 2026, arXiv:2607.18054): Linear Undersampled
Transients & Addition.  LUTRA replaces the aligned-template subtraction
model with a sufficient-statistic description of a *set* of undersampled
frames, so it needs different inputs than the SFFT/HOTPANTS/ZOGY
backends:

  * a set of reference frames that share the science image's pixel grid
    modulo translation (no rotation/scale change -- the method assumes
    aligned-up-to-subpixel-shift sampling),
  * a per-frame sub-pixel shift (from WCS, or image cross-correlation),
  * a per-frame noise sigma and PSF.

Products
--------
``run_lutra_subtraction`` writes ``diff_<base>.fits`` on the science
(LR) grid -- the flux-conserving block sum of the super-resolution
transient map -- and ``diff_<base>_hres.fits`` holding the native
high-resolution output with a rescaled WCS.

``run_lutra_coadd`` writes a super-resolution coadd FITS (used by the
``stacking`` stage) with a rescaled WCS anchored on the first frame.

Conventions follow the LUTRA demos: images are background-subtracted,
shifts are (dy, dx) in *low-resolution* pixels of the image content
relative to the anchor frame (``shifts_lr=True``), and PSF stamps are
centred on the stamp (``centered_psf=True``).
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

from .lutra import undersampled_summary_image
from ..core.functions import biweight_sky_sigma
from ..pipeline.wcs import get_wcs

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])


class LutraError(RuntimeError):
    """Raised when the LUTRA inputs cannot support the statistic."""


# ---------------------------------------------------------------------------
# Per-frame measurements
# ---------------------------------------------------------------------------


def frame_background_sigma(image: np.ndarray) -> Tuple[float, float]:
    """Return (background level, noise sigma) for a frame.

    Level is the sigma-clipped median (stable against sources); sigma is
    the biweight scale used throughout the pipeline for pixel noise.
    """
    arr = np.asarray(image, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        raise LutraError("frame has no finite pixels")
    _, med, _ = sigma_clipped_stats(arr, sigma=3.0, maxiters=5)
    sig = biweight_sky_sigma(arr)
    if not (np.isfinite(med)):
        med = float(np.nanmedian(arr))
    if not (np.isfinite(sig) and sig > 0):
        raise LutraError("could not measure a positive noise sigma")
    return float(med), float(sig)


def prepare_frame(image: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Background-subtract a frame and fill non-finite pixels.

    LUTRA's noise model is white Gaussian on a finite image: NaN/inf
    pixels are replaced with the frame background level (0 after
    subtraction) so they contribute no flux, and their weight is only
    as wrong as their sigma is.  Frames with >25% non-finite pixels are
    rejected by the caller via the finite fraction check.

    Returns (clean_image, background_level, noise_sigma).
    """
    bg, sig = frame_background_sigma(image)
    arr = np.asarray(image, dtype=float) - bg
    bad = ~np.isfinite(arr)
    if np.any(bad):
        frac = float(np.count_nonzero(bad)) / arr.size
        if frac > 0.25:
            raise LutraError("frame has %.0f%% non-finite pixels" % (100 * frac))
        arr = np.where(bad, 0.0, arr)
    return arr, bg, sig


def subpixel_shift_wcs(
    anchor_wcs: WCS, image_wcs: WCS, ref_xy: Optional[Tuple[float, float]] = None
) -> Optional[Tuple[float, float]]:
    """Sub-pixel shift of *image* content relative to *anchor*, in LR pixels.

    Uses the LUTRA demo convention: the anchor pixel of the image's
    reference point is found via WCS and negated, so the returned
    (dy, dx) is the displacement of the image content on the anchor
    grid.  ``ref_xy`` is the (x, y) pixel in image coordinates at which
    to evaluate; defaults to the image centre.  Returns None when the
    transform fails.
    """
    try:
        if ref_xy is None:
            ny, nx = image_wcs.array_shape or (0, 0)
            ref_xy = ((nx or 1) / 2.0, (ny or 1) / 2.0)
        sky = image_wcs.wcs_pix2world(np.asarray([ref_xy], dtype=float), 0)
        p_anchor = anchor_wcs.wcs_world2pix(sky, 0)[0]
        shift_xy = np.asarray(ref_xy, dtype=float) - np.asarray(p_anchor, dtype=float)
        if not np.all(np.isfinite(shift_xy)):
            return None
        return float(shift_xy[1]), float(shift_xy[0])
    except Exception:
        return None


def subpixel_shift_fft(
    anchor_img: np.ndarray, image: np.ndarray
) -> Optional[Tuple[float, float]]:
    """Estimate the (dy, dx) shift by maximising the cross-correlation.

    Fallback for frames without usable WCS.  Follows the 'fft' method of
    the LUTRA demo: shifts the image by Fourier phase and minimises the
    negative correlation against the anchor.  Returns None on failure.
    """
    import scipy.optimize

    from .lutra.common_funcs import shift_and_downsample

    try:
        a = np.asarray(anchor_img, dtype=float) - np.nanmean(anchor_img)
        b = np.asarray(image, dtype=float) - np.nanmean(image)
        a = np.nan_to_num(a)
        b = np.nan_to_num(b)

        def neg_corr(shift):
            shifted = shift_and_downsample(b, delta=tuple(shift), downsample=1).real
            return -float(np.sum(a * shifted))

        res = scipy.optimize.minimize(
            neg_corr, x0=np.array([0.0, 0.0]), method="Nelder-Mead",
            options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 200},
        )
        if not np.all(np.isfinite(res.x)):
            return None
        return float(-res.x[0]), float(-res.x[1])
    except Exception:
        return None


def wcs_grid_compatible(
    anchor_wcs: WCS,
    image_wcs: WCS,
    scale_tol: float = 0.02,
    cd_tol: float = 0.05,
) -> Tuple[bool, str]:
    """Check that two WCS describe the same grid up to translation.

    LUTRA assumes identical sampling (pixel scale, orientation, parity)
    with shifts only.  Compares per-axis pixel scales (relative
    ``scale_tol``) and the CD/CDELT matrix elements after normalising by
    scale (absolute ``cd_tol`` on the rotation/shear part).
    """
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        s_a = proj_plane_pixel_scales(anchor_wcs)
        s_i = proj_plane_pixel_scales(image_wcs)
        for a, i in zip(s_a, s_i):
            if a <= 0 or i <= 0 or abs(i - a) / a > scale_tol:
                return False, "pixel scale mismatch (%.4g vs %.4g deg/pix)" % (a, i)

        def _cd(w):
            cd = getattr(w.wcs, "cd", None)
            if cd is not None and np.any(cd):
                return np.asarray(cd, dtype=float)
            cdelt = np.asarray(w.wcs.get_cdelt(), dtype=float)
            pc = getattr(w.wcs, "pc", None)
            pc = np.asarray(pc, dtype=float) if pc is not None else np.eye(2)
            return pc * cdelt[None, :]

        cd_a, cd_i = _cd(anchor_wcs), _cd(image_wcs)
        # Normalise each column by the axis scale so only rotation/shear
        # (and sign) differences remain.
        na = cd_a / np.linalg.norm(cd_a, axis=0)[None, :]
        ni = cd_i / np.linalg.norm(cd_i, axis=0)[None, :]
        if np.max(np.abs(na - ni)) > cd_tol:
            return False, "WCS rotation/shear mismatch (LUTRA needs translation only)"
        return True, ""
    except Exception as exc:
        return False, "grid check failed: %s" % exc


# ---------------------------------------------------------------------------
# PSF helpers
# ---------------------------------------------------------------------------


def gaussian_psf_hr(fwhm_lr: float, downsample: int) -> np.ndarray:
    """Normalised Gaussian PSF stamp on the HR grid (peak at stamp centre)."""
    sig_hr = max(float(fwhm_lr) * float(downsample) / 2.354820045, 0.5)
    half = int(np.ceil(4.0 * sig_hr)) | 1
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    psf = np.exp(-0.5 * (xx**2 + yy**2) / sig_hr**2)
    return psf / psf.sum()


def measure_frame_fwhm(image: np.ndarray, input_yaml=None) -> Optional[float]:
    """Measure a global FWHM (pixels); falls back to header/config values."""
    try:
        from ..pipeline.fwhm import Find_FWHM

        f, _, _ = Find_FWHM(input_yaml=input_yaml or {}).measure_image(image=image)
        f = float(f)
        if np.isfinite(f) and f > 0:
            return f
    except Exception:
        pass
    return None


def frame_psf(
    image: np.ndarray,
    header: Optional[fits.Header],
    downsample: int,
    input_yaml=None,
    psf_mode: str = "gaussian",
) -> Tuple[np.ndarray, float]:
    """Per-frame HR PSF stamp.

    ``psf_mode='gaussian'`` renders a Gaussian at the measured FWHM --
    the pragmatic default; real-frame aberrations are not captured, so
    residuals at bright sources are expected (documented LUTRA caveat:
    the method needs the PSF to <~10% multiplicative error).
    """
    fwhm = measure_frame_fwhm(image, input_yaml=input_yaml)
    if fwhm is None and header is not None:
        try:
            f = float(header.get("FWHM", header.get("fwhm", 0.0)) or 0.0)
            if np.isfinite(f) and f > 0:
                fwhm = f
        except Exception:
            fwhm = None
    if fwhm is None:
        fwhm = float((input_yaml or {}).get("fwhm", 3.0))
    return gaussian_psf_hr(fwhm, downsample), fwhm


# ---------------------------------------------------------------------------
# Output WCS / views
# ---------------------------------------------------------------------------


def scale_header_hr(
    header: fits.Header, downsample: int, hr_shape: Tuple[int, int]
) -> fits.Header:
    """Return a copy of *header* with the WCS rescaled to the HR grid.

    CD/CDELT elements are divided by ``downsample``; CRPIX follows the
    FITS 1-based centre convention ``crpix_hr = B*crpix - (B-1)/2``.
    """
    hdr = header.copy()
    b = float(downsample)
    w = get_wcs(hdr)
    if w is not None and getattr(w, "has_celestial", False):
        try:
            if w.wcs.has_cd():
                w.wcs.cd = np.asarray(w.wcs.cd, dtype=float) / b
            else:
                # PC*CDELT form: scale the raw CDELT so the emitted
                # header's effective transform (pc * cdelt) shrinks by B.
                w.wcs.cdelt = np.asarray(w.wcs.cdelt, dtype=float) / b
            w.wcs.crpix = np.asarray(w.wcs.crpix, dtype=float) * b - (b - 1.0) / 2.0
            hdr.update(w.to_header())
        except Exception:
            pass
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = int(hr_shape[1])
    hdr["NAXIS2"] = int(hr_shape[0])
    hdr["LUTRAHR"] = (True, "LUTRA super-resolution grid (downsample=%d)" % downsample)
    return hdr


def block_sum_lr(hr_image: np.ndarray, downsample: int) -> np.ndarray:
    """Flux-conserving low-resolution view of an HR image (B x B sums)."""
    hr = np.asarray(hr_image, dtype=float)
    ny, nx = hr.shape
    ny2, nx2 = ny // downsample, nx // downsample
    if ny2 * downsample != ny or nx2 * downsample != nx:
        hr = hr[: ny2 * downsample, : nx2 * downsample]
    return hr.reshape(ny2, downsample, nx2, downsample).sum(axis=(1, 3))


def block_max_lr(hr_image: np.ndarray, downsample: int) -> np.ndarray:
    """Per-LR-cell maximum of an HR flux-amplitude map.

    The LUTRA 'counts'-normalised map gives, at each HR pixel, the flux
    amplitude of a delta-source hypothesis there: a point source reads
    its flux at the peak sub-pixel and smaller correlated values
    nearby.  The per-cell max therefore lands ~the source's full flux
    on the LR pixel containing it, which is the correct semantic for
    an amplitude map (block-summing would multiply the flux by the
    hypothesis-correlation footprint).  Noise cells carry the max of
    B**2 draws (mild positive bias over the map noise floor).
    """
    hr = np.asarray(hr_image, dtype=float)
    ny, nx = hr.shape
    ny2, nx2 = ny // downsample, nx // downsample
    if ny2 * downsample != ny or nx2 * downsample != nx:
        hr = hr[: ny2 * downsample, : nx2 * downsample]
    return hr.reshape(ny2, downsample, nx2, downsample).max(axis=(1, 3))


# ---------------------------------------------------------------------------
# Frame ingestion / validation
# ---------------------------------------------------------------------------


def _read_fits_image(fpath):
    with fits.open(fpath, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        hdr = hdul[0].header.copy()
    return data, hdr


def grid_drift_px(
    anchor_wcs: WCS,
    image_wcs: WCS,
    anchor_shape: Tuple[int, int],
    n_points: int = 7,
) -> float:
    """Peak residual offset (pixels) between two WCS grids on the anchor.

    Evaluates the anchor->image mapping on a grid of anchor pixels and
    removes the median offset (the part absorbed by the integer +
    sub-pixel shift).  What remains is genuine lattice disagreement -
    relative rotation, scale, or distortion - which LUTRA cannot model:
    a 1 px drift at field edge ruins the subtraction there.  Returns
    ``inf`` when the transform fails.
    """
    try:
        ny, nx = int(anchor_shape[0]), int(anchor_shape[1])
        yy, xx = np.meshgrid(
            np.linspace(0, ny - 1, n_points),
            np.linspace(0, nx - 1, n_points),
            indexing="ij",
        )
        pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
        world = anchor_wcs.wcs_pix2world(pts, 0)
        d = np.asarray(image_wcs.wcs_world2pix(world, 0), dtype=float) - pts
        d = d[np.all(np.isfinite(d), axis=1)]
        if d.size == 0:
            return np.inf
        resid = d - np.median(d, axis=0)
        return float(np.max(np.abs(resid)))
    except Exception:
        return np.inf


def _placement_offset(d: float, ref_size: int, anchor_size: int) -> int:
    """Integer pixel offset placing a frame on the anchor grid.

    Frame pixel ``a + o`` fills anchor position ``a``; valid placements
    keep ``a + o`` inside the frame.  Coverage is maximised for any ``o``
    in ``[0, ref_size - anchor_size]`` (frame larger than the anchor) or
    ``[ref_size - anchor_size, 0]`` (frame smaller); ties are broken by
    keeping ``o`` near ``d`` so the residual shift ``d - o`` stays small.
    For equal sizes the range collapses to ``o = 0``.
    """
    if ref_size >= anchor_size:
        lo, hi = 0, ref_size - anchor_size
    else:
        lo, hi = ref_size - anchor_size, 0
    return int(min(max(round(d), lo), hi))


def lutra_min_members(cfg: Dict) -> int:
    """Minimum usable reference count: max(configured, downsample^2).

    Fewer distinct sub-pixel dithers than HR phases (B^2) leaves the
    sufficient statistic unconstrained; the configured minimum can only
    raise that floor, not lower it.
    """
    downsample = int(cfg.get("lutra_downsample", 2) or 2)
    return max(
        int(cfg.get("lutra_min_ref_images", 0) or 0),
        downsample * downsample,
    )


# ---------------------------------------------------------------------------
# Reference-frame discovery
# ---------------------------------------------------------------------------

# Filename tokens marking pipeline products rather than raw image frames -
# weight maps, masks, astrometry solutions and LUTRA's own outputs must not
# re-enter the reference set.
_PRODUCT_NAME_TOKENS = (
    "weight", "mask", "diff", "psf", "wcs", "astrometry", "hres",
    "corr", "axy", "match", "cat", "ldac", "bpm", "sky", "sigma",
    "rms", "var", "stack", "coadd",
)

_MJD_KEYS = ("MJD-OBS", "MJD_OBS", "MJD", "MJDOBS", "OBSMJD", "MJD_MID")
_DATE_KEYS = ("DATE-OBS", "DATE_OBS", "UTC-OBS")
_FITS_SUFFIXES = {".fits", ".fts", ".fit"}
_ISO_DATE_RE = re.compile(r"((?:19|20)\d{2})[-_](\d{2})[-_](\d{2})")


def _frame_mjd(hdr: fits.Header, fpath: str) -> Optional[float]:
    """Observation MJD from header keys, then an ISO date in the filename."""
    for key in _MJD_KEYS:
        v = hdr.get(key)
        if v not in (None, ""):
            try:
                mjd = float(v)
                if np.isfinite(mjd):
                    return mjd
            except (TypeError, ValueError):
                pass
    for key in _DATE_KEYS:
        v = hdr.get(key)
        if v not in (None, ""):
            try:
                from astropy.time import Time

                return float(Time(str(v)).mjd)
            except Exception:
                pass
    m = _ISO_DATE_RE.search(Path(fpath).name)
    if m:
        try:
            from astropy.time import Time

            return float(
                Time("%s-%s-%s" % (m.group(1), m.group(2), m.group(3))).mjd
            )
        except Exception:
            pass
    return None


def discover_lutra_references(
    ref_dir: str,
    science_fpath: str,
    cfg: Dict,
) -> List[str]:
    """Find additional same-band frames for the LUTRA reference set.

    Scans ``ref_dir`` (non-recursive) for 2-D FITS images.  With
    ``lutra_reference_require_band`` (default True) the candidate's FILTER
    must equal the science frame's - band identity is case-significant,
    ``ZTF_r`` never equals ``ZTF_R``.  With
    ``lutra_reference_max_mjd`` only frames observed before that MJD are
    taken (set it to the transient's explosion epoch so frames containing
    it never enter the reference set); frames with no readable MJD and no
    ISO date in the filename are then excluded as unsafe.  Pipeline
    products (weight maps, masks, diffs, WCS files, stacks) are skipped
    by name regardless.
    """
    out: List[str] = []
    try:
        sci_hdr = fits.getheader(science_fpath)
    except Exception as exc:
        logger.warning("LUTRA: cannot read science header (%s); discovery skipped", exc)
        return out
    sci_band = sci_hdr.get("FILTER")
    sci_real = os.path.realpath(str(science_fpath))
    require_band = bool(cfg.get("lutra_reference_require_band", True))
    max_mjd = cfg.get("lutra_reference_max_mjd", None)
    try:
        max_mjd = float(max_mjd) if max_mjd is not None else None
    except (TypeError, ValueError):
        logger.warning("LUTRA: bad lutra_reference_max_mjd %r ignored", max_mjd)
        max_mjd = None

    try:
        names = sorted(os.listdir(ref_dir))
    except OSError as exc:
        logger.warning("LUTRA: cannot list %s (%s)", ref_dir, exc)
        return out

    for name in names:
        fp = os.path.join(ref_dir, name)
        if Path(name).suffix.lower() not in _FITS_SUFFIXES or not os.path.isfile(fp):
            continue
        if os.path.realpath(fp) == sci_real:
            continue
        stem = name.lower()
        if any(tok in stem for tok in _PRODUCT_NAME_TOKENS):
            continue
        try:
            hdr = fits.getheader(fp)
        except Exception:
            continue
        try:
            if int(hdr.get("NAXIS", 0)) != 2:
                continue
        except (TypeError, ValueError):
            continue
        if require_band:
            band = hdr.get("FILTER")
            if sci_band is not None and band != sci_band:
                continue
        if max_mjd is not None:
            mjd = _frame_mjd(hdr, fp)
            if mjd is None:
                logger.info(
                    "LUTRA: %s has no usable MJD - excluded by "
                    "lutra_reference_max_mjd",
                    name,
                )
                continue
            if mjd >= max_mjd:
                continue
        out.append(fp)
    return out


def plan_lutra_members(
    anchor_shape: Tuple[int, int],
    anchor_wcs: Optional[WCS],
    frame_paths: List[str],
    cfg: Dict,
    need: int = 1,
) -> Dict:
    """Header-only pass: which frames can join the set, and on which window.

    Frames on the anchor grid (same scale/orientation within
    ``lutra_grid_scale_tol`` / ``lutra_grid_cd_tol``) may still sit on a
    different pixel window.  Their WCS offset splits into an integer
    part -- placing the frame on the anchor grid without resampling --
    and a sub-pixel part, which is the dither LUTRA uses.  A frame's
    *coverage* is the interval of anchor pixels it can supply after
    integer placement; the solver runs on the intersection of all
    coverages (the LUTRA per-image statistic has no coverage mask, so
    uncovered pixels cannot be filled honestly).

    Members fully covering the anchor never narrow the window: when at
    least ``need`` of them exist, partial-coverage members are dropped so
    the window stays maximal.  Frames without usable WCS (or when the
    anchor has none) must match the anchor shape exactly and are treated
    as co-registered.

    Returns ``{"members": [...], "window": (y0, y1, x0, x1), "skipped": [...]}``.
    """
    scale_tol = float(cfg.get("lutra_grid_scale_tol", 0.02) or 0.02)
    cd_tol = float(cfg.get("lutra_grid_cd_tol", 0.05) or 0.05)
    drift_tol = float(cfg.get("lutra_grid_drift_px", 0.3) or 0.3)
    ah, aw = int(anchor_shape[0]), int(anchor_shape[1])

    members = []
    skipped = []
    for fp in frame_paths:
        try:
            hdr = fits.getheader(str(fp))
        except Exception as exc:
            skipped.append((fp, "unreadable header: %s" % exc))
            continue
        ny = int(hdr.get("NAXIS2", 0) or 0)
        nx = int(hdr.get("NAXIS1", 0) or 0)
        if ny <= 0 or nx <= 0:
            skipped.append((fp, "no 2-D image data"))
            continue
        ref_wcs = get_wcs(hdr)
        if anchor_wcs is not None and ref_wcs is not None:
            ok, why = wcs_grid_compatible(anchor_wcs, ref_wcs, scale_tol, cd_tol)
            if not ok:
                skipped.append((fp, why))
                continue
            drift = grid_drift_px(anchor_wcs, ref_wcs, (ah, aw))
            if not np.isfinite(drift) or drift > drift_tol:
                skipped.append(
                    (
                        fp,
                        "grid drift %.2f px > %.2f px - WCS differ beyond "
                        "translation (needs a common astrometric solution)"
                        % (drift, drift_tol),
                    )
                )
                continue
            d = subpixel_shift_wcs(anchor_wcs, ref_wcs, ref_xy=(nx / 2.0, ny / 2.0))
            if d is None:
                if (ny, nx) == (ah, aw):
                    members.append(
                        {"path": fp, "shape": (ny, nx), "off": (0, 0),
                         "frac": None, "cov": (0, ah, 0, aw)}
                    )
                else:
                    skipped.append((fp, "WCS offset could not be measured"))
                continue
            oy = _placement_offset(d[0], ny, ah)
            ox = _placement_offset(d[1], nx, aw)
            frac = (d[0] - oy, d[1] - ox)
            if max(abs(frac[0]), abs(frac[1])) > 1.0:
                # Placement cannot bring the frame inside the solve
                # window's lattice: its samples would land off-domain.
                skipped.append(
                    (
                        fp,
                        "offset (%.1f, %.1f) px exceeds the window "
                        "placement range" % (d[0], d[1]),
                    )
                )
                continue
            ry0, ry1 = -oy, ny - oy
            rx0, rx1 = -ox, nx - ox
            if ry1 <= 0 or ry0 >= ah or rx1 <= 0 or rx0 >= aw:
                skipped.append((fp, "window does not overlap the anchor grid"))
                continue
            members.append(
                {
                    "path": fp,
                    "shape": (ny, nx),
                    "off": (oy, ox),
                    "frac": frac,
                    "cov": (
                        max(0, ry0), min(ah, ry1),
                        max(0, rx0), min(aw, rx1),
                    ),
                }
            )
        else:
            if (ny, nx) != (ah, aw):
                skipped.append(
                    (
                        fp,
                        "shape %s != anchor %s and no WCS to place it"
                        % ((ny, nx), (ah, aw)),
                    )
                )
                continue
            members.append(
                {"path": fp, "shape": (ny, nx), "off": (0, 0),
                 "frac": None, "cov": (0, ah, 0, aw)}
            )

    full = [m for m in members if m["cov"] == (0, ah, 0, aw)]
    if len(full) >= need:
        members = full

    if members:
        y0 = max(m["cov"][0] for m in members)
        y1 = min(m["cov"][1] for m in members)
        x0 = max(m["cov"][2] for m in members)
        x1 = min(m["cov"][3] for m in members)
        if y1 <= y0 or x1 <= x0:
            skipped.extend(
                (m["path"], "no common covered window") for m in members
            )
            members = []
            window = (0, ah, 0, aw)
        else:
            window = (y0, y1, x0, x1)
    else:
        window = (0, ah, 0, aw)

    for fp, why in skipped:
        logger.warning("LUTRA: skipping %s (%s)", fp, why)
    return {"members": members, "window": window, "skipped": skipped}


def load_lutra_set(
    anchor_image: np.ndarray,
    anchor_wcs: Optional[WCS],
    frame_paths: List[str],
    cfg: Dict,
    input_yaml=None,
    shift_method: str = "auto",
    plan: Optional[Dict] = None,
) -> Dict:
    """Load and validate frames for a LUTRA set.

    Every accepted frame is placed on the anchor grid inside
    ``plan["window"]`` (see :func:`plan_lutra_members`): translated by
    integer pixels only, so the sub-pixel dither LUTRA exploits is
    preserved.  When ``plan`` is None it is computed here; the caller may
    pass a precomputed plan to reuse its window for the anchor itself.
    ``anchor_image`` must then already be cropped to that window (or be
    the full anchor array, which is sliced internally).

    Returns a dict of aligned-per-LUTRA inputs: images (background
    subtracted, NaN-filled, window-shaped), PSF stamps, sigmas, (dy, dx)
    LR shifts relative to the anchor, and the list of accepted paths.
    """
    downsample = int(cfg.get("lutra_downsample", 2) or 2)
    psf_mode = str(cfg.get("lutra_psf", "gaussian") or "gaussian").lower()
    max_shift = float(cfg.get("lutra_max_shift_px", 0.0) or 0.0)

    if plan is None:
        plan = plan_lutra_members(
            tuple(anchor_image.shape), anchor_wcs, frame_paths, cfg
        )
    y0, y1, x0, x1 = plan["window"]
    if tuple(anchor_image.shape) == (y1 - y0, x1 - x0):
        anchor_win = np.asarray(anchor_image, dtype=float)
    else:
        anchor_win = np.asarray(anchor_image, dtype=float)[y0:y1, x0:x1]

    out = {"images": [], "psfs": [], "sigmas": [], "shifts": [], "paths": [], "fwhms": []}
    for member in plan["members"]:
        fp = member["path"]
        try:
            img, hdr = _read_fits_image(fp)
        except Exception as exc:
            logger.warning("LUTRA: skipping %s (unreadable: %s)", fp, exc)
            continue
        if img.ndim != 2 or tuple(img.shape) != tuple(member["shape"]):
            logger.warning(
                "LUTRA: skipping %s (data shape %s != header shape %s)",
                fp, tuple(img.shape), tuple(member["shape"]),
            )
            continue
        oy, ox = member["off"]
        crop = img[y0 + oy : y1 + oy, x0 + ox : x1 + ox]
        try:
            clean, _, sig = prepare_frame(crop)
        except LutraError as exc:
            logger.warning("LUTRA: skipping %s (%s)", fp, exc)
            continue
        shift = member["frac"]
        if shift_method == "fft":
            shift = None
        if shift is None:
            if shift_method == "wcs":
                logger.warning(
                    "LUTRA: skipping %s (no WCS shift; wcs method requested)", fp
                )
                continue
            shift = subpixel_shift_fft(anchor_win, clean)
            if shift is None:
                logger.warning("LUTRA: skipping %s (shift estimate failed)", fp)
                continue
        if max_shift > 0 and max(abs(shift[0]), abs(shift[1])) > max_shift:
            logger.warning(
                "LUTRA: skipping %s (|shift| %.2f px > lutra_max_shift_px)",
                fp, max(abs(shift[0]), abs(shift[1])),
            )
            continue
        psf, fwhm = frame_psf(crop, hdr, downsample, input_yaml=input_yaml, psf_mode=psf_mode)
        out["images"].append(clean)
        out["psfs"].append(psf)
        out["sigmas"].append(sig)
        out["shifts"].append((float(shift[0]), float(shift[1])))
        out["paths"].append(fp)
        out["fwhms"].append(fwhm)
    return out


# ---------------------------------------------------------------------------
# High-level drivers
# ---------------------------------------------------------------------------


def run_lutra_subtraction(
    science_fpath: str,
    reference_fpaths: List[str],
    cfg: Dict,
    input_yaml=None,
    out_dir: Optional[str] = None,
) -> Dict:
    """Run LUTRA transient detection of *science_fpath* vs a reference set.

    ``cfg`` is the ``template_subtraction`` config section.  Returns a
    dict with ``diff_path`` (science-grid FITS) and ``hres_path``.
    Raises :class:`LutraError` on unrecoverable input problems.
    """
    downsample = int(cfg.get("lutra_downsample", 2) or 2)
    padding = int(cfg.get("lutra_padding", 16) or 0)
    min_ref = lutra_min_members(cfg)
    shift_method = str(cfg.get("lutra_shift_method", "auto") or "auto").lower()
    rng = cfg.get("lutra_rng_seed", None)

    sci_img_raw, sci_hdr = _read_fits_image(science_fpath)
    if sci_img_raw.ndim != 2:
        raise LutraError("science image is not 2-D")
    sci_wcs = get_wcs(sci_hdr)
    if sci_wcs is None:
        logger.warning("LUTRA: science image has no usable WCS; shifts fall back to FFT")

    plan = plan_lutra_members(
        tuple(sci_img_raw.shape), sci_wcs, list(reference_fpaths), cfg,
        need=min_ref,
    )
    if len(plan["members"]) < min_ref:
        raise LutraError(
            "LUTRA needs >= %d reference frames on the science grid; got %d "
            "from %d candidate(s) -- check templates folder contents "
            "(same instrument/epoch set required)"
            % (min_ref, len(plan["members"]), len(list(reference_fpaths)))
        )
    y0, y1, x0, x1 = plan["window"]
    sci_h, sci_w = sci_img_raw.shape
    if (y0, y1, x0, x1) != (0, sci_h, 0, sci_w):
        logger.info(
            "LUTRA: solving on the common covered window rows %d:%d, "
            "cols %d:%d of the %s science grid",
            y0, y1, x0, x1, tuple(sci_img_raw.shape),
        )
    sci_win_raw = sci_img_raw[y0:y1, x0:x1]
    sci_clean, sci_bg, sci_sig = prepare_frame(sci_win_raw)

    ref = load_lutra_set(
        sci_clean, sci_wcs, list(reference_fpaths), cfg,
        input_yaml=input_yaml, shift_method=shift_method, plan=plan,
    )
    if len(ref["paths"]) < min_ref:
        raise LutraError(
            "LUTRA needs >= %d reference frames on the science grid; got %d "
            "from %d candidate(s) -- check templates folder contents "
            "(same instrument/epoch set required)"
            % (min_ref, len(ref["paths"]), len(list(reference_fpaths)))
        )

    sci_psf, sci_fwhm = frame_psf(
        sci_win_raw, sci_hdr, downsample, input_yaml=input_yaml,
        psf_mode=str(cfg.get("lutra_psf", "gaussian") or "gaussian").lower(),
    )

    # Work in ~unit-noise units: the library's pseudo-inverse uses a
    # fixed reciprocal threshold calibrated for sigma ~ 1, while real
    # frames carry sigma ~ tens of ADU - at that scale every Fisher
    # singular value falls below the threshold and the statistic is
    # zeroed.  Dividing images and sigmas by a common factor rescales
    # the amplitude map by the inverse factor, undone on output.
    flux_scale = float(np.median([sci_sig] + list(ref["sigmas"])))
    if not np.isfinite(flux_scale) or flux_scale <= 0:
        flux_scale = 1.0

    summary = undersampled_summary_image(
        lr_size=tuple(sci_clean.shape),
        downsample=downsample,
        padding_size=padding,
        rng=rng,
    )
    summary.add_images_to_summary(
        [im / flux_scale for im in ref["images"]],
        ref["psfs"],
        [s / flux_scale for s in ref["sigmas"]],
        shifts=ref["shifts"], shifts_lr=True, centered_psf=True,
    )

    # Science frame anchors the output grid: its shift is (0, 0).  When
    # the science image has no WCS, reference shifts were already
    # estimated by cross-correlation against the science image itself,
    # which is consistent with the (0, 0) anchor.
    sci_shift = (0.0, 0.0)
    diff_hr = summary.find_transients(
        [sci_clean / flux_scale], [sci_psf], [sci_sig / flux_scale],
        shifts=[sci_shift], shifts_lr=True,
        centered_psf=True, normalization="counts",
    )
    diff_hr = np.asarray(diff_hr, dtype=float) * flux_scale

    science_dir = Path(out_dir) if out_dir else Path(science_fpath).parent
    base_name = Path(science_fpath).name
    difference_fpath = str(science_dir / f"diff_{base_name}")
    stem, ext = os.path.splitext(difference_fpath)
    hres_fpath = f"{stem}_hres{ext}"
    amp_fpath = f"{stem}_amplitude{ext}"
    amp_hres_fpath = f"{stem}_hres_amplitude{ext}"

    # Product semantics
    # -----------------
    # find_transients returns a flux-AMPLITUDE statistic: the value at a
    # point-source position ~ its flux, spread as a broad matched-filter
    # bump over the cell's B^2 HR phases (with negative wings - its
    # integral is not flux).  The per-cell-max amplitude view is the right
    # DETECTION product, but its max() also applies a ~+1 sigma positive
    # bias to every noise cell, so aperture photometry on it is
    # meaningless.
    #
    # The photometry product is therefore a RECONSTRUCTION: detected
    # sources (local maxima above the MAD noise floor, plus the science
    # target position unconditionally) are rendered as flux*PSF deltas --
    # a true difference-image model whose aperture sums recover the
    # measured flux with a zero noise floor.  ``diff_`` is that render
    # binned to the science grid; ``_hres`` is the same at
    # super-resolution.  Sources below the detection threshold are absent
    # from the render (standard detection-vs-forced tradeoff).
    from scipy.ndimage import map_coordinates, maximum_filter
    from scipy.signal import fftconvolve

    nan_hr = ~np.isfinite(diff_hr)
    amp_lr_win = block_max_lr(diff_hr, downsample)
    _ny_w, _nx_w = amp_lr_win.shape

    det_nsigma = float(cfg.get("lutra_detect_nsigma", 5.0) or 5.0)
    _med = np.nanmedian(amp_lr_win)
    _mad = 1.4826 * np.nanmedian(np.abs(amp_lr_win - _med))
    thresh = _med + det_nsigma * _mad if np.isfinite(_mad) else np.inf

    # One detection per bump: the matched-filter response spans several
    # cells, so require a local max at ~PSF scale or the same source is
    # rendered repeatedly.
    _nms = int(2 * np.ceil(sci_fwhm) + 1)
    _locmax = (
        np.nan_to_num(amp_lr_win, nan=-np.inf)
        == maximum_filter(np.nan_to_num(amp_lr_win, nan=-np.inf), size=_nms)
    )
    delta_hr = np.zeros_like(diff_hr)
    n_det = 0
    for cy, cx in np.argwhere(
        _locmax & np.isfinite(amp_lr_win) & (amp_lr_win > thresh)
    ):
        _sub = diff_hr[
            cy * downsample : (cy + 1) * downsample,
            cx * downsample : (cx + 1) * downsample,
        ]
        _iy, _ix = np.unravel_index(np.nanargmax(_sub), _sub.shape)
        delta_hr[cy * downsample + _iy, cx * downsample + _ix] = amp_lr_win[
            cy, cx
        ]
        n_det += 1
    # Forced render at the configured science target pixel: interpolating
    # the amplitude map at the exact position (not the cell max) keeps
    # forced photometry meaningful for marginal and non-detections.
    try:
        _tx = float((input_yaml or {}).get("target_x_pix"))
        _ty = float((input_yaml or {}).get("target_y_pix"))
        _tw_y = _ty - y0
        _tw_x = _tx - x0
        if 0 <= _tw_y < _ny_w and 0 <= _tw_x < _nx_w:
            _hr_y = _tw_y * downsample + (downsample - 1) / 2.0
            _hr_x = _tw_x * downsample + (downsample - 1) / 2.0
            _tv = float(
                map_coordinates(
                    np.nan_to_num(diff_hr, nan=0.0),
                    [[_hr_y], [_hr_x]],
                    order=1,
                    mode="nearest",
                )[0]
            )
            _iy = int(round(_hr_y))
            _ix = int(round(_hr_x))
            if np.isfinite(_tv):
                delta_hr[_iy, _ix] = _tv
    except (TypeError, ValueError):
        pass

    psf_hr = np.asarray(sci_psf, dtype=float)
    _s = psf_hr.sum()
    if np.isfinite(_s) and _s != 0:
        psf_hr = psf_hr / _s
    conv_hr = fftconvolve(delta_hr, psf_hr, mode="same")

    # Cells the reference set never covered stay NaN in every product.
    cell_nan = np.zeros((_ny_w, _nx_w), dtype=bool)
    if nan_hr.any():
        cell_nan = (
            nan_hr[: _ny_w * downsample, : _nx_w * downsample]
            .reshape(_ny_w, downsample, _nx_w, downsample)
            .all(axis=(1, 3))
        )

    conv_lr_win = block_sum_lr(conv_hr, downsample)
    conv_lr_win[cell_nan[: conv_lr_win.shape[0], : conv_lr_win.shape[1]]] = (
        np.nan
    )

    # The solve ran on the common covered window: place every product
    # back on the full science grid, NaN where no reference covered.
    def _pad_lr(win):
        out = np.full(sci_img_raw.shape, np.nan)
        out[y0 : y0 + win.shape[0], x0 : x0 + win.shape[1]] = win
        return out

    def _pad_hr(win):
        out = np.full((sci_h * downsample, sci_w * downsample), np.nan)
        out[
            y0 * downsample : y0 * downsample + win.shape[0],
            x0 * downsample : x0 * downsample + win.shape[1],
        ] = win
        return out

    diff_lr = _pad_lr(conv_lr_win)
    conv_hr_full = _pad_hr(conv_hr)
    amp_lr = _pad_lr(amp_lr_win)
    amp_hr_full = _pad_hr(diff_hr)

    _flux_note = (
        "flux-density reconstruction: detected sources rendered as "
        "flux*PSF - aperture photometry recovers the measured flux; "
        "sub-threshold structure is absent (LUTRADET sets the floor)"
    )
    _amp_note = (
        "flux-amplitude map: value at a point source ~ its flux "
        "(detection statistic, not a flux-density image)"
    )

    def _hdr_common(hdr):
        hdr["SUBALGO"] = "lutra"
        hdr["SUBREQ"] = "lutra"
        hdr["LUTRAB"] = (downsample, "LUTRA undersampling factor")
        hdr["LUTRANR"] = (len(ref["paths"]), "LUTRA reference frames used")
        hdr["LUTRAWIN"] = (
            "%d:%d,%d:%d" % (y0, y1, x0, x1),
            "LUTRA solve window rows,cols",
        )
        hdr["BUNIT"] = "counts"
        return hdr

    hdr_lr = _hdr_common(sci_hdr.copy())
    hdr_lr["LUTRATYP"] = ("fluxdensity", "detected sources rendered as flux*PSF")
    hdr_lr["LUTRADET"] = (
        float(thresh) if np.isfinite(thresh) else -1.0,
        "detection threshold (counts) for render",
    )
    hdr_lr["LUTRAND"] = (n_det, "sources rendered in flux-density product")
    hdr_lr["DIFFHR"] = (os.path.basename(hres_fpath), "LUTRA high-resolution product")
    hdr_lr["DIFFAMP"] = (os.path.basename(amp_fpath), "LUTRA detection-amplitude product")
    hdr_lr["COMMENT"] = _flux_note
    fits.writeto(difference_fpath, diff_lr.astype(np.float32), hdr_lr, overwrite=True)

    hdr_hr = _hdr_common(scale_header_hr(sci_hdr, downsample, conv_hr_full.shape))
    hdr_hr["LUTRATYP"] = ("fluxdensity", "detected sources rendered as flux*PSF")
    hdr_hr["LUTRADET"] = (
        float(thresh) if np.isfinite(thresh) else -1.0,
        "detection threshold (counts) for render",
    )
    hdr_hr["COMMENT"] = _flux_note
    fits.writeto(hres_fpath, conv_hr_full.astype(np.float32), hdr_hr, overwrite=True)

    hdr_amp = _hdr_common(sci_hdr.copy())
    hdr_amp["LUTRATYP"] = ("ampmax", "science-grid max of HR amplitude map")
    hdr_amp["COMMENT"] = _amp_note
    fits.writeto(amp_fpath, amp_lr.astype(np.float32), hdr_amp, overwrite=True)

    hdr_ahr = _hdr_common(scale_header_hr(sci_hdr, downsample, amp_hr_full.shape))
    hdr_ahr["LUTRATYP"] = ("amp", "HR delta-source flux-amplitude map")
    hdr_ahr["COMMENT"] = _amp_note
    fits.writeto(amp_hres_fpath, amp_hr_full.astype(np.float32), hdr_ahr, overwrite=True)

    logger.info(
        "LUTRA subtraction: %d reference frames, B=%d -> %s (+ %s, + %s)",
        len(ref["paths"]), downsample,
        os.path.basename(difference_fpath), os.path.basename(hres_fpath),
        os.path.basename(amp_fpath),
    )
    return {
        "diff_path": difference_fpath,
        "hres_path": hres_fpath,
        "amp_path": amp_fpath,
        "amp_hres_path": amp_hres_fpath,
        "n_ref": len(ref["paths"]),
        "ref_paths": list(ref["paths"]),
        "shifts": list(ref["shifts"]),
        "fwhms": list(ref["fwhms"]),
        "downsample": downsample,
        "science_sigma": sci_sig,
        "science_bg": sci_bg,
    }


def run_lutra_coadd(
    frame_paths: List[str],
    cfg: Dict,
    input_yaml=None,
    out_fpath: Optional[str] = None,
) -> Dict:
    """LUTRA coaddition of a stackable group -> super-resolution FITS.

    The first frame anchors the output grid.  ``cfg`` is the
    ``stacking`` config section (``lutra_*`` keys are shared with the
    subtraction block and may also be set at top level there).
    """
    downsample = int(cfg.get("lutra_downsample", 2) or 2)
    padding = int(cfg.get("lutra_padding", 16) or 0)
    min_images = max(
        int(cfg.get("lutra_min_images", 0) or 0),
        downsample * downsample,
    )
    rng = cfg.get("lutra_rng_seed", None)
    shift_method = str(cfg.get("lutra_shift_method", "auto") or "auto").lower()

    anchor_img_raw, anchor_hdr = _read_fits_image(frame_paths[0])
    anchor_wcs = get_wcs(anchor_hdr)
    anchor_h, anchor_w = anchor_img_raw.shape

    plan = plan_lutra_members(
        tuple(anchor_img_raw.shape), anchor_wcs, list(frame_paths[1:]), cfg,
        need=min_images - 1,
    )
    if 1 + len(plan["members"]) < min_images:
        raise LutraError(
            "LUTRA stack needs >= %d frames on a common grid; got %d of %d"
            % (min_images, 1 + len(plan["members"]), len(frame_paths))
        )
    y0, y1, x0, x1 = plan["window"]
    if (y0, y1, x0, x1) != (0, anchor_h, 0, anchor_w):
        logger.info(
            "LUTRA: stacking on the common covered window rows %d:%d, "
            "cols %d:%d of the %s anchor grid",
            y0, y1, x0, x1, tuple(anchor_img_raw.shape),
        )
    anchor_win_raw = anchor_img_raw[y0:y1, x0:x1]
    anchor_clean, _, anchor_sig = prepare_frame(anchor_win_raw)
    anchor_psf, anchor_fwhm = frame_psf(
        anchor_win_raw, anchor_hdr, downsample, input_yaml=input_yaml,
        psf_mode=str(cfg.get("lutra_psf", "gaussian") or "gaussian").lower(),
    )

    rest = load_lutra_set(
        anchor_clean, anchor_wcs, list(frame_paths[1:]), cfg,
        input_yaml=input_yaml, shift_method=shift_method, plan=plan,
    )
    n_ok = 1 + len(rest["paths"])
    if n_ok < min_images:
        raise LutraError(
            "LUTRA stack needs >= %d frames on a common grid; got %d of %d"
            % (min_images, n_ok, len(frame_paths))
        )

    images = [anchor_clean] + rest["images"]
    psfs = [anchor_psf] + rest["psfs"]
    sigmas = [anchor_sig] + rest["sigmas"]
    shifts = [(0.0, 0.0)] + rest["shifts"]

    # Same unit-noise scaling as run_lutra_subtraction (see there):
    # rescales the amplitude map by the inverse factor, undone below.
    flux_scale = float(np.median(sigmas))
    if not np.isfinite(flux_scale) or flux_scale <= 0:
        flux_scale = 1.0

    summary = undersampled_summary_image(
        lr_size=tuple(anchor_clean.shape),
        downsample=downsample,
        padding_size=padding,
        rng=rng,
    )
    summary.add_images_to_summary(
        [im / flux_scale for im in images],
        psfs,
        [s / flux_scale for s in sigmas],
        shifts=shifts, shifts_lr=True, centered_psf=True,
    )
    coadd_hr = np.asarray(
        summary.get_hypothesis_mapping(normalization="counts"), dtype=float
    ) * flux_scale
    # Solved on the common covered window: place back on the full HR
    # anchor grid, NaN where uncovered.
    coadd_hr_full = np.full(
        (anchor_h * downsample, anchor_w * downsample), np.nan
    )
    coadd_hr_full[
        y0 * downsample : y0 * downsample + coadd_hr.shape[0],
        x0 * downsample : x0 * downsample + coadd_hr.shape[1],
    ] = coadd_hr
    coadd_hr = coadd_hr_full

    if out_fpath is None:
        anchor = Path(frame_paths[0])
        out_fpath = str(anchor.parent / f"lutra_stack_{anchor.name}")

    # The counts-normalised hypothesis map is a flux-AMPLITUDE product:
    # the value at a point-source position is its best flux estimate.
    psf_out = None
    try:
        p_eff = np.asarray(summary.get_psf_like(centered=True), dtype=float)
        s = float(p_eff.sum())
        if np.isfinite(s) and s > 0:
            p_eff = p_eff / s
            stem, ext = os.path.splitext(out_fpath)
            psf_out = f"{stem}_psf{ext}"
            ph = fits.Header()
            ph["LUTRATYP"] = ("epsf", "LUTRA effective summary PSF (unit sum)")
            fits.writeto(psf_out, p_eff.astype(np.float32), ph, overwrite=True)
    except Exception as exc:
        logger.debug("LUTRA: could not write effective PSF: %s", exc)
        psf_out = None

    hdr_hr = scale_header_hr(anchor_hdr, downsample, coadd_hr.shape)
    hdr_hr["STACKMTH"] = ("lutra", "Stacking method")
    hdr_hr["NSTACK"] = (n_ok, "Frames in LUTRA stack")
    hdr_hr["LUTRAB"] = (downsample, "LUTRA undersampling factor")
    hdr_hr["LUTRATYP"] = ("amp", "HR delta-source flux-amplitude map")
    hdr_hr["BUNIT"] = "counts"
    hdr_hr["COMMENT"] = (
        "flux-amplitude map: value at a point source ~ its flux "
        "(not a flux-density image)"
    )
    if psf_out:
        hdr_hr["LUTRAPSF"] = (os.path.basename(psf_out), "Effective summary PSF")
    fits.writeto(out_fpath, coadd_hr.astype(np.float32), hdr_hr, overwrite=True)

    logger.info(
        "LUTRA coadd: %d frames, B=%d -> %s", n_ok, downsample, os.path.basename(out_fpath)
    )
    return {
        "stack_path": out_fpath,
        "psf_path": psf_out,
        "n_in": n_ok,
        "members": [frame_paths[0]] + list(rest["paths"]),
        "downsample": downsample,
    }
