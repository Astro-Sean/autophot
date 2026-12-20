"""
Drop-in module: ImageDistortionCorrector
Purpose:
  - Build SExtractor catalogs tuned for alignment (optional PSFEx)
  - Cross-match science/reference sources into 1<->1 tables, using extended sources as alignment anchors
  - Align via SCAMP+SWarp, or Reproject (WCS), then AstroAlign on failure
  - Refine WCS with SCAMP (.head handling fixed)
  - Optimize convolution kernel if FWHM is available in the header
Key guarantees:
  - After filter_matched_sources(): same length catalogs, row i in science <-> row i in reference, shared MATCH_ID
External tools required on PATH:
  - sex, psfex (optional), scamp, swarp
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from typing import Dict, List, Optional, Tuple, Union

import astroalign as aa
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpatheffects
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table

# reproject is optional - used for the WCS-based fallback alignment path
try:
    from reproject import reproject_interp, reproject_adaptive

    HAS_REPROJECT = True
    # Optional kwargs (e.g. despike_jacobian) vary by reproject version
    import inspect as _inspect

    _ADAPTIVE_PARAMS = set(_inspect.signature(reproject_adaptive).parameters.keys())
except ImportError:
    HAS_REPROJECT = False
    _ADAPTIVE_PARAMS = set()
from astropy.visualization import ZScaleInterval
import astropy.wcs as WCS
from matplotlib.patches import Circle
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.linear_model import RANSACRegressor
from scipy.optimize import minimize
from concurrent.futures import ThreadPoolExecutor
import astropy.units as u

from ..core.functions import (
    remove_wcs_from_header,
    log_warning_from_exception,
    resolve_verbose_level,
    clean_subprocess_log,
    refresh_sibling_weight_map,
    invalidate_fits_cache,
    stat_block,
    DEFAULT_VIZIER_SERVER,
    scamp_vizier_servers,
)
from ..pipeline.wcs import get_wcs, _normalize_projection_codes
from .run_sex import SExtractorWrapper


def _normalize_head_file(head_path: Union[str, Path]) -> bool:
    """Normalize SCAMP .head WCS so SWarp recognizes SIP/TPV distortion.

    SCAMP writes PV/SIP distortion keywords but often leaves CTYPE as
    plain RA---TAN/DEC--TAN.  SWarp (and astropy) may then treat the WCS
    as linear and ignore the distortion during resampling, causing
    subpixel misalignments across the field.  This helper rewrites the
    .head with consistent TPV or TAN-SIP CTYPE codes.

    Parameters
    ----------
    head_path : str or Path
        Path to the .head file to normalize in place.

    Returns
    -------
    bool
        True if the file was normalized successfully, False otherwise.
    """
    try:
        _hp = Path(head_path)
        if not _hp.is_file():
            return False
        _hdr = fits.Header.fromtextfile(str(_hp))
        _hdr_norm = _normalize_projection_codes(_hdr, inplace=False)
        if _hdr_norm.tostring() != _hdr.tostring():
            _hdr_norm.totextfile(str(_hp), overwrite=True)
        return True
    except Exception:
        return False


def _safe_world2pix(wcs_obj, ra, dec, origin=0):
    """
    ``wcs.all_world2pix`` with ``quiet=True`` so non-converging points
    return NaN instead of raising ``astropy.wcs.NoConvergence``.

    The ``quiet`` kwarg was added in astropy 4.0.  On older versions we fall
    back to the plain call wrapped in a try/except so callers never see the
    exception and can test ``np.isfinite`` instead.
    """
    try:
        return wcs_obj.all_world2pix(ra, dec, origin, quiet=True)
    except TypeError:
        # astropy < 4.0: quiet kwarg not supported
        try:
            return wcs_obj.all_world2pix(ra, dec, origin)
        except Exception:
            _nan = np.full_like(np.atleast_1d(ra), np.nan, dtype=float)
            return _nan, _nan.copy()
    except Exception:
        _nan = np.full_like(np.atleast_1d(ra), np.nan, dtype=float)
        return _nan, _nan.copy()


class ImageDistortionCorrector:
    """
    Process astronomical images with SExtractor, SCAMP, SWarp, and AstroAlign,
    using extended sources as alignment anchors and optimizing the convolution kernel if FWHM is available.
    """

    # --------------------------- Default tool configs ---------------------------
    DEFAULT_SEX_CONFIG = {
        "CATALOG_TYPE": "FITS_LDAC",
        "DETECT_THRESH": 1.5,
        "ANALYSIS_THRESH": 1.2,
        "DETECT_MINAREA": 3,
        "BACK_SIZE": 32,
        "DEBLEND_NTHRESH": 64,
        # AUTO estimates the background mesh: MANUAL writes no BACK_VALUE
        # (implicit 0), so an image that still carries positive sky sits
        # entirely above DETECT_THRESH and merges into one giant object.
        "BACK_TYPE": "AUTO",
        "DEBLEND_MINCONT": 0.001,
        "BACK_FILTERSIZE": 5,
        "FILTER": "Y",
        "CLEAN": "Y",
        "CLEAN_PARAM": 1,
        "PHOT_APERTURES": 10,
        "VERBOSE_TYPE": "QUIET",
    }

    # Alignment-specific SExtractor config overrides: more sensitive detection for sparse fields
    # These are applied on top of DEFAULT_SEX_CONFIG
    ALIGNMENT_SEX_CONFIG = {
        "DETECT_THRESH": 0.8,  # Lower threshold for fainter sources in sparse fields
        "ANALYSIS_THRESH": 0.5,  # Lower analysis threshold
        "DETECT_MINAREA": 1,  # Smaller minimum area for compact sources
        "BACK_SIZE": 32,  # Smaller background mesh for better local estimate in sparse fields
        "DEBLEND_NTHRESH": 32,  # More deblending thresholds to split overlapping extended sources
        "DEBLEND_MINCONT": 0.005,  # Moderate contrast to deblend blended galaxies
        "BACK_FILTERSIZE": 3,
        "MEMORY_PIXSTACK": 300000,  # Increase pixel stack to avoid overflow warnings
        "CLEAN": "N",  # Disable cleaning to avoid removing faint sources
    }

    # Maximum FWHM (pixels) for sources used in alignment; sources with FWHM > this are excluded
    ALIGNMENT_MAX_FWHM_PIX = 100.0

    # Crowded-field overrides: maximize source detection (tighter deblending, smaller back mesh, lower thresholds)
    CROWDED_SEX_CONFIG = {
        "DEBLEND_MINCONT": 0.0001,
        "DEBLEND_NTHRESH": 128,
        "BACK_SIZE": 16,
        "BACK_FILTERSIZE": 3,
        "DETECT_MINAREA": 2,
        "DETECT_THRESH": 1.2,
        "ANALYSIS_THRESH": 1.0,
    }

    DEFAULT_SCAMP_CONFIG = {
        "SOLVE_ASTROM": "Y",
        "SOLVE_PHOTOM": "N",  # Alignment-only; photometric solution unused and wastes time
        "REF_TIMEOUT": 60,
        "REF_SERVER": DEFAULT_VIZIER_SERVER,
        "DISTORT_DEGREES": None,  # Will be set from config
        "MATCH": "Y",
        "MATCH_RESOL": 0,
        "MATCH_FLIPPED": "Y",
        "WRITE_XML": "Y",
        "VERBOSE_TYPE": "LOG",
        # Input LDAC centroid columns (windowed, most accurate)
        "CENTROID_KEYS": "XWIN_IMAGE,YWIN_IMAGE",
        "CENTROIDERR_KEYS": "ERRAWIN_IMAGE,ERRBWIN_IMAGE,ERRTHETAWIN_IMAGE",
        "DISTORT_KEYS": "XWIN_IMAGE,YWIN_IMAGE",
        # Reference catalog column names (science LDAC used as ASTREFCAT_NAME).
        # The science LDAC contains XWIN_WORLD/YWIN_WORLD as its windowed world
        # coordinates - these are what SCAMP expects for ASTREFCENT_KEYS when the
        # reference catalog is an LDAC (not an online catalog like GAIA).
        "ASTREF_WEIGHT": 1,
        "ASTREFMAG_KEY": "MAG_AUTO",
        "ASTREFMAGERR_KEY": "MAGERR_AUTO",
        "ASTREFCENT_KEYS": "XWIN_WORLD,YWIN_WORLD",
        "ASTREFERR_KEYS": "ERRA_WORLD,ERRB_WORLD,ERRTHETA_WORLD",
        "ELLIPTICITY_MAX": 0.5,
        "MOSAIC_TYPE": "UNCHANGED",
        "STABILITY_TYPE": "EXPOSURE",
        "SN_THRESHOLDS": "3.0,100000.0",
    }

    DEFAULT_SWARP_CONFIG = {
        "COMBINE": "N",
        "COMBINE_TYPE": "MEDIAN",
        "INTERPOLATE": "N",
        "OVERSAMPLING": 0,
        "SUBTRACT_BACK": "N",
        "RESAMPLE": "Y",
        "RESAMPLE_DIR": ".",
        "RESAMPLE_SUFFIX": ".resamp.fits",
        "WRITE_XML": "Y",
        "VERBOSE_TYPE": "LOG",
        "BLANK_BADPIXELS": "Y",
        "FILL_VALUE": "NAN",
        "CELESTIAL_TYPE": "NATIVE",
        "PROJECTION_TYPE": "TAN",
        "FSCALASTRO_TYPE": "NONE",
        "COPY_KEYWORDS": "TELESCOP,FILTER,INSTRUME,EXPTIME,GAIN,OBSMJD,RDNOISE,APER,FWHM",
    }

    # ---------------------------- Constructor / logger ----------------------------
    def __init__(
        self,
        input_yaml,
        verbose_level: int | None = None,
        delete_originals: bool = True,
    ):
        """
        Initialize the ImageDistortionCorrector.

        Args:
            input_yaml: Configuration YAML for the pipeline.
            verbose_level: Logging verbosity (0: quiet, 1: info, 2: verbose);
                None reads ``global_verbose_level`` from *input_yaml*.
            delete_originals: Remove original FITS after creating *_align products.
        """
        if verbose_level is None:
            verbose_level = (input_yaml or {}).get("global_verbose_level", 1)
        self.verbose_level = resolve_verbose_level(verbose_level)
        self.delete_originals = delete_originals
        self.logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        self.default_threads = 4
        self._executables: Dict[str, str] = {}
        self._temp_dirs: set[str] = set()
        self.cleanup_intermediate = True
        self.input_yaml = input_yaml
        # Allow user to keep SCAMP logs for debugging
        iy = getattr(self, "input_yaml", None) or {}
        ts = iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
        self.preserve_scamp_logs = bool(ts.get("preserve_scamp_logs", False))
        self.sextractor = SExtractorWrapper(input_yaml)

    # ---------------------------- GAIA cache helpers ----------------------------

    def _get_gaia_cache_dir(self) -> Path:
        """Return the persistent GAIA cache directory path."""
        iy = getattr(self, "input_yaml", None) or {}
        ts = iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
        cache_dir = ts.get("gaia_cache_dir")
        if cache_dir:
            path = Path(cache_dir).expanduser()
        else:
            # Default: store cache alongside reduced data so it travels with the dataset.
            fits_dir = iy.get("fits_dir") if isinstance(iy, dict) else None
            if fits_dir:
                fits_path = Path(fits_dir)
                reduced_dir = fits_path.parent / (fits_path.name + "_REDUCED")
                path = reduced_dir / "scamp_gaia_cache"
            else:
                # Try to infer from current working directory if it ends with _REDUCED
                cwd = Path.cwd()
                if cwd.name.endswith("_REDUCED"):
                    path = cwd / "scamp_gaia_cache"
                else:
                    # Try fpath (output directory) if available
                    fpath = iy.get("fpath") if isinstance(iy, dict) else None
                    if fpath:
                        fpath_dir = Path(fpath).parent
                        if fpath_dir.name.endswith("_REDUCED"):
                            path = fpath_dir / "scamp_gaia_cache"
                        else:
                            path = Path.home() / ".autophot" / "scamp_gaia_cache"
                    else:
                        path = Path.home() / ".autophot" / "scamp_gaia_cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _gaia_cache_ttl_seconds(self) -> float:
        """Return cache TTL in seconds (default 30 days)."""
        iy = getattr(self, "input_yaml", None) or {}
        ts = iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
        days = ts.get("gaia_cache_ttl_days", 30)
        return float(days) * 86400.0

    def _compute_gaia_cache_key(self, catalog_path: str) -> str:
        """Compute a cache key from the target coordinates in input_yaml.

        All images of the same field share the same target RA/Dec, so they
        all get the same cache key.  Falls back to the catalog's median world
        coordinates only when target_ra/target_dec are not available.
        """
        cat_path = Path(catalog_path)
        try:
            # Prefer target coordinates from input_yaml - constant per field
            iy = getattr(self, "input_yaml", None) or {}
            target_ra = iy.get("target_ra")
            target_dec = iy.get("target_dec")

            if target_ra is not None and target_dec is not None:
                ra_r = round(float(target_ra), 2)
                dec_r = round(float(target_dec), 2)
                key_str = f"{ra_r:.2f}_{dec_r:.2f}_30.0"
                return hashlib.md5(key_str.encode()).hexdigest()

            # Fallback: median world coordinates from the catalog itself
            if not cat_path.exists():
                return hashlib.md5(cat_path.name.encode()).hexdigest()
            with fits.open(str(cat_path)) as hdul:
                data_hdu = None
                for hdu in hdul:
                    if hasattr(hdu, "columns"):
                        cols = [c.name for c in hdu.columns]
                        if "XWIN_WORLD" in cols and "YWIN_WORLD" in cols:
                            data_hdu = hdu
                            break
                        if "ALPHA_J2000" in cols and "DELTA_J2000" in cols:
                            data_hdu = hdu
                            break
                if data_hdu is None or len(data_hdu.data) == 0:
                    return hashlib.md5(cat_path.name.encode()).hexdigest()

                cols = [c.name for c in data_hdu.columns]
                ra = data_hdu.data[
                    "XWIN_WORLD" if "XWIN_WORLD" in cols else "ALPHA_J2000"
                ]
                dec = data_hdu.data[
                    "YWIN_WORLD" if "YWIN_WORLD" in cols else "DELTA_J2000"
                ]
                ra = np.asarray(ra, dtype=float)
                dec = np.asarray(dec, dtype=float)
                valid = np.isfinite(ra) & np.isfinite(dec)
                if not valid.any():
                    return hashlib.md5(cat_path.name.encode()).hexdigest()

                center_ra = float(np.median(ra[valid]))
                center_dec = float(np.median(dec[valid]))
                ra_r = round(center_ra, 2)
                dec_r = round(center_dec, 2)
                key_str = f"{ra_r:.2f}_{dec_r:.2f}_30.0"
                return hashlib.md5(key_str.encode()).hexdigest()
        except Exception:
            return hashlib.md5(cat_path.name.encode()).hexdigest()

    def _find_cached_gaia_catalog(self, cache_key: str) -> Optional[Path]:
        """Return path to cached GAIA catalog if it exists and is fresh."""
        cache_dir = self._get_gaia_cache_dir()
        cat_path = cache_dir / f"{cache_key}_gaia_dr3.cat"
        meta_path = cache_dir / f"{cache_key}_gaia_dr3.json"
        if not cat_path.exists():
            return None
        if not meta_path.exists():
            # No metadata: treat as stale to be safe
            return None
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            created = meta.get("created", 0)
            ttl = self._gaia_cache_ttl_seconds()
            if time.time() - created > ttl:
                self.logger.debug("GAIA cache entry expired for key %s", cache_key)
                return None
            self.logger.debug("GAIA cache hit: %s", cat_path)
            return cat_path
        except Exception:
            return None

    def _save_gaia_catalog_to_cache(
        self, temp_cat_path: str, cache_key: str
    ) -> Optional[Path]:
        """Move a SCAMP-downloaded GAIA catalog into the persistent cache.

        SCAMP's SAVE_REFCATALOG writes columns like X_WORLD/Y_WORLD/MAG,
        but our DEFAULT_SCAMP_CONFIG expects XWIN_WORLD/YWIN_WORLD/MAG_AUTO
        when ASTREF_CATALOG=FILE.  We rename the columns on the way into the
        cache so that subsequent cache hits work transparently.
        """
        temp_path = Path(temp_cat_path)
        if not temp_path.exists():
            return None
        cache_dir = self._get_gaia_cache_dir()
        cat_path = cache_dir / f"{cache_key}_gaia_dr3.cat"
        meta_path = cache_dir / f"{cache_key}_gaia_dr3.json"
        try:
            with fits.open(str(temp_path)) as hdul:
                new_hdul = fits.HDUList()
                for hdu in hdul:
                    if hasattr(hdu, "columns"):
                        # Rebuild table so we can safely add columns
                        tbl = Table(hdu.data)
                        rename_map = {
                            "X_WORLD": "XWIN_WORLD",
                            "Y_WORLD": "YWIN_WORLD",
                            "MAG": "MAG_AUTO",
                            "MAGERR": "MAGERR_AUTO",
                        }
                        changed = False
                        for old_name, new_name in rename_map.items():
                            if (
                                old_name in tbl.colnames
                                and new_name not in tbl.colnames
                            ):
                                tbl.rename_column(old_name, new_name)
                                changed = True
                        # Add dummy ERRTHETA_WORLD if missing (ASTREFERR_KEYS expects it)
                        if (
                            "ERRA_WORLD" in tbl.colnames
                            and "ERRB_WORLD" in tbl.colnames
                            and "ERRTHETA_WORLD" not in tbl.colnames
                        ):
                            tbl["ERRTHETA_WORLD"] = np.zeros(len(tbl), dtype=np.float32)
                            changed = True
                        if changed:
                            tbl.meta["COMMENT"] = (
                                "Renamed GAIA columns for SCAMP FILE mode"
                            )
                        new_hdu = fits.table_to_hdu(tbl)
                        new_hdu.header["EXTNAME"] = hdu.name
                        new_hdul.append(new_hdu)
                    else:
                        new_hdul.append(hdu.copy())
                # Atomic write via unique temp name + rename. The pid suffix
                # matters: parallel image workers share the same cache key, and
                # a fixed ".tmp" name would let two writers interleave on the
                # same temp file before either renames it.
                tmp_cat = cat_path.with_name(f"{cat_path.name}.{os.getpid()}.tmp")
                new_hdul.writeto(str(tmp_cat), overwrite=True)
                os.replace(str(tmp_cat), str(cat_path))

            meta = {
                "created": time.time(),
                "catalog": "GAIA-DR3",
                "cache_key": cache_key,
            }
            tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
            with open(tmp_meta, "w") as f:
                json.dump(meta, f)
            os.replace(str(tmp_meta), str(meta_path))
            self.logger.info("Cached GAIA catalog to %s", cat_path)
            return cat_path
        except Exception as e:
            self.logger.warning("Failed to save GAIA catalog to cache: %s", e)
            return None

    # -------------------------------- Utilities --------------------------------
    @staticmethod
    def _header_indicates_resampled(header) -> bool:
        """Return True if the FITS header suggests the image was already resampled (e.g. by SWarp)."""
        for key in ("RESAMPLED", "SWARPED", "RESAMPLE"):
            if key not in header:
                continue
            header_value = header[key]
            if isinstance(header_value, bool) and header_value:
                return True
            if isinstance(header_value, str) and header_value.upper() in (
                "T",
                "TRUE",
                "Y",
                "YES",
                "1",
            ):
                return True
            if isinstance(header_value, (int, float)) and header_value:
                return True
        return False

    @staticmethod
    def _header_indicates_scamp(
        header, pattern: str = "Astrometric solution by SCAMP"
    ) -> bool:
        """Return True if the FITS header has HISTORY or COMMENT indicating a SCAMP astrometric solution."""
        pattern_lower = pattern.lower()
        for key in ("HISTORY", "COMMENT"):
            if key not in header:
                continue
            # Header can have multiple cards with the same keyword
            for card in header.cards:
                if card.keyword != key:
                    continue
                history_text = str(card.value).strip() if card.value is not None else ""
                if pattern_lower in history_text.lower():
                    return True
        return False

    @staticmethod
    def _ascii_safe(line: str) -> str:
        """Return ``line`` as ASCII: each non-ASCII char becomes '?' so tool
        output stays safe for ASCII-only log handling."""
        return "".join((ch if ord(ch) < 128 else "?") for ch in line)

    def _create_conv_file(
        self,
        path: str,
        fwhm_pixels: float = 3.0,
        aperture_radius: Optional[float] = None,
        scale_half_width: Optional[int] = None,
    ) -> None:
        """
        Create a convolution kernel for SExtractor.

        Kernel half-width priority (highest to lowest):
          1. ``scale_half_width`` - the pipeline ``scale`` parameter (already half the
             cutout box size). Ensures the kernel covers the same footprint used for
             PSF/cutout extraction.
          2. ``aperture_radius`` - photometry aperture radius, so the matched-filter
             kernel exactly covers the detection aperture.
          3. ``1.7 x fwhm_pixels`` - default aperture formula from run_sex.py.

        ``fwhm_pixels`` always controls the Gaussian sigma regardless of which
        half-width source is used.

        Args:
            path: Path to save the convolution file.
            fwhm_pixels: FWHM in pixels (sets the Gaussian sigma).
            aperture_radius: Photometry aperture radius in pixels.
            scale_half_width: The pipeline ``scale`` parameter (half the cutout box) in pixels.
                Takes priority over aperture_radius when provided.
        """

        # Enforce realistic FWHM bounds: 1.0-15 pixels for convolution kernel
        # Minimum 1.0 px allows proper kernel sizing for undersampled images
        # (e.g. ZTF FWHM ~1.8 px).  The previous 2.5 px floor made the kernel
        # too broad, reducing detection sensitivity.
        fwhm_pixels = float(max(1.0, min(fwhm_pixels, 15.0)))
        # Kernel half-width priority: scale_half_width > aperture_radius > 1.7xFWHM.
        # 2*half_width+1 is always odd, so no even-size correction is needed.
        # SExtractor hard limit: 31x31 pixels.
        # Clamp half_width to reasonable range (3-15) to avoid oversized kernels.
        MAX_KERNEL_HALF_WIDTH = 15  # Gives max kernel_size = 31
        if scale_half_width is not None and int(scale_half_width) > 0:
            half_width = min(int(scale_half_width), MAX_KERNEL_HALF_WIDTH)
            self.logger.info(
                "Convolution kernel half-width set from scale: %d px (FWHM=%.1f px)",
                half_width,
                fwhm_pixels,
            )
        elif aperture_radius is not None and float(aperture_radius) > 0:
            half_width = min(
                int(np.ceil(float(aperture_radius))), MAX_KERNEL_HALF_WIDTH
            )
            self.logger.info(
                "Convolution kernel half-width set from aperture radius: %d px (FWHM=%.1f px)",
                half_width,
                fwhm_pixels,
            )
        else:
            half_width = int(np.ceil(1.7 * fwhm_pixels))
        kernel_size = max(3, 2 * half_width + 1)
        kernel_size = min(kernel_size, 31)  # SExtractor hard limit
        self.logger.info(
            "Creating convolution kernel: FWHM=%.1f px  size=%dx%d",
            fwhm_pixels,
            kernel_size,
            kernel_size,
        )
        center = kernel_size // 2
        sigma = fwhm_pixels / 2.355  # FWHM = 2.355 * sigma
        conv_text = f"CONV NORM\n# {kernel_size}x{kernel_size} convolution mask with FWHM = {fwhm_pixels:.1f} pixels\n"
        for i in range(kernel_size):
            for j in range(kernel_size):
                x, y = i - center, j - center
                weight_value = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
                conv_text += f"{weight_value:.6f} "
            conv_text += "\n"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(conv_text)

    def _validate_output_dir(
        self, output_dir: Optional[str], prefix: Optional[str] = None
    ) -> str:
        """Create and register a temporary output directory if none provided."""
        if output_dir is None:
            output_dir = mkdtemp(prefix=prefix)
            self._temp_dirs.add(output_dir)
            self.logger.info("Created temporary directory: %s", output_dir)
        else:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        return output_dir

    def plot_sextractor_sources(
        self,
        image_path: str,
        catalog_path: str,
        output_plot_path: str = "SExtractor_Sources.png",
        cmap: str = "gray",
        figsize: Optional[tuple] = None,
        max_sources: int = 1000,
        **imshow_kwargs,
    ) -> None:
        """
        Plot an astronomical image and overlay circles around all sources detected by SExtractor.
        The circle radius is set to the source's FWHM.

        Args:
            image_path: Path to the FITS image.
            catalog_path: Path to the SExtractor catalog (FITS_LDAC).
            output_plot_path: Path to save the output plot.
            cmap: Colormap for the image.
            figsize: Figure size.
            max_sources: Maximum number of sources to plot.
            **imshow_kwargs: Additional arguments for imshow.
        """
        try:
            if figsize is None:
                # Prefer AutoPHoT figure sizing (golden-ratio based).
                from ..core.functions import set_size

                golden_ratio = (5**0.5 + 1) / 2
                figsize = set_size(340, aspect=golden_ratio)  # square-ish

            with fits.open(image_path) as hdul:
                data = hdul[0].data.astype(np.float32)

            with fits.open(catalog_path) as hdul:
                catalog = Table(hdul[2].data)

            # ZScale for contrast
            zscale = ZScaleInterval()
            vmin, vmax = zscale.get_limits(data)

            from ..core.plotting_utils import (
                autophot_sci_axes,
                apply_autophot_mplstyle,
                autophot_colorbar,
                get_plot_color,
                overlay_mask_hatch,
                safe_tight_layout,
            )

            apply_autophot_mplstyle()

            fig, ax = plt.subplots(figsize=figsize)
            # Non-finite regions get a transparent fill plus a hatch overlay.
            cmap = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
            try:
                cmap = cmap.copy()
            except Exception:
                pass
            try:
                cmap = cmap.with_extremes(bad="none")
            except Exception:
                pass
            im = ax.imshow(
                data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", **imshow_kwargs
            )
            overlay_mask_hatch(ax, ~np.isfinite(np.asarray(data)))
            autophot_colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            from matplotlib.collections import PatchCollection

            _src_color = get_plot_color("target")
            _src_circles = []
            for i, row in enumerate(catalog[:max_sources]):
                if (
                    "XWIN_IMAGE" in row.colnames
                    and "YWIN_IMAGE" in row.colnames
                    and "FWHM_IMAGE" in row.colnames
                ):
                    x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                    fwhm = row["FWHM_IMAGE"]
                    # SExtractor pixel coords are 1-based; matplotlib wants 0-based
                    x_0based, y_0based = x - 1, y - 1
                    _src_circles.append(Circle((x_0based, y_0based), fwhm))
                    ax.text(
                        x_0based,
                        y_0based - fwhm - 2,
                        str(i),
                        color=_src_color,
                        fontsize=8,
                        ha="center",
                        va="top",
                    )
            if _src_circles:
                ax.add_collection(
                    PatchCollection(
                        _src_circles,
                        facecolor="none",
                        edgecolor=_src_color,
                        linewidth=0.5,
                        alpha=0.7,
                    )
                )

            safe_tight_layout()
            autophot_sci_axes(fig)
            fig.savefig(
                output_plot_path,
                dpi=150,
                bbox_inches="tight",
                facecolor=get_plot_color("figure_facecolor"),
            )
            plt.close(fig)

        except Exception as e:
            self.logger.error("Error plotting sources: %s", e)
            raise

    @staticmethod
    def _probe_executable(name: str) -> Optional[str]:
        """Return a runnable command for *name*, or None if unavailable.

        Tries ``cmd --version`` first.  Some astromatic builds (SCAMP,
        SWarp) print their version banner yet exit nonzero on an
        unrecognized flag, so a failing return code does not always mean
        the binary is absent.  Fall back to a bare invocation and accept
        the tool when its output carries a name or version banner.
        stdin is DEVNULL so a probe can never block on input.
        """
        for cmd in (name, f"{name}.exe"):
            try:
                _r = subprocess.run(
                    [cmd, "--version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    text=True,
                    timeout=10,
                )
                if _r.returncode == 0:
                    return cmd
            except (OSError, subprocess.TimeoutExpired):
                continue
            try:
                _r2 = subprocess.run(
                    [cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    text=True,
                    timeout=10,
                )
                _out = (_r2.stdout or "")[:2000].lower()
                if name.lower() in _out or "version" in _out:
                    return cmd
            except (OSError, subprocess.TimeoutExpired):
                continue
        return None

    def _check_executable(self, name: str) -> str:
        """Resolve tool path or raise. Cached for speed."""
        if name in self._executables:
            return self._executables[name]
        # run_sex.nan_filled_copy_for_detection decides its <2.25.0 shim
        # from the HIGHEST-version binary on PATH, so IDC must run that
        # same binary or the shim decision applies to a different version.
        if name == "sex":
            _sx = self._resolve_sextractor()
            if _sx:
                self._executables[name] = _sx
                return _sx
        cmd = self._probe_executable(name)
        if cmd:
            self._executables[name] = cmd
            return cmd
        raise FileNotFoundError(f"Executable not found: {name}")

    @staticmethod
    def _header_fwhm_pixels(header) -> float:
        """PSF FWHM in pixels from a FITS header.

        Prefer FWHMPIX: pipelines like GROND write FWHM in arcseconds
        while FWHMPIX is always pixels, and reading the arcsec value as
        pixels makes the convolution kernel ~2.4x too narrow versus the
        real PSF.  Falls back to FWHM (assumed pixels), then 2.0.
        """
        try:
            v = float(header.get("FWHMPIX", header.get("FWHM", 2.0)))
        except (TypeError, ValueError):
            return 2.0
        return v if np.isfinite(v) and v > 0 else 2.0

    @staticmethod
    def _science_header_fwhm(fits_path) -> Optional[float]:
        """Pipeline-measured science FWHM (px) from a FITS file, or None.

        ``input_yaml['fwhm']`` still holds the YAML config default while
        template alignment runs (main.py only writes the measured value after
        subtraction), but the measured FWHM is already stamped on the science
        header.  Returns None when absent so callers can fall back to the
        config value.
        """
        try:
            hdr = fits.getheader(str(fits_path))
            for key in ("FWHMPIX", "FWHM", "fwhm"):
                v = hdr.get(key)
                if v is None:
                    continue
                v = float(v)
                if np.isfinite(v) and v > 0:
                    return v
        except Exception:
            pass
        return None

    @staticmethod
    def _resolve_sextractor() -> Optional[str]:
        """Return the highest-version SExtractor binary, else None."""
        try:
            from .run_sex import get_sextractor_executable

            return get_sextractor_executable()
        except Exception:
            return None

    def _is_executable_available(self, name: str) -> bool:
        """Check if an executable is installed without raising. Cached for speed."""
        if name in self._executables:
            return True
        if name == "sex":
            _sx = self._resolve_sextractor()
            if _sx:
                self._executables[name] = _sx
                return True
        cmd = self._probe_executable(name)
        if cmd:
            self._executables[name] = cmd
            return True
        return False

    @staticmethod
    def angular_distance(ra1, dec1, ra2, dec2):
        """Small-angle distance in degrees; uses cos(dec2) projection for RA."""
        dra = (ra1 - ra2) * np.cos(np.radians(dec2))
        ddec = dec1 - dec2
        return np.sqrt(dra**2 + ddec**2)

    def update_fits_catalog(
        self, catalog_path, target_ra, target_dec, sigma_deg=0.01, tbhdu=2
    ):
        """
        Inflate errors far from target to bias SCAMP matching near a position.
        Uses SExtractor-style column names: ALPHA_J2000, DELTA_J2000, ERRA_WORLD, ERRB_WORLD.
        """
        with fits.open(catalog_path, mode="update") as hdul:
            catalog = Table(hdul[tbhdu].data)
            required_cols = ["ALPHA_J2000", "DELTA_J2000", "ERRA_WORLD", "ERRB_WORLD"]
            for col in required_cols:
                if col not in catalog.colnames:
                    raise ValueError(f"Column '{col}' not found in catalog")
            ra = catalog["ALPHA_J2000"]
            dec = catalog["DELTA_J2000"]
            err_ra = catalog["ERRA_WORLD"]
            err_dec = catalog["ERRB_WORLD"]
            dist = self.angular_distance(ra, dec, target_ra, target_dec)
            weights = np.exp(-0.5 * (dist / sigma_deg) ** 2)
            min_err = 1e-4
            catalog["ERRA_WORLD"] = np.clip(err_ra / weights, min_err, None)
            catalog["ERRB_WORLD"] = np.clip(err_dec / weights, min_err, None)
            hdul[tbhdu].data = catalog.as_array()

    def clean_log(self, input_file, output_file=None):
        """Strip ANSI escape codes and blank lines from a log file."""
        import re

        with open(input_file, "r", errors="ignore") as f:
            content = f.read()
        ansi = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
        clean = ansi.sub("", content)
        clean = "\n".join([line for line in clean.split("\n") if line.strip()])
        output_file = input_file if output_file is None else output_file
        with open(output_file, "w") as f:
            f.write(clean)
        clean_subprocess_log(output_file)
        return output_file

    def determine_saturation_level(self, fits_path: str) -> float:
        """Heuristic saturation estimate for SExtractor SATUR_LEVEL."""
        with fits.open(fits_path) as hdul:
            data = hdul[0].data
            # Store original dtype for saturation check before conversion
            original_dtype = data.dtype
            # Convert integer dtypes to float32 to preserve NaNs (chip gaps)
            if data.dtype.kind != "f":
                data = data.astype(np.float32)
            satur = None
            if np.issubdtype(original_dtype, np.integer):
                max_possible = np.iinfo(original_dtype).max
                if np.nanmax(data) >= 0.99 * max_possible:
                    satur = float(max_possible)
            if satur is None:
                # An integer dtype not at the type max (or any float image)
                # still needs the histogram estimate - satur must never be
                # left unbound.
                finite = data[np.isfinite(data)]
                if finite.size == 0:
                    satur = float(1e6)
                else:
                    hist, bins = np.histogram(finite, bins=1000)
                    peak_idx = int(np.argmax(hist))
                    pct = float(np.nanpercentile(finite, 99.99))
                    satur = float(max(bins[min(peak_idx, len(bins) - 2)], pct))
            # Cap at a reasonable maximum.  The 16-bit 65535 ceiling is only
            # appropriate for integer data: for float frames with large ADU
            # (gain-applied, 10^5-10^7), capping to 65535 would flag every
            # bright star as saturated and strip the best alignment anchors.
            max_saturation = 65535
            if np.issubdtype(data.dtype, np.floating):
                _fmax = float(np.nanmax(data)) if finite.size else float("nan")
                if np.isfinite(_fmax) and satur > 0.99 * _fmax:
                    self.logger.warning(
                        "Heuristic saturation %.4g above the brightest float "
                        "pixel (%.4g); clamping to 0.99*max to avoid flagging "
                        "the whole field.",
                        satur,
                        _fmax,
                    )
                    satur = 0.99 * _fmax
                # No 16-bit ceiling for float data: the frame's well depth is
                # encoded in its own value range, not a 16-bit convention.
            elif satur > max_saturation:
                self.logger.warning(
                    "Heuristic saturation %s exceeds SExtractor maximum; capping at %d",
                    satur,
                    max_saturation,
                )
                satur = max_saturation
            return satur

    # ----------------------------- SExtractor + PSFEx -----------------------------
    def _guess_map_weight_path(self, fits_image: str) -> Optional[str]:
        """
        Best-effort noise-map companion for SExtractor alignment.

        The photometry pipeline commonly writes ``<stem>.weight<ext>`` next to the
        science image. If present, it lets SExtractor down-weight the NaN /
        no-coverage bands encoded as zeros on mosaics.

        A weight left behind by a pre-resampling version of the image is on the
        old pixel grid; SExtractor aborts with "measured frame and weight map
        have different sizes", so candidates whose header shape disagrees with
        the image are skipped.
        """
        try:
            p = Path(str(fits_image))
            candidates = [
                p.with_name(
                    p.name + ".weight" + p.suffix
                ),  # e.g. foo.fits -> foo.weight.fits
                p.with_suffix(".weight.fits"),  # legacy
            ]
            img_shape = None
            for c in candidates:
                if not c.is_file():
                    continue
                try:
                    if img_shape is None:
                        _ih = fits.getheader(str(p))
                        img_shape = (
                            int(_ih.get("NAXIS1", -1)),
                            int(_ih.get("NAXIS2", -1)),
                        )
                    _wh = fits.getheader(str(c))
                    w_shape = (
                        int(_wh.get("NAXIS1", -2)),
                        int(_wh.get("NAXIS2", -2)),
                    )
                    if w_shape != img_shape:
                        self.logger.warning(
                            "Ignoring weight map %s: shape %sx%s does not match "
                            "image %s (%sx%s) - stale pre-resampling product.",
                            c.name,
                            w_shape[0],
                            w_shape[1],
                            p.name,
                            img_shape[0],
                            img_shape[1],
                        )
                        continue
                except Exception:
                    pass
                return str(c)
        except Exception:
            return None
        return None

    def run_sextractor(
        self,
        fits_image: str,
        output_dir: Optional[str] = None,
        config: Optional[Dict] = None,
        SEEING_FWHM: float = 1.5,
        PIXEL_SCALE: float = 0,
        use_psfex: bool = False,
        aperture_radius=None,
        weight_path: Optional[str] = None,
        crowded: bool = False,
        scale: Optional[int] = None,
        for_alignment: bool = False,
        fwhm_pixels: Optional[float] = None,
    ) -> Dict:
        """
        Build a clean catalog using SExtractor, prioritizing extended sources.
        Optimizes the convolution kernel if FWHM is available in the header.

        If ``weight_path`` points to an existing FITS weight map, SExtractor is run with
        ``WEIGHT_TYPE MAP_WEIGHT`` so invalid pixels can be down-weighted (important for
        NaN-heavy stacks and SWarp no-coverage bands).
        If crowded is True, uses parameters tuned for crowded fields (tighter deblending,
        smaller background mesh, more deblend levels).
        If for_alignment is True, uses alignment-specific config with more sensitive detection.
        If fwhm_pixels is provided, use it directly instead of reading from header (avoids stale header values).
        """
        try:
            output_dir = self._validate_output_dir(output_dir, prefix="sex_")

            stem = Path(fits_image).stem
            conv_path = str(Path(output_dir) / f"{stem}_default.conv")

            # Get FWHM and pixel scale from a single FITS open (avoids
            # re-parsing the same file multiple times in run_sextractor).
            header = None
            pixel_scale_header = None
            with fits.open(fits_image) as hdul:
                header = hdul[0].header
                if fwhm_pixels is None or fwhm_pixels <= 0:
                    fwhm_pixels = self._header_fwhm_pixels(header)
                # Pixel scale from WCS when available (CD/PC/CDELT forms),
                # falling back to PIXSCALE / CDELT2 / caller value.  The old
                # CDELT2-only fallback silently assumed 1.0"/px for CD-matrix
                # headers, mis-sizing the SExtractor filter and SEEING_FWHM.
                _ps = None
                try:
                    from ..pipeline.wcs import _pixel_scales_deg
                    from astropy.wcs import WCS

                    _w = WCS(header, relax=True)
                    if _w.has_celestial:
                        _sc = _pixel_scales_deg(_w)
                        if (
                            _sc.size >= 2
                            and np.all(np.isfinite(_sc[:2]))
                            and float(_sc[0]) > 0
                        ):
                            _ps = float(np.median(np.abs(_sc[:2]))) * 3600.0
                except Exception:
                    _ps = None
                if not (_ps and _ps > 0):
                    _ps = header.get("PIXSCALE", header.get("CDELT2", 0))
                    if _ps:
                        _ps = abs(float(_ps)) * 3600.0
                    else:
                        _ps = PIXEL_SCALE if PIXEL_SCALE > 0 else 1.0
                pixel_scale_header = _ps
                seeing_fwhm_arcsec = float(fwhm_pixels) * pixel_scale_header
                if pixel_scale_header in (None, 1.0) and PIXEL_SCALE <= 0:
                    self.logger.warning(
                        "run_sextractor: pixel scale not found in header/WCS; "
                        "assuming 1.0 arcsec/px (this can mis-size the "
                        'detection kernel on non-1.0"/px instruments).'
                    )

            # Kernel sizing priority: scale > aperture_radius > 1.7xFWHM.
            # scale is already half the pipeline source-cutout box size, so it
            # directly gives the kernel half-width - the kernel covers the same
            # footprint as PSF/cutout work.
            _eff_aperture: Optional[float] = None
            if aperture_radius is not None and float(aperture_radius) > 0:
                _eff_aperture = float(aperture_radius)
            _scale_hw: Optional[int] = (
                int(scale) if scale is not None and int(scale) > 0 else None
            )

            self._create_conv_file(
                conv_path,
                fwhm_pixels=fwhm_pixels,
                aperture_radius=_eff_aperture,
                scale_half_width=_scale_hw,
            )

            final_config = self.DEFAULT_SEX_CONFIG.copy()
            if for_alignment:
                final_config.update(self.ALIGNMENT_SEX_CONFIG)
                self.logger.info(
                    "Using SExtractor alignment config overrides (more sensitive detection for sparse fields)"
                )
            elif crowded:
                final_config.update(self.CROWDED_SEX_CONFIG)
                self.logger.info(
                    "Using SExtractor crowded-field config overrides (tighter deblending, smaller back mesh)"
                )

            # Reduce DETECT_MINAREA for undersampled images (non-alignment path).
            # Alignment config already has DETECT_MINAREA=1.  Undersampled PSFs
            # (FWHM < threshold) occupy only ~2-3 pixels, so MINAREA=3 can miss
            # real point sources.
            if not for_alignment and not crowded:
                _us_thresh_idc = (
                    float(
                        (getattr(self, "input_yaml", {}) or {}).get("photometry", {})
                        or {}
                    ).get("undersampled_fwhm_threshold", 2.5)
                    if isinstance(getattr(self, "input_yaml", None), dict)
                    else 2.5
                )
                if fwhm_pixels < _us_thresh_idc:
                    _orig_minarea = int(final_config.get("DETECT_MINAREA", 3))
                    if fwhm_pixels < 1.5:
                        final_config["DETECT_MINAREA"] = 1
                    else:
                        final_config["DETECT_MINAREA"] = max(1, min(_orig_minarea, 2))
                    if final_config["DETECT_MINAREA"] < _orig_minarea:
                        self.logger.info(
                            "Undersampled image (FWHM=%.2f px < %.1f): reducing "
                            "DETECT_MINAREA from %d to %d",
                            fwhm_pixels,
                            _us_thresh_idc,
                            _orig_minarea,
                            final_config["DETECT_MINAREA"],
                        )

            final_config.update(
                {
                    # 'CHECKIMAGE_NAME': 'check_seg.fits,check_aper.fits',
                    "SATUR_LEVEL": self.determine_saturation_level(fits_image),
                    "FILTER_NAME": conv_path,
                    "FILTER": "Y",
                    "NTHREADS": self.default_threads,
                    "PIXEL_SCALE": PIXEL_SCALE,
                    "CATALOG_TYPE": "FITS_LDAC",
                    "SEEING_FWHM": round(seeing_fwhm_arcsec, 3),
                }
            )

            # Optional noise/weight map: down-weights masked mosaic pixels.
            wpath = str(weight_path) if weight_path else ""
            if wpath and os.path.isfile(wpath):
                # A weight on a different grid (e.g. left over from a
                # pre-resampling version of the image) makes SExtractor abort
                # with "measured frame and weight map have different sizes".
                try:
                    _wh = fits.getheader(wpath)
                    if int(_wh.get("NAXIS1", -1)) != int(
                        header.get("NAXIS1", -2)
                    ) or int(_wh.get("NAXIS2", -1)) != int(header.get("NAXIS2", -2)):
                        self.logger.warning(
                            "Ignoring weight map %s: shape %sx%s does not match "
                            "image %s (%sx%s).",
                            Path(wpath).name,
                            _wh.get("NAXIS1"),
                            _wh.get("NAXIS2"),
                            Path(fits_image).name,
                            header.get("NAXIS1"),
                            header.get("NAXIS2"),
                        )
                        wpath = ""
                except Exception:
                    pass
            if wpath and os.path.isfile(wpath):
                # Two conventions reach this code: pipeline weight files are
                # per-pixel RMS sigma maps (marked MAPTYPE='RMS'; unmarked
                # pipeline products are RMS too), while a genuine external
                # SWarp delivery would be an inverse-variance weight.
                # Declaring MAP_WEIGHT on an RMS map inverts the noise field
                # (deep pixels read as low-noise), so only an explicit
                # WEIGHT marker keeps the old interpretation.
                _wtype = "MAP_RMS"
                try:
                    _mt = str(fits.getheader(wpath).get("MAPTYPE", "")).strip().upper()
                    if _mt == "WEIGHT":
                        _wtype = "MAP_WEIGHT"
                except Exception:
                    pass
                final_config["WEIGHT_TYPE"] = _wtype
                final_config["WEIGHT_IMAGE"] = wpath

            if config:
                final_config.update(config)
            if aperture_radius:
                final_config["PHOT_APERTURES"] = aperture_radius

            sex_cmd = self._check_executable("sex")
            param_file = str(Path(output_dir) / f"{stem}_sextractor.param")
            params = [
                "NUMBER",
                "X_IMAGE",
                "Y_IMAGE",
                "FLUX_AUTO",
                "FLUXERR_AUTO",
                "FLUX_APER",
                "FLUXERR_APER",
                "FWHM_IMAGE",
                "ELLIPTICITY",
                "ELONGATION",
                "FLAGS",
                "FLAGS_WEIGHT",
                "XWIN_IMAGE",
                "YWIN_IMAGE",
                "ERRAWIN_IMAGE",
                "ERRBWIN_IMAGE",
                "ERRTHETAWIN_IMAGE",
                "XWIN_WORLD",
                "YWIN_WORLD",
                "X_WORLD",
                "Y_WORLD",
                "ERRA_WORLD",
                "ERRB_WORLD",
                "ERRTHETA_WORLD",
                "MAG_AUTO",
                "MAGERR_AUTO",
                "ALPHA_J2000",
                "DELTA_J2000",
                "FLUX_RADIUS",
                "BACKGROUND",
                "ISOAREA_IMAGE",
                "SNR_WIN",
                "A_IMAGE",
                "B_IMAGE",
                "THETA_IMAGE",
            ]
            Path(param_file).write_text("\n".join(params))
            config_file = str(Path(output_dir) / f"{stem}_default.sex")
            with open(config_file, "w") as f:
                for k, v in final_config.items():
                    f.write(f"{k}\t{v}\n")

            catalog_name = Path(fits_image).stem + ".cat"
            catalog_path = str(Path(output_dir) / catalog_name)

            cmd1 = [
                sex_cmd,
                fits_image,
                "-c",
                config_file,
                "-PARAMETERS_NAME",
                param_file,
                "-CATALOG_NAME",
                catalog_path,
                "-NTHREADS",
                str(final_config["NTHREADS"]),
            ]

            _sex_timeout = float(getattr(self, "sex_exec_timeout", 600.0))
            try:
                _sex_proc = subprocess.run(
                    cmd1,
                    check=False,
                    text=True,
                    capture_output=True,
                    timeout=_sex_timeout,
                )
            except subprocess.TimeoutExpired:
                self.logger.error(
                    "SExtractor timed out after %.0f s (image %s); "
                    "catalog may be incomplete.",
                    _sex_timeout,
                    fits_image,
                )
                raise RuntimeError(
                    f"SExtractor timed out after {_sex_timeout:.0f} s on {fits_image}."
                )
            if _sex_proc.returncode != 0:
                self.logger.error(
                    "SExtractor failed with return code %d on %s. stderr:\n%s",
                    _sex_proc.returncode,
                    fits_image,
                    (_sex_proc.stderr or "")[-2000:],
                )
                raise RuntimeError(
                    f"SExtractor exited {_sex_proc.returncode} on "
                    f"{fits_image}: {(_sex_proc.stderr or '')[-500:]}"
                )

            tbhdu = 2
            with fits.open(catalog_path, mode="update") as hdul:
                catalog = Table(hdul[tbhdu].data)
                if len(catalog) > 0:
                    good = np.ones(len(catalog), dtype=bool)
                    filt = {
                        "SNR_WIN": lambda c: c > 1,
                        # NaN centroid errors become NaN weights in SCAMP's
                        # normal equations (singular "not positive definite"
                        # matrix -> chealpix crash).
                        "ERRAWIN_IMAGE": np.isfinite,
                        "ERRBWIN_IMAGE": np.isfinite,
                    }
                    for col, cond in filt.items():
                        if col in catalog.colnames:
                            good &= cond(catalog[col])
                    # Windowed centroids outside the frame are edge junk (they
                    # appear on median-filled NaN-gap borders) and corrupt the
                    # SCAMP distortion fit.
                    if (
                        "XWIN_IMAGE" in catalog.colnames
                        and "YWIN_IMAGE" in catalog.colnames
                    ):
                        try:
                            _nx_img = int(header.get("NAXIS1", 0))
                            _ny_img = int(header.get("NAXIS2", 0))
                            if _nx_img > 0 and _ny_img > 0:
                                _xw = np.asarray(catalog["XWIN_IMAGE"], float)
                                _yw = np.asarray(catalog["YWIN_IMAGE"], float)
                                good &= (
                                    np.isfinite(_xw)
                                    & np.isfinite(_yw)
                                    & (_xw >= 0)
                                    & (_xw <= _nx_img)
                                    & (_yw >= 0)
                                    & (_yw <= _ny_img)
                                )
                        except Exception:
                            pass
                    # Alignment source selection:
                    # Default behavior prefers star-like sources by excluding very large FWHM objects.
                    # For sparse fields, extended sources (galaxies) can be useful alignment anchors.
                    # Opt-in via YAML:
                    #   template_subtraction.alignment_use_extended_sources: True
                    # Optionally override the max-FWHM cutoff:
                    #   template_subtraction.alignment_max_fwhm_pix: <float>
                    iy = getattr(self, "input_yaml", None) or {}
                    ts = (
                        iy.get("template_subtraction", {})
                        if isinstance(iy, dict)
                        else {}
                    )
                    use_ext = bool(
                        isinstance(ts, dict)
                        and ts.get("alignment_use_extended_sources", False)
                    )
                    max_fwhm = (
                        float(
                            ts.get(
                                "alignment_max_fwhm_pix", self.ALIGNMENT_MAX_FWHM_PIX
                            )
                        )
                        if isinstance(ts, dict)
                        else self.ALIGNMENT_MAX_FWHM_PIX
                    )
                    if not use_ext:
                        if "FWHM_IMAGE" in catalog.colnames:
                            would_keep = good & (catalog["FWHM_IMAGE"] <= max_fwhm)
                            n_removed = np.sum(
                                good & (catalog["FWHM_IMAGE"] > max_fwhm)
                            )
                            # If excluding would leave 0 sources, keep all (avoid forcing empty catalog)
                            if np.sum(would_keep) > 0:
                                # Sparse-field: if very few sources would remain, keep all
                                # regardless of FWHM. Extended sources (galaxies) are useful
                                # alignment anchors when the field is sparse.
                                if np.sum(would_keep) < 15 and n_removed > 0:
                                    self.logger.info(
                                        "Alignment SExtractor: only %d sources pass FWHM cut; "
                                        "keeping all %d (including %d extended) for sparse-field alignment.",
                                        int(np.sum(would_keep)),
                                        int(np.sum(good)),
                                        int(n_removed),
                                    )
                                else:
                                    good &= catalog["FWHM_IMAGE"] <= max_fwhm
                                    if n_removed > 0:
                                        self.logger.info(
                                            "Alignment SExtractor: excluding %d sources with FWHM > %.0f px",
                                            int(n_removed),
                                            float(max_fwhm),
                                        )
                            elif n_removed > 0:
                                self.logger.info(
                                    "Alignment SExtractor: all %d source(s) have FWHM > %.0f px; keeping them so alignment can proceed",
                                    int(n_removed),
                                    float(max_fwhm),
                                )
                    else:
                        self.logger.info(
                            "Alignment SExtractor: extended sources enabled (keeping large-FWHM objects)."
                        )
                    cleaned = catalog[good]
                    # cleaned = self.filter_well_defined_positions(cleaned)
                    if "SNR_WIN" in cleaned.colnames:
                        cleaned.sort("SNR_WIN", reverse=True)
                    # Add SCAMP-required columns if not present
                    try:
                        from ..pipeline.wcs import get_wcs as _get_wcs_for_scamp

                        wcs = _get_wcs_for_scamp(fits.getheader(fits_image))
                        if wcs is None:
                            raise ValueError("get_wcs returned None")
                        if (
                            "XWIN_WORLD" not in cleaned.colnames
                            and "XWIN_IMAGE" in cleaned.colnames
                        ):
                            # SExtractor uses 1-based pixel coordinates (FITS convention)
                            # astropy WCS pixel_to_world expects 0-based numpy convention
                            x_coords = np.asarray(cleaned["XWIN_IMAGE"], float) - 1.0
                            y_coords = np.asarray(cleaned["YWIN_IMAGE"], float) - 1.0
                            world_coords = wcs.pixel_to_world(x_coords, y_coords)
                            cleaned["XWIN_WORLD"] = world_coords.ra.deg
                            cleaned["YWIN_WORLD"] = world_coords.dec.deg
                            cleaned["X_WORLD"] = world_coords.ra.deg
                            cleaned["Y_WORLD"] = world_coords.dec.deg
                            cleaned["ALPHA_J2000"] = world_coords.ra.deg
                            cleaned["DELTA_J2000"] = world_coords.dec.deg
                    except Exception as e:
                        self.logger.warning(
                            "Could not compute world coordinates: %s", e
                        )
                    # SCAMP ASTREFMAG_KEY expects MAG_AUTO/MAGERR_AUTO
                    if "MAG_AUTO" not in cleaned.colnames:
                        if "MAG_APER" in cleaned.colnames:
                            cleaned["MAG_AUTO"] = cleaned["MAG_APER"]
                        elif "FLUX_AUTO" in cleaned.colnames:
                            cleaned["MAG_AUTO"] = -2.5 * np.log10(cleaned["FLUX_AUTO"])
                        else:
                            cleaned["MAG_AUTO"] = 0.0
                    if "MAGERR_AUTO" not in cleaned.colnames:
                        if "MAGERR_APER" in cleaned.colnames:
                            cleaned["MAGERR_AUTO"] = cleaned["MAGERR_APER"]
                        else:
                            cleaned["MAGERR_AUTO"] = 0.1
                    # SCAMP CENTROIDERR_KEYS/ASTREFERR_KEYS expect these error columns
                    if "ERRAWIN_IMAGE" not in cleaned.colnames:
                        if "FWHM_IMAGE" in cleaned.colnames:
                            cleaned["ERRAWIN_IMAGE"] = cleaned["FWHM_IMAGE"] * 0.1
                        else:
                            cleaned["ERRAWIN_IMAGE"] = 0.1
                    if "ERRBWIN_IMAGE" not in cleaned.colnames:
                        cleaned["ERRBWIN_IMAGE"] = cleaned["ERRAWIN_IMAGE"]
                    if "ERRX2WIN_IMAGE" not in cleaned.colnames:
                        cleaned["ERRX2WIN_IMAGE"] = cleaned["ERRAWIN_IMAGE"] ** 2
                    if "ERRY2WIN_IMAGE" not in cleaned.colnames:
                        cleaned["ERRY2WIN_IMAGE"] = cleaned["ERRAWIN_IMAGE"] ** 2
                    if "ERRTHETAWIN_IMAGE" not in cleaned.colnames:
                        cleaned["ERRTHETAWIN_IMAGE"] = 0.1
                    if "ERRX2WIN_WORLD" not in cleaned.colnames:
                        cleaned["ERRX2WIN_WORLD"] = cleaned["ERRX2WIN_IMAGE"]
                    if "ERRY2WIN_WORLD" not in cleaned.colnames:
                        cleaned["ERRY2WIN_WORLD"] = cleaned["ERRY2WIN_IMAGE"]
                    # Convert image-coordinate errors (pixels) to world errors
                    # (degrees) using the actual image pixel scale; fall back
                    # to a nominal value only if the WCS is unusable.
                    pixel_scale = 0.1585 / 3600.0
                    _pixscale_src = "nominal fallback (0.1585 arcsec/px)"
                    try:
                        from ..pipeline.wcs import get_wcs as _get_wcs_for_err

                        _wcs_err = _get_wcs_for_err(fits.getheader(fits_image))
                        if _wcs_err is not None:
                            from ..pipeline.wcs import _pixel_scales_deg

                            _ps = _pixel_scales_deg(_wcs_err)
                            if np.all(np.isfinite(_ps)) and np.all(_ps > 0):
                                pixel_scale = float(np.mean(_ps))
                                _pixscale_src = "image WCS"
                    except Exception:
                        pass
                    if _pixscale_src.startswith("nominal"):
                        # A wrong pixel scale mis-scales ERRA_WORLD/ERRB_WORLD
                        # and therefore SCAMP's astrometric weighting.
                        logging.warning(
                            "SCAMP error columns: WCS pixel scale unavailable; "
                            "using the nominal %.4f arcsec/px fallback - world "
                            "coordinate errors may be wrong for this instrument.",
                            0.1585,
                        )
                    else:
                        logging.debug(
                            "SCAMP error columns: world errors from %s "
                            "(%.4f arcsec/px).",
                            _pixscale_src,
                            pixel_scale * 3600.0,
                        )
                    if "ERRA_WORLD" not in cleaned.colnames:
                        cleaned["ERRA_WORLD"] = cleaned["ERRAWIN_IMAGE"] * pixel_scale
                    if "ERRDEC_WORLD" not in cleaned.colnames:
                        cleaned["ERRDEC_WORLD"] = cleaned["ERRAWIN_IMAGE"] * pixel_scale
                    if "ERRB_WORLD" not in cleaned.colnames:
                        cleaned["ERRB_WORLD"] = cleaned["ERRBWIN_IMAGE"] * pixel_scale
                    if "ERRX2_WORLD" not in cleaned.colnames:
                        cleaned["ERRX2_WORLD"] = cleaned["ERRX2WIN_WORLD"]
                    if "ERRY2_WORLD" not in cleaned.colnames:
                        cleaned["ERRY2_WORLD"] = cleaned["ERRY2WIN_WORLD"]
                    hdul[tbhdu].data = cleaned.as_array()
                    hdul.flush()
                else:
                    cleaned = catalog

            self.logger.info("Sextractor found %s sources", len(cleaned))
            if len(cleaned) == 0 or "FWHM_IMAGE" not in cleaned.colnames:
                fwhm = (
                    float(fwhm_pixels)
                    if np.isfinite(fwhm_pixels) and fwhm_pixels > 0
                    else 2.5
                )
            else:
                from astropy.stats import sigma_clipped_stats

                _, fwhm, _ = sigma_clipped_stats(cleaned["FWHM_IMAGE"], sigma=3)
            if not np.isfinite(fwhm) or fwhm <= 0:
                fwhm = 2.5

        except Exception as e:
            import sys

            exc_type, _, exc_tb = sys.exc_info()
            fname = os.path.basename(exc_tb.tb_frame.f_code.co_filename)
            lineno = exc_tb.tb_lineno
            self.logger.info(
                f"Type: {exc_type.__name__} File: {fname} Line: {lineno} Message: {e}"
            )
            raise

        return {
            "output_dir": output_dir,
            "catalog": cleaned,
            "catalog_path": catalog_path,
            "fwhm": fwhm,
            "checkimages": None,
            "config": final_config,
            "weight_path": weight_path,
        }

    def place_science_header_as_ahead(
        self,
        science_image: str,
        reference_dir: str,
        ahead_filename: str = "science.ahead",
    ) -> str:
        """
        Extract the header from the science image and save it as an `.ahead` file in the reference directory.
        This ensures the reference image uses the science image's WCS and metadata for alignment.

        Args:
            science_image: Path to the science image (FITS file).
            reference_dir: Path to the directory where the `.ahead` file will be saved.
            ahead_filename: Name of the output `.ahead` file.

        Returns:
            Path to the created `.ahead` file.
        """
        from astropy.io import fits
        import os

        os.makedirs(reference_dir, exist_ok=True)

        with fits.open(science_image) as hdul:
            header = hdul[0].header

        ahead_path = os.path.join(reference_dir, ahead_filename)
        with open(ahead_path, "w") as f:
            for card in header.cards:
                # str(card) preserves the full 80-char FITS card image
                f.write(f"{str(card)}\n")

        self.logger.debug("Science header written as .ahead file: %s", ahead_path)

        return ahead_path

    def _extract_wcs_and_scale(self, fits_path):
        from astropy.wcs.utils import proj_plane_pixel_scales

        with fits.open(fits_path) as hdul:
            header = hdul[0].header
            wcs_obj = get_wcs(header)
            # Geometric mean of X and Y scales accounts for pixel aspect ratio
            # and CD-matrix rotation, giving the isotropic pixel scale.
            _scales = proj_plane_pixel_scales(wcs_obj)
            pixel_scale = float(np.sqrt(_scales[0] * _scales[1])) * 3600.0
            return wcs_obj, pixel_scale, header

    def _filter_pointlike_sources(
        self,
        catalog: Optional[Table],
        fwhm_ref_pix: float,
        max_fwhm_mult: float = 2.0,
        compact_fwhm_mult: float = 1.3,
        max_ellipticity: float = 0.6,
        max_flags: int = 1,
        max_flux_radius_frac: float = 0.9,
    ) -> Optional[Table]:
        """Return a subset of ``catalog`` containing only compact, point-like sources.

        Extended galaxies and blended sources have centroids that vary between
        filters and exposures, so they must be excluded from alignment
        *verification* samples even when ``alignment_use_extended_sources`` is
        True for alignment itself.  Bright, isolated stars (or compact round
        sources) give a reliable measure of the true astrometric residual.
        """
        if catalog is None or len(catalog) == 0:
            return catalog

        n_before = len(catalog)
        good = np.ones(n_before, dtype=bool)

        if "FLAGS" in catalog.colnames:
            try:
                good &= np.asarray(catalog["FLAGS"], int) <= max_flags
            except Exception:
                pass
        if "ELLIPTICITY" in catalog.colnames:
            try:
                good &= np.asarray(catalog["ELLIPTICITY"], float) <= max_ellipticity
            except Exception:
                pass

        _fwhm_ref = max(float(fwhm_ref_pix), 2.5)
        _fwhm_max = max_fwhm_mult * _fwhm_ref
        _fwhm_compact = compact_fwhm_mult * _fwhm_ref

        compact = np.zeros(n_before, dtype=bool)
        starlike = np.zeros(n_before, dtype=bool)
        if "FWHM_IMAGE" in catalog.colnames:
            try:
                fwhm = np.asarray(catalog["FWHM_IMAGE"], float)
                compact = fwhm <= _fwhm_compact
                good &= fwhm <= _fwhm_max  # reject obvious galaxies
            except Exception:
                pass
        # Stellar-profile check (replaces CLASS_STAR): a point source's
        # half-light radius is ~0.5-0.7x its FWHM; extended sources are
        # systematically larger.  Sources with a noisy FWHM are kept when
        # their profile concentration is stellar.
        if "FLUX_RADIUS" in catalog.colnames and "FWHM_IMAGE" in catalog.colnames:
            try:
                _fr = np.asarray(catalog["FLUX_RADIUS"], float)
                _fw = np.asarray(catalog["FWHM_IMAGE"], float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    starlike = (
                        _fr / np.where(_fw > 0, _fw, np.nan)
                    ) <= max_flux_radius_frac
            except Exception:
                pass

        # Keep sources that are either compact/round or morphologically star-like.
        # Starlike sources with noisy FWHM measurements are kept if they pass the
        # loose FWHM cut; compact extended sources are kept if they are
        # small and round.
        # If neither FWHM_IMAGE nor FLUX_RADIUS is available, skip this filter
        # (keep all sources) rather than discarding everything.
        if compact.any() or starlike.any():
            good &= compact | starlike

        n_after = int(good.sum())
        if n_after < n_before:
            self.logger.info(
                "Verification: filtered to %d/%d point-like sources "
                "(FWHM<=%.1f px, ELLIP<=%.2f, FLAGS<=%d)",
                n_after,
                n_before,
                _fwhm_max,
                max_ellipticity,
                max_flags,
            )
        return catalog[good]

    # ------------------------ Align + resample via SCAMP/SWarp ------------------------
    def align_and_resample_both_images(
        self,
        science_image: str,
        reference_image: str,
        output_dir: Optional[str] = None,
        science_already_resampled: bool = False,
        reference_already_resampled: bool = False,
        resample_mode: str = "common_grid",
        scamp_distortion_degree: Optional[int] = None,
    ) -> Optional[dict]:
        """
        Align and resample both science and reference images.
        SCAMP is run on the reference image only (against the science catalog) to compute
        the WCS correction. SWarp resampling behaviour is controlled by resample_mode:

        - "common_grid" (default): Both images resampled onto the science image's pixel
          grid (same center, pixel scale, and shape). Best for pixel-based operations.
        - "native_scale": Each image resampled independently keeping its native pixel
          scale, but aligned to the same sky center. Output shapes differ if pixel
          scales differ. Best for template subtraction algorithms that handle
          different pixel scales internally.
        - "wcs_only": No SWarp resampling; only SCAMP WCS correction is applied.
          Best when you want to avoid any resampling.

        Args:
            science_image: Path to science image.
            reference_image: Path to reference image.
            output_dir: Output directory for aligned images.
            science_already_resampled: If True, skip SWarp for science; use image as-is.
            reference_already_resampled: If True, skip SWarp for reference; use image as-is.
            resample_mode: "common_grid", "native_scale", or "wcs_only".
        Returns:
            Dictionary with paths to aligned images and alignment metadata.
        """
        try:
            # --- SCAMP/SWarp availability ---
            scamp_available = self._is_executable_available("scamp")
            swarp_available = self._is_executable_available("swarp")

            if not scamp_available:
                self.logger.warning(
                    "SCAMP executable not found. SCAMP WCS refinement will be skipped. "
                    "Falling back to WCS-based reproject alignment (no astrometric correction)."
                )
            if not swarp_available and resample_mode != "wcs_only":
                self.logger.warning(
                    "SWarp executable not found but resample_mode=%r requires it. "
                    "Falling back to WCS-based reproject alignment.",
                    resample_mode,
                )

            # If SCAMP is not installed, we can't do astrometric refinement.
            # Exception: a reference whose header already carries a
            # SCAMP-refined WCS (pre-aligned template) needs no new SCAMP
            # run - SWarp resamples it directly, so only the SWarp
            # requirement applies.
            _ref_pre_scamped = False
            if not scamp_available and resample_mode != "wcs_only":
                try:
                    _ref_pre_scamped = self._header_indicates_scamp(
                        fits.getheader(str(reference_image))
                    )
                except Exception:
                    _ref_pre_scamped = False
                if _ref_pre_scamped:
                    self.logger.info(
                        "SCAMP unavailable but reference already has a "
                        "SCAMP-refined WCS - proceeding to SWarp resampling "
                        "with the existing WCS."
                    )

            # Fall back to WCS-based reproject which only needs valid WCS headers.
            if (not scamp_available and not _ref_pre_scamped) or (
                not swarp_available and resample_mode != "wcs_only"
            ):
                self.logger.info(
                    "Missing SCAMP/SWarp - using WCS-based reproject fallback for alignment."
                )
                result = self._align_fallback_reproject_then_astroalign(
                    science_image, reference_image, output_dir
                )
                if result is not None:
                    return result
                self.logger.error(
                    "WCS-based reproject and AstroAlign both failed. "
                    "Cannot align images without SCAMP/SWarp."
                )
                return None

            output_dir = (
                Path(output_dir)
                if output_dir is not None
                else Path(science_image).parent
            )
            # Make aligned directories unique per science image to prevent crosstalk
            # when multiple images are processed in the same output directory
            science_base_name = Path(science_image).stem
            science_aligned_dir = output_dir / f"aligned_sci_{science_base_name}"
            reference_aligned_dir = output_dir / f"aligned_ref_{science_base_name}"

            if science_aligned_dir.exists():
                shutil.rmtree(science_aligned_dir)
            if reference_aligned_dir.exists():
                shutil.rmtree(reference_aligned_dir)

            science_aligned_dir.mkdir(parents=True, exist_ok=True)
            reference_aligned_dir.mkdir(parents=True, exist_ok=True)

            sci_image_copy = science_aligned_dir / "science_image.fits"
            ref_image_copy = reference_aligned_dir / "reference_image.fits"

            # Weight maps are not used for alignment - they would mask faint sources
            shutil.copy2(science_image, sci_image_copy)
            shutil.copy2(reference_image, ref_image_copy)

            # Pre-extract cutout from large reference images centered on science region
            # This ensures: (1) reference covers science region, (2) faster processing,
            # (3) output shapes match science image exactly.
            # WARNING: do NOT cut references with SIP/TPV distortion.  Moving CRPIX
            # to the cutout center shifts the origin of the distortion polynomial,
            # so the same A/B or PV coefficients describe the wrong part of the
            # focal plane and produce subpixel misalignments across the field.
            try:
                with fits.open(sci_image_copy) as _sh, fits.open(ref_image_copy) as _rh:
                    _sci_h = _sh[0].header
                    _ref_h = _rh[0].header
                    _sci_w = get_wcs(_sci_h)
                    _ref_w = get_wcs(_ref_h)
                    _sci_shape = (_sci_h.get("NAXIS2", 0), _sci_h.get("NAXIS1", 0))
                    _ref_shape = (_ref_h.get("NAXIS2", 0), _ref_h.get("NAXIS1", 0))

                    _ref_has_sip = any(
                        k in _ref_h
                        for k in ["A_ORDER", "B_ORDER", "AP_ORDER", "BP_ORDER"]
                    )
                    _ref_has_pv = any(str(k).startswith("PV") for k in _ref_h)

                    # Only cut if reference is significantly larger (>1.5x in either dimension)
                    # AND has no non-linear distortion (SIP/TPV).
                    if (
                        _ref_shape[0] > _sci_shape[0] * 1.5
                        or _ref_shape[1] > _sci_shape[1] * 1.5
                    ) and not (_ref_has_sip or _ref_has_pv):
                        from ..core.functions import nan_crop

                        # numpy 0-based image center: (nx-1)/2, (ny-1)/2
                        _scx = (_sci_shape[1] - 1) / 2.0
                        _scy = (_sci_shape[0] - 1) / 2.0
                        _sci_cra, _sci_cdec = _sci_w.all_pix2world([_scx], [_scy], 0)

                        _rcx_arr, _rcy_arr = _safe_world2pix(
                            _ref_w, _sci_cra[0], _sci_cdec[0], 0
                        )
                        _rcx, _rcy = (
                            float(np.atleast_1d(_rcx_arr)[0]),
                            float(np.atleast_1d(_rcy_arr)[0]),
                        )

                        # Cutout size: science size + 20% margin for alignment shifts
                        _cut_h = int(_sci_shape[0] * 1.2)
                        _cut_w = int(_sci_shape[1] * 1.2)

                        if np.isfinite(_rcx) and np.isfinite(_rcy):
                            _ref_header_out = _ref_h.copy()
                            _ref_data_cropped, _ref_header_out = nan_crop(
                                _rh[0].data,
                                _ref_header_out,
                                _rcx,
                                _rcy,
                                _cut_h,
                                _cut_w,
                            )
                            fits.writeto(
                                ref_image_copy,
                                _ref_data_cropped.astype(_rh[0].data.dtype),
                                _ref_header_out,
                                overwrite=True,
                            )
                            self.logger.info(
                                "Pre-cut reference to %dx%d centered on science region (was %dx%d)",
                                _cut_w,
                                _cut_h,
                                _ref_shape[1],
                                _ref_shape[0],
                            )
                    elif _ref_has_sip or _ref_has_pv:
                        self.logger.info(
                            "Reference pre-cutout skipped: reference has %s distortion "
                            "and cutting would shift the distortion origin.",
                            "SIP" if _ref_has_sip else "TPV/PV",
                        )
            except Exception as _e:
                self.logger.debug("Reference pre-cutout skipped: %s", _e)

            # Check for SIP/TPV distortion from solve-field/SCAMP.  Neither tool
            # corrects the pixel data - SWarp must apply the distortion WCS
            # during resampling below.
            with fits.open(sci_image_copy) as hdul:
                sci_head_initial = hdul[0].header

            has_sip = any(
                key in sci_head_initial
                for key in ["A_ORDER", "B_ORDER", "AP_ORDER", "BP_ORDER"]
            )
            has_pv = any(
                str(key).startswith("PV")
                and len(str(key)) > 2
                and str(key)[2:3].isdigit()
                for key in sci_head_initial
            )
            ctype1 = str(sci_head_initial.get("CTYPE1", "")).upper()
            ctype2 = str(sci_head_initial.get("CTYPE2", "")).upper()
            has_distortion_ctype = (
                "TAN-SIP" in ctype1
                or "TAN-SIP" in ctype2
                or "TPV" in ctype1
                or "TPV" in ctype2
            )

            has_distortion = has_sip or has_pv or has_distortion_ctype

            # Detect reference image distortion order for SCAMP DISTORT_DEGREES.
            # SCAMP's .head file REPLACES the reference's WCS, so DISTORT_DEGREES
            # must be high enough to model the reference's existing distortion.
            # If it's too low, the .head degrades the WCS by replacing high-order
            # SIP/PV with a lower-order polynomial, introducing systematic offsets.
            ref_distort_order = 1  # default: linear only
            try:
                with fits.open(ref_image_copy) as _rh:
                    _ref_hdr = _rh[0].header
                    _ref_sip_order = max(
                        int(_ref_hdr.get("A_ORDER", 0)),
                        int(_ref_hdr.get("B_ORDER", 0)),
                    )
                    _ref_pv_count = sum(
                        1
                        for k in _ref_hdr
                        if str(k).startswith("PV")
                        and len(str(k)) > 2
                        and str(k)[2:3].isdigit()
                    )
                    if _ref_sip_order > 0:
                        ref_distort_order = _ref_sip_order
                    elif _ref_pv_count > 0:
                        # PV distortion: TPV with N PV keywords roughly maps to
                        # polynomial degree (PV_0_1, PV_1_1, PV_2_1, ... PV_n_1)
                        ref_distort_order = min(_ref_pv_count // 2, 4)
                    _ref_ctype = str(_ref_hdr.get("CTYPE1", "")).upper()
                    if "SIP" in _ref_ctype or "TPV" in _ref_ctype:
                        if ref_distort_order < 2:
                            ref_distort_order = max(ref_distort_order, 2)
            except Exception:
                pass

            # Detect science image distortion order for GAIA SCAMP DISTORT_DEGREES.
            # Same logic as ref_distort_order: SCAMP's .head REPLACES the science WCS,
            # so DISTORT_DEGREES must be high enough to model the science's existing
            # distortion.  If it's too low, the .head degrades the WCS by replacing
            # high-order SIP/PV with a lower-order polynomial, introducing systematic
            # offsets that propagate to the reference SCAMP as well.
            sci_distort_order = 1  # default: linear only
            try:
                with fits.open(sci_image_copy) as _sh:
                    _sci_hdr_dist = _sh[0].header
                    _sci_sip_order = max(
                        int(_sci_hdr_dist.get("A_ORDER", 0)),
                        int(_sci_hdr_dist.get("B_ORDER", 0)),
                    )
                    _sci_pv_count = sum(
                        1
                        for k in _sci_hdr_dist
                        if str(k).startswith("PV")
                        and len(str(k)) > 2
                        and str(k)[2:3].isdigit()
                    )
                    if _sci_sip_order > 0:
                        sci_distort_order = _sci_sip_order
                    elif _sci_pv_count > 0:
                        sci_distort_order = min(_sci_pv_count // 2, 4)
                    _sci_ctype_dist = str(_sci_hdr_dist.get("CTYPE1", "")).upper()
                    if "SIP" in _sci_ctype_dist or "TPV" in _sci_ctype_dist:
                        if sci_distort_order < 2:
                            sci_distort_order = max(sci_distort_order, 2)
            except Exception:
                pass

            # Note: We do NOT run a separate distortion correction step here.
            # The final SWarp on both images together will handle distortion correction
            # as part of the resampling process. Running distortion correction separately
            # can produce output with different dimensions due to SIP/TPV distortion.
            if has_distortion:
                distortion_type = (
                    "SIP" if has_sip else "TPV/PV" if has_pv else "CTYPE-based"
                )
                self.logger.info(
                    f"Science image has {distortion_type} distortion. "
                    "Correction will happen during SWarp resampling."
                )
                # SWarp does NOT support SIP distortion - it only reads PV/TPV.
                # Convert science SIP to PV in-place on sci_image_copy so SWarp
                # can apply the distortion correction during resampling.
                if has_sip:
                    try:
                        from sip_tpv import sip_to_pv as _sip_to_pv

                        with fits.open(sci_image_copy, mode="update") as _hdul:
                            _sci_hdr = _hdul[0].header
                            _sip_to_pv(_sci_hdr, tpv_format=True, preserve=False)
                            _hdul.flush()
                        self.logger.info(
                            "Converted science image SIP to PV (sip_tpv) for SWarp compatibility."
                        )
                    except ImportError:
                        self.logger.warning(
                            "Science image has SIP distortion but sip_tpv not installed. "
                            "SWarp will ignore the distortion. Install with: pip install sip_tpv"
                        )
                    except Exception as _e:
                        self.logger.warning(
                            "Failed to convert science SIP to PV (%s). "
                            "SWarp will ignore the distortion.",
                            _e,
                        )
            with (
                fits.open(sci_image_copy) as hdul,
                fits.open(ref_image_copy) as hdul_ref,
            ):
                sci_data, sci_head = hdul[0].data, hdul[0].header
                ref_data, ref_head = hdul_ref[0].data, hdul_ref[0].header
                from astropy.wcs.utils import proj_plane_pixel_scales

                sci_wcs = get_wcs(sci_head)
                ref_wcs = get_wcs(ref_head)
                sci_shape = sci_data.shape
                ref_shape = ref_data.shape
                # Isotropic pixel scale: geometric mean of X and Y scales.
                _sci_scales = proj_plane_pixel_scales(sci_wcs)
                _ref_scales = proj_plane_pixel_scales(ref_wcs)
                sci_pix_scale = float(np.sqrt(_sci_scales[0] * _sci_scales[1])) * 3600.0
                ref_pix_scale = float(np.sqrt(_ref_scales[0] * _ref_scales[1])) * 3600.0
                # Use science image shape directly for output grid.
                # Both images are resampled to match science dimensions and pixel scale.
                output_width, output_height = sci_shape[1], sci_shape[0]

                # Compute world coordinates of image center for SWarp CENTER.
                # SWarp uses FITS 1-based convention; the center of an nx x ny image
                # is at ((nx+1)/2, (ny+1)/2) in FITS coordinates.
                _scx = (output_width + 1) / 2.0
                _scy = (output_height + 1) / 2.0
                center_ra, center_dec = sci_wcs.all_pix2world([_scx], [_scy], 1)
                center_ra = float(center_ra[0])
                center_dec = float(center_dec[0])

                # Use the original science image for SWarp. Do NOT create a copy with
                # modified CRPIX/CRVAL - distortion terms (SIP, PV) are evaluated
                # relative to CRPIX, so moving CRPIX changes the WCS mapping and
                # introduces a small systematic offset. COMBINE=Y already guarantees
                # full-size output at the requested IMAGE_SIZE.
                sci_image_for_swarp = sci_image_copy

                self.logger.info(
                    "Output grid: %dx%d  CENTER=(%.6f,%.6f)  PIXEL_SCALE=%.4f (science was %dx%d, reference was %dx%d)",
                    output_width,
                    output_height,
                    center_ra,
                    center_dec,
                    sci_pix_scale,
                    sci_shape[1],
                    sci_shape[0],
                    ref_shape[1],
                    ref_shape[0],
                )

                # Verify reference covers the science region (diagnostic only -
                # never abort alignment if this check fails or WCS doesn't converge).
                try:
                    sci_corners = np.array(
                        [
                            [0, 0],
                            [sci_shape[1] - 1, 0],
                            [sci_shape[1] - 1, sci_shape[0] - 1],
                            [0, sci_shape[0] - 1],
                        ]
                    )
                    sci_world_corners = sci_wcs.all_pix2world(sci_corners, 0)
                    # _safe_world2pix returns NaN for non-converging points instead
                    # of raising NoConvergence (common with high-order SIP distortion).
                    ref_x, ref_y = _safe_world2pix(
                        ref_wcs, sci_world_corners[:, 0], sci_world_corners[:, 1], 0
                    )
                    ref_in_bounds = (
                        np.isfinite(ref_x)
                        & np.isfinite(ref_y)
                        & (ref_x >= 0)
                        & (ref_x < ref_shape[1])
                        & (ref_y >= 0)
                        & (ref_y < ref_shape[0])
                    )
                    n_oob = int((~ref_in_bounds).sum())
                    if n_oob > 0:
                        severity = "severe" if n_oob >= 2 else "minor"
                        self.logger.warning(
                            "Reference image may not fully cover science image\n"
                            "    region (%d/4 corners out of bounds, %s).\n"
                            "    Science corners in ref pixels: X=%s, Y=%s.\n"
                            "    Uncovered regions will produce NaN/zero\n"
                            "    borders in the aligned template, increasing\n"
                            "    the masked fraction and reducing sources\n"
                            "    available for SFFT kernel fitting.",
                            n_oob,
                            severity,
                            np.round(ref_x, 1).tolist(),
                            np.round(ref_y, 1).tolist(),
                        )
                    else:
                        self.logger.debug("Reference image fully covers science region")
                except Exception as _cov_exc:
                    self.logger.debug("Coverage check skipped: %s", _cov_exc)

                reference_already_scamp = self._header_indicates_scamp(ref_head)

            sci_aperture_radius = sci_head.get("APER", 7)
            ref_aperture_radius = ref_head.get("APER", 7)
            self.logger.info(
                f"Extracting sources with aperture radii: science = {sci_aperture_radius:.1f} pixels, "
                f"reference = {ref_aperture_radius:.1f} pixels"
            )

            # Use crowded-field SExtractor config when requested (better deblending in dense fields)
            iy = getattr(self, "input_yaml", None) or {}
            ts = iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
            templates_cfg = iy.get("templates", {}) if isinstance(iy, dict) else {}
            phot = iy.get("photometry") if isinstance(iy, dict) else None
            phot_crowded = bool(
                isinstance(phot, dict) and phot.get("crowded_field", False)
            )
            sextractor_crowded = ts.get(
                "sextractor_crowded", templates_cfg.get("crowded_field", phot_crowded)
            )
            # Weight maps disabled for alignment - they can mask the faint
            # sources needed as alignment anchors
            sci_w = None
            ref_w = None
            self.logger.info(
                "Alignment SExtractor: weight maps disabled to avoid masking sources"
            )

            # Log science image statistics to debug detection issues
            with fits.open(sci_image_copy) as hdul:
                sci_data = hdul[0].data
                self.logger.debug(
                    "Science image stats: shape=%s, min=%.2f, max=%.2f, mean=%.2f, median=%.2f, std=%.2f",
                    sci_data.shape,
                    np.nanmin(sci_data),
                    np.nanmax(sci_data),
                    np.nanmean(sci_data),
                    np.nanmedian(sci_data),
                    np.nanstd(sci_data),
                )
                # Check if image has been modified (e.g., by SWarp copy)
                self.logger.info(
                    "Science image header FWHM: %.2f, APER: %.2f, CRPIX1: %.2f, CRPIX2: %.2f",
                    hdul[0].header.get("FWHM", "N/A"),
                    hdul[0].header.get("APER", "N/A"),
                    hdul[0].header.get("CRPIX1", "N/A"),
                    hdul[0].header.get("CRPIX2", "N/A"),
                )
                # Check if this is a cropped image (from templates.py)
                self.logger.debug(
                    "Science image path: %s (original: %s)",
                    sci_image_copy,
                    science_image,
                )

            # --- FWHM estimation from header (skip redundant pass-1 SExtractor) ---
            # The header FWHM is set by main.py's careful measure_image step and is
            # more reliable than a quick SExtractor pass (which can be inflated by
            # galaxies).  We use it directly for kernel sizing in the single
            # alignment SExtractor run below.  The inflation-cap sanity check is
            # applied to the result of that run.
            sci_hdr_fwhm = None
            ref_hdr_fwhm = None
            try:
                _sci_hdr = fits.getheader(str(sci_image_copy))
                sci_hdr_fwhm = float(_sci_hdr.get("FWHM", _sci_hdr.get("fwhm")))
            except Exception:
                pass
            try:
                _ref_hdr = fits.getheader(str(ref_image_copy))
                ref_hdr_fwhm = float(_ref_hdr.get("FWHM", _ref_hdr.get("fwhm")))
            except Exception:
                pass

            # Use header FWHM directly (already measured by main pipeline).
            # Fallback to 2.0 px only if header is missing.
            fwhm_sci_pix = (
                float(sci_hdr_fwhm) if sci_hdr_fwhm and sci_hdr_fwhm > 0 else 2.0
            )
            fwhm_ref_pix = (
                float(ref_hdr_fwhm) if ref_hdr_fwhm and ref_hdr_fwhm > 0 else 2.0
            )

            self.logger.info(
                "Alignment SExtractor: using header FWHM sci=%.2f px ref=%.2f px "
                "(skipping redundant pass-1)",
                fwhm_sci_pix,
                fwhm_ref_pix,
            )

            # SExtractorWrapper saves catalog as <stem>_PYSEx_CAT.fits in the mdir
            # SCAMP expects .cat extension for FITS-LDAC catalogs
            sci_catalog_path = str(science_aligned_dir / "science_image_PYSEx_CAT.cat")
            ref_catalog_path = str(
                reference_aligned_dir / "reference_image_PYSEx_CAT.cat"
            )

            # Single SExtractor run with FWHM-based kernel sizing.
            # Sci and ref runs are independent -- parallelize for ~2x speedup.
            sci_scale = int(max(5, 1.5 * fwhm_sci_pix))
            ref_scale = int(max(5, 1.5 * fwhm_ref_pix))
            combined_scale = max(sci_scale, ref_scale)
            self.logger.info(
                "SExtractor alignment: scale=%d px (FWHM-based)", combined_scale
            )

            def _run_sextractor_sci():
                return self.sextractor.run(
                    fits_path=str(sci_image_copy),
                    pixel_scale=sci_pix_scale,
                    seeing_fwhm=fwhm_sci_pix * sci_pix_scale,
                    catalog_type="FITS_LDAC",
                    use_FWHM=fwhm_sci_pix,
                    crowded=sextractor_crowded,
                    use_for_matching=True,
                    mdir=str(science_aligned_dir),
                    return_raw=True,
                    detect_thresh=1.0,
                    analysis_thresh=0.8,
                    detect_minarea=1,
                    back_size=64,
                    clean="N",
                    deblend_nthresh=32,
                    deblend_mincont=0.005,
                )

            def _run_sextractor_ref():
                return self.sextractor.run(
                    fits_path=str(ref_image_copy),
                    pixel_scale=ref_pix_scale,
                    seeing_fwhm=fwhm_ref_pix * ref_pix_scale,
                    catalog_type="FITS_LDAC",
                    use_FWHM=fwhm_ref_pix,
                    crowded=sextractor_crowded,
                    use_for_matching=True,
                    mdir=str(reference_aligned_dir),
                    return_raw=True,
                    detect_thresh=1.0,
                    analysis_thresh=0.8,
                    detect_minarea=1,
                    back_size=64,
                    clean="N",
                    deblend_nthresh=32,
                    deblend_mincont=0.005,
                )

            with ThreadPoolExecutor(max_workers=2) as _sex_pool:
                _sci_future = _sex_pool.submit(_run_sextractor_sci)
                _ref_future = _sex_pool.submit(_run_sextractor_ref)
                sci_fwhm2, sci_catalog2_raw, sci_scale2 = _sci_future.result()
                ref_fwhm2, ref_catalog2_raw, ref_scale2 = _ref_future.result()

            fwhm_sci_pix = (
                float(sci_fwhm2) if sci_fwhm2 and sci_fwhm2 > 0 else fwhm_sci_pix
            )
            fwhm_ref_pix = (
                float(ref_fwhm2) if ref_fwhm2 and ref_fwhm2 > 0 else fwhm_ref_pix
            )

            # Sanity check: cap alignment FWHM using the pipeline's header FWHM.
            # The header FWHM comes from the carefully measured measure_image step
            # and is far more reliable than SExtractor's estimate in the presence of
            # extended sources or galaxies that inflate the FWHM.
            # If the alignment SExtractor returns a value > 1.5x the header FWHM,
            # it's almost certainly contaminated by non-point sources.
            #
            # BUG 108: Only cap when the header FWHM was actually measured.  Pre-built
            # templates (e.g., gp_template.fits) often have FWHM=3.0 (the YAML config
            # default) in their header, not a measured value.  Capping a legitimate
            # SExtractor measurement (e.g., 7.4px) to the stale default (3.0) produces
            # wrong alignment gate thresholds and wrong SCAMP CROSSID_RADIUS.
            FWHM_INFLATION_FACTOR = 1.5
            _config_fwhm_default = float(self.input_yaml.get("fwhm", 3.0))
            if sci_hdr_fwhm and np.isfinite(sci_hdr_fwhm) and sci_hdr_fwhm > 0:
                _sci_hdr_is_stale = abs(sci_hdr_fwhm - _config_fwhm_default) < 0.01
                if _sci_hdr_is_stale:
                    self.logger.info(
                        "Science header FWHM %.1f px matches config default; "
                        "trusting SExtractor measurement %.1f px instead.",
                        sci_hdr_fwhm,
                        fwhm_sci_pix,
                    )
                elif fwhm_sci_pix > FWHM_INFLATION_FACTOR * sci_hdr_fwhm:
                    self.logger.warning(
                        "Alignment science FWHM %.1f px is inflated (> %.1f x header FWHM %.1f px); "
                        "capping at header FWHM.",
                        fwhm_sci_pix,
                        FWHM_INFLATION_FACTOR,
                        sci_hdr_fwhm,
                    )
                    fwhm_sci_pix = sci_hdr_fwhm
            if ref_hdr_fwhm and np.isfinite(ref_hdr_fwhm) and ref_hdr_fwhm > 0:
                _ref_hdr_is_stale = abs(ref_hdr_fwhm - _config_fwhm_default) < 0.01
                if _ref_hdr_is_stale:
                    self.logger.info(
                        "Reference header FWHM %.1f px matches config default; "
                        "trusting SExtractor measurement %.1f px instead.",
                        ref_hdr_fwhm,
                        fwhm_ref_pix,
                    )
                elif fwhm_ref_pix > FWHM_INFLATION_FACTOR * ref_hdr_fwhm:
                    self.logger.warning(
                        "Alignment reference FWHM %.1f px is inflated (> %.1f x header FWHM %.1f px); "
                        "capping at header FWHM.",
                        fwhm_ref_pix,
                        FWHM_INFLATION_FACTOR,
                        ref_hdr_fwhm,
                    )
                    fwhm_ref_pix = ref_hdr_fwhm

            # Hard cap: if FWHM is still unreasonable (no header value available), use defaults
            MAX_REASONABLE_FWHM = 30.0
            if fwhm_sci_pix > MAX_REASONABLE_FWHM:
                self.logger.warning(
                    "Alignment FWHM %.1f px is unreasonable (> %.0f px); using default FWHM.",
                    fwhm_sci_pix,
                    MAX_REASONABLE_FWHM,
                )
                fwhm_sci_pix = (
                    sci_hdr_fwhm if (sci_hdr_fwhm and sci_hdr_fwhm > 0) else 8.5
                )
            if fwhm_ref_pix > MAX_REASONABLE_FWHM:
                self.logger.warning(
                    "Alignment FWHM %.1f px is unreasonable (> %.0f px); using default FWHM.",
                    fwhm_ref_pix,
                    MAX_REASONABLE_FWHM,
                )
                fwhm_ref_pix = (
                    ref_hdr_fwhm if (ref_hdr_fwhm and ref_hdr_fwhm > 0) else 8.5
                )

            # return_raw=True already wrote the FITS-LDAC catalogs to the mdir
            # at the expected paths - no manual write needed.

            sci_catalog2 = sci_catalog2_raw
            ref_catalog2 = ref_catalog2_raw

            sci_sex = {
                "fwhm": sci_fwhm2,
                "catalog": sci_catalog2,
                "catalog_path": sci_catalog_path,
            }
            ref_sex = {
                "fwhm": ref_fwhm2,
                "catalog": ref_catalog2,
                "catalog_path": ref_catalog_path,
            }

            self.logger.info(
                "SExtractor alignment: %d sci / %d ref sources",
                len(sci_catalog2) if sci_catalog2 is not None else 0,
                len(ref_catalog2) if ref_catalog2 is not None else 0,
            )

            # --- Sparse-field retry: if very few sources, re-run with maximum sensitivity ---
            _sparse_thresh = int(
                ts.get("alignment_sparse_field_retry_count", 15)
                if isinstance(ts, dict)
                else 15
            )
            _n_sci2 = len(sci_catalog2) if sci_catalog2 is not None else 0
            _n_ref2 = len(ref_catalog2) if ref_catalog2 is not None else 0
            if _n_sci2 < _sparse_thresh or _n_ref2 < _sparse_thresh:
                self.logger.warning(
                    "Sparse field detected (%d sci / %d ref sources < %d). "
                    "Re-running SExtractor with maximum sensitivity "
                    "(DETECT_THRESH=0.5, BACK_SIZE=32, CLEAN=N).",
                    _n_sci2,
                    _n_ref2,
                    _sparse_thresh,
                )
                # Adaptive BACK_SIZE: use min(32, max(16, image_size//8))
                with fits.open(str(sci_image_copy), memmap=False) as _h:
                    _sci_ny, _sci_nx = _h[0].data.shape
                with fits.open(str(ref_image_copy), memmap=False) as _h:
                    _ref_ny, _ref_nx = _h[0].data.shape
                _sci_back = min(32, max(16, min(_sci_nx, _sci_ny) // 8))
                _ref_back = min(32, max(16, min(_ref_nx, _ref_ny) // 8))

                if _n_sci2 < _sparse_thresh:
                    sci_fwhm3, sci_catalog3_raw, _ = self.sextractor.run(
                        fits_path=str(sci_image_copy),
                        pixel_scale=sci_pix_scale,
                        seeing_fwhm=fwhm_sci_pix * sci_pix_scale,
                        catalog_type="FITS_LDAC",
                        use_FWHM=fwhm_sci_pix,
                        crowded=False,
                        use_for_matching=True,
                        mdir=str(science_aligned_dir),
                        return_raw=True,
                        detect_thresh=0.5,
                        analysis_thresh=0.3,
                        detect_minarea=1,
                        back_size=_sci_back,
                    )
                    if sci_catalog3_raw is not None and len(sci_catalog3_raw) > _n_sci2:
                        self.logger.info(
                            "Sparse-field retry: science %d -> %d sources",
                            _n_sci2,
                            len(sci_catalog3_raw),
                        )
                        sci_fwhm2 = sci_fwhm3
                        sci_catalog2_raw = sci_catalog3_raw
                        sci_catalog2 = sci_catalog3_raw
                        fwhm_sci_pix = (
                            float(sci_fwhm3)
                            if sci_fwhm3 and sci_fwhm3 > 0
                            else fwhm_sci_pix
                        )

                if _n_ref2 < _sparse_thresh:
                    ref_fwhm3, ref_catalog3_raw, _ = self.sextractor.run(
                        fits_path=str(ref_image_copy),
                        pixel_scale=ref_pix_scale,
                        seeing_fwhm=fwhm_ref_pix * ref_pix_scale,
                        catalog_type="FITS_LDAC",
                        use_FWHM=fwhm_ref_pix,
                        crowded=False,
                        use_for_matching=True,
                        mdir=str(reference_aligned_dir),
                        return_raw=True,
                        detect_thresh=0.5,
                        analysis_thresh=0.3,
                        detect_minarea=1,
                        back_size=_ref_back,
                    )
                    if ref_catalog3_raw is not None and len(ref_catalog3_raw) > _n_ref2:
                        self.logger.info(
                            "Sparse-field retry: reference %d -> %d sources",
                            _n_ref2,
                            len(ref_catalog3_raw),
                        )
                        ref_fwhm2 = ref_fwhm3
                        ref_catalog2_raw = ref_catalog3_raw
                        ref_catalog2 = ref_catalog3_raw
                        fwhm_ref_pix = (
                            float(ref_fwhm3)
                            if ref_fwhm3 and ref_fwhm3 > 0
                            else fwhm_ref_pix
                        )

                sci_sex = {
                    "fwhm": sci_fwhm2,
                    "catalog": sci_catalog2,
                    "catalog_path": sci_catalog_path,
                }
                ref_sex = {
                    "fwhm": ref_fwhm2,
                    "catalog": ref_catalog2,
                    "catalog_path": ref_catalog_path,
                }

            # Save copies of the full catalogs for SCAMP BEFORE filter_matched_sources overwrites them
            # This must happen immediately after pass-2 SExtractor completes
            sci_catalog_scamp_backup = str(
                science_aligned_dir / "science_image_PYSEx_CAT_scamp.cat"
            )
            ref_catalog_scamp_backup = str(
                reference_aligned_dir / "reference_image_PYSEx_CAT_scamp.cat"
            )
            shutil.copy2(sci_catalog_path, sci_catalog_scamp_backup)
            shutil.copy2(ref_catalog_path, ref_catalog_scamp_backup)

            # ---- Filter science catalog to only sources with reference counterparts ----
            # Badly stacked science images can contain ghost/artifact sources that
            # have no real counterpart in the reference.  These corrupt SCAMP's
            # astrometric solution when the science catalog is used as the anchor.
            # Cross-match by WCS position and drop any science source with no
            # reference counterpart within a generous radius.
            _sci_ref_filter_radius = max(
                3.0 * max(fwhm_sci_pix * sci_pix_scale, fwhm_ref_pix * ref_pix_scale),
                10.0,  # floor: handle WCS offsets in poorly plate-solved images
            )
            _n_sci_before_filter = len(fits.getdata(sci_catalog_scamp_backup, ext=2))
            _n_sci_after_filter = self._filter_sci_to_ref_counterparts(
                sci_cat_path=sci_catalog_scamp_backup,
                ref_cat_path=ref_catalog_scamp_backup,
                match_radius_arcsec=_sci_ref_filter_radius,
            )
            if _n_sci_after_filter > 0 and _n_sci_after_filter < _n_sci_before_filter:
                # Also update the working catalog path so filter_matched_sources
                # and AstroAlign see the cleaned catalog
                shutil.copy2(sci_catalog_scamp_backup, sci_catalog_path)
                self.logger.info(
                    "Science catalog filtered from %d to %d sources "
                    "(dropped %d ghost/stacking artifacts with no reference counterpart).",
                    _n_sci_before_filter,
                    _n_sci_after_filter,
                    _n_sci_before_filter - _n_sci_after_filter,
                )

            # Pre-compute SWarp resampling methods so Phase 1b can use them.
            # (Moved here from below so science-first GAIA SWarp has access.)
            # Use configurable undersampled threshold (default 2.5 px)
            # Read from photometry subsection for consistency with main.py, catalog.py, psf.py
            _phot_cfg_idc = (
                self.input_yaml.get("photometry", {}) or {}
                if isinstance(self.input_yaml, dict)
                else {}
            )
            undersampled_thresh = float(
                _phot_cfg_idc.get("undersampled_fwhm_threshold", 2.5)
            )
            sci_is_undersampled = fwhm_sci_pix < undersampled_thresh
            ref_is_undersampled = fwhm_ref_pix < undersampled_thresh

            def _swarp_resampling_type(
                is_undersampled: bool, fwhm_pix: float, threshold: float = 2.5
            ) -> str:
                """
                Select SWarp resampling type based on FWHM for optimal PSF preservation.

                Three-tier strategy:
                - BILINEAR: FWHM < 1.5 px (best for very small/undersampled PSFs)
                - LANCZOS2: 1.5 <= FWHM < threshold (balanced quality/preservation)
                - LANCZOS3: FWHM >= threshold (full quality for well-sampled)
                """
                if is_undersampled is None:
                    is_undersampled = False
                if fwhm_pix is None or not np.isfinite(fwhm_pix):
                    self.logger.warning(
                        "Invalid FWHM (%s), defaulting to LANCZOS3", fwhm_pix
                    )
                    return "LANCZOS3"
                if fwhm_pix < 1.5:
                    method = "BILINEAR"
                    reason = "FWHM < 1.5 px (very undersampled)"
                elif fwhm_pix < threshold:
                    method = "LANCZOS2"
                    reason = f"FWHM < {threshold} px (undersampled)"
                else:
                    method = "LANCZOS3"
                    reason = f"FWHM >= {threshold} px (well-sampled)"
                self.logger.debug(
                    "SWarp resampling: %s selected (%s, FWHM=%.2f px)",
                    method,
                    reason,
                    fwhm_pix,
                )
                return method

            sci_resampling_method = _swarp_resampling_type(
                sci_is_undersampled,
                sci_hdr_fwhm if (sci_hdr_fwhm and sci_hdr_fwhm > 0) else fwhm_sci_pix,
                undersampled_thresh,
            )
            ref_resampling_method = _swarp_resampling_type(
                ref_is_undersampled,
                ref_hdr_fwhm if (ref_hdr_fwhm and ref_hdr_fwhm > 0) else fwhm_ref_pix,
                undersampled_thresh,
            )

            # ------------------------------------------------------------------
            # Phase 1+2: Science-first GAIA astrometry (Option B)
            # ------------------------------------------------------------------
            science_first_astrometry = bool(
                isinstance(ts, dict) and ts.get("science_first_astrometry", False)
            )
            # WCS config for SCAMP quad matching parameters
            _sci_iy = getattr(self, "input_yaml", None) or {}
            _sci_wcs_cfg = _sci_iy.get("wcs", {}) if isinstance(_sci_iy, dict) else {}
            if science_first_astrometry:
                # SCAMP needs at least ~5 detections to match against GAIA.
                # Skip the GAIA phase entirely for very sparse fields to save time
                # and avoid a confusing "Not enough matched detections" warning.
                n_sci_for_gaia = len(sci_sex.get("catalog", []) or [])
                if n_sci_for_gaia < 8:
                    self.logger.info(
                        "Science-first GAIA astrometry: skipping (only %d science "
                        "detections, need >= 8 for reliable GAIA cross-match).",
                        n_sci_for_gaia,
                    )
                    science_first_astrometry = False
                else:
                    self.logger.info("Science-first GAIA astrometry: Phase 1a (SCAMP)")

                    # Compute feasible DISTORT_DEGREES for science GAIA SCAMP.
                    # Same logic as reference SCAMP: ensure enough sources for the
                    # polynomial degree.  Using n_sci_for_gaia as a proxy - SCAMP's
                    # internal GAIA matching typically matches 50-80% of sources.
                    _sci_min_sources_for_degree = {1: 12, 2: 100, 3: 180, 4: 300}
                    _sci_feasible_degree = 1
                    for _deg in range(sci_distort_order, 0, -1):
                        if n_sci_for_gaia >= _sci_min_sources_for_degree.get(_deg, 999):
                            _sci_feasible_degree = _deg
                            break

                    if _sci_feasible_degree < sci_distort_order:
                        self.logger.warning(
                            "Science has distortion order %d but only %d sources "
                            "(need %d for degree %d). GAIA SCAMP will use degree %d. "
                            "If alignment is poor, consider disabling science-first astrometry.",
                            sci_distort_order,
                            n_sci_for_gaia,
                            _sci_min_sources_for_degree.get(sci_distort_order, 999),
                            sci_distort_order,
                            _sci_feasible_degree,
                        )
                    self.logger.info(
                        "Science GAIA SCAMP: DISTORT_DEGREES=%d (sci order=%d, %d sources)",
                        _sci_feasible_degree,
                        sci_distort_order,
                        n_sci_for_gaia,
                    )

                    # Phase 1a: SCAMP on science catalog vs GAIA-DR3
                    # SCAMP writes .head next to the catalog, so output_dir must be
                    # the same directory as the catalog for the glob to find it.
                    sci_gaia_dir = science_aligned_dir
                    sci_gaia_scamp = self.run_scamp(
                        catalog_paths=sci_catalog_scamp_backup,
                        reference_cat=None,  # triggers GAIA-DR3
                        output_dir=str(sci_gaia_dir),
                        config={
                            "DISTORT_DEGREES": _sci_feasible_degree,
                            "CROSSID_RADIUS": "5.0",
                            "POSITION_MAXERR": "1.0",
                            "SN_THRESHOLDS": _sci_wcs_cfg.get(
                                "scamp_sn_thresholds", "3.0,100000.0"
                            ),
                            "MATCH_NMAX": int(
                                _sci_wcs_cfg.get("scamp_match_nmax", 0) or 0
                            ),
                            "PIXSCALE_MAXERR": float(
                                _sci_wcs_cfg.get("scamp_pixscale_maxerr", 1.2) or 1.2
                            ),
                            "POSANGLE_MAXERR": float(
                                _sci_wcs_cfg.get("scamp_posangle_maxerr", 5.0) or 5.0
                            ),
                            "MATCH_RESOL": "0.0",
                            "ASTREF_WEIGHT": "1",
                            "VERBOSE_TYPE": "FULL"
                            if self.verbose_level >= 2
                            else "NORMAL",
                        },
                    )
                    if sci_gaia_scamp is None:
                        self.logger.warning(
                            "Science GAIA SCAMP failed. Disabling science-first astrometry."
                        )
                        science_first_astrometry = False
                    else:
                        sci_head_src = sci_gaia_scamp.get("head_file")
                        if not (sci_head_src and Path(sci_head_src).exists()):
                            self.logger.warning(
                                "No GAIA SCAMP .head produced; disabling science-first astrometry."
                            )
                            science_first_astrometry = False

                if science_first_astrometry:
                    # Copy .head next to sci_image_copy for SWarp
                    sci_head_dst = Path(sci_image_copy).with_suffix(".head")
                    if Path(sci_head_src).resolve() != sci_head_dst.resolve():
                        shutil.copy2(sci_head_src, sci_head_dst)
                    _normalize_head_file(sci_head_dst)
                    self.logger.info("Copied GAIA SCAMP .head to %s", sci_head_dst)

                    # Phase 1b: SWarp science to GAIA-corrected grid
                    self.logger.info("Phase 1b: SWarp science to GAIA grid")
                    sci_gaia_swarp_dir = science_aligned_dir / "swarp_gaia"
                    sci_gaia_swarp_dir.mkdir(parents=True, exist_ok=True)

                    sci_gaia_swarp_cfg = {
                        "CENTER_TYPE": "MANUAL",
                        "CENTER": f"{center_ra:.8f},{center_dec:.8f}",
                        "PIXELSCALE_TYPE": "MANUAL",
                        "PIXEL_SCALE": sci_pix_scale,
                        "IMAGE_SIZE": f"{output_width},{output_height}",
                        "RESAMPLING_TYPE": sci_resampling_method,
                        "COMBINE": "Y",
                        "COMBINE_TYPE": "MEDIAN",
                        "OVERSAMPLING": 0,
                    }

                    sci_gaia_swarp_res = self.run_swarp(
                        [str(sci_image_copy)],
                        scamp_results=sci_gaia_scamp,
                        output_dir=str(sci_gaia_swarp_dir),
                        config=sci_gaia_swarp_cfg,
                        no_weight_maps=False,
                    )
                    if sci_gaia_swarp_res is None:
                        self.logger.warning(
                            "Science GAIA SWarp failed. Disabling science-first astrometry."
                        )
                        science_first_astrometry = False
                    else:
                        science_corrected_raw = Path(
                            sci_gaia_swarp_res["corrected_image"]
                        )
                        if not science_corrected_raw.exists():
                            self.logger.warning(
                                "Science GAIA SWarp output missing. Disabling science-first astrometry."
                            )
                            science_first_astrometry = False
                        else:
                            # Rename to a known stem for predictable catalog paths
                            science_corrected_fits = (
                                science_aligned_dir / "science_corrected.fits"
                            )
                            shutil.copy2(
                                str(science_corrected_raw),
                                str(science_corrected_fits),
                            )

                            sci_image_copy = science_corrected_fits
                            sci_image_for_swarp = science_corrected_fits

                            with fits.open(sci_image_copy) as hdul:
                                sci_head = hdul[0].header
                                sci_data = hdul[0].data
                                sci_wcs = get_wcs(sci_head)
                                sci_shape = sci_data.shape
                                from astropy.wcs.utils import (
                                    proj_plane_pixel_scales,
                                )

                                _scales = proj_plane_pixel_scales(sci_wcs)
                                sci_pix_scale = (
                                    float(np.sqrt(_scales[0] * _scales[1])) * 3600.0
                                )
                                output_width = sci_shape[1]
                                output_height = sci_shape[0]
                                # Do NOT recompute center_ra/center_dec here.
                                # Phase 1 SWarp used the original center (from
                                # pre-GAIA WCS).  Recomputing from the GAIA-corrected
                                # WCS would shift the grid center by the GAIA
                                # correction, putting science and reference on
                                # different grids (off by up to several pixels).

                            self.logger.info(
                                "Science corrected: shape=%s scale=%.4f center=(%.6f,%.6f)",
                                sci_shape,
                                sci_pix_scale,
                                center_ra,
                                center_dec,
                            )

                            # Phase 2: Re-detect sources on corrected science
                            self.logger.info(
                                "Phase 2: Re-detecting sources on corrected science..."
                            )
                            (
                                sci_fwhm_gaia,
                                sci_catalog_gaia_raw,
                                sci_scale_gaia,
                            ) = self.sextractor.run(
                                fits_path=str(sci_image_copy),
                                pixel_scale=sci_pix_scale,
                                seeing_fwhm=fwhm_sci_pix * sci_pix_scale,
                                catalog_type="FITS_LDAC",
                                use_FWHM=fwhm_sci_pix,
                                crowded=sextractor_crowded,
                                use_for_matching=True,
                                mdir=str(science_aligned_dir),
                                return_raw=True,
                                detect_thresh=0.8,
                                analysis_thresh=0.5,
                                detect_minarea=1,
                                back_size=64,
                                clean="N",
                                deblend_nthresh=32,
                                deblend_mincont=0.005,
                            )

                            # Predictable catalog path based on known stem
                            sci_catalog_path = str(
                                science_aligned_dir / "science_corrected_PYSEx_CAT.cat"
                            )

                            sci_sex = {
                                "fwhm": sci_fwhm_gaia,
                                "catalog": sci_catalog_gaia_raw,
                                "catalog_path": sci_catalog_path,
                            }
                            fwhm_sci_pix = (
                                float(sci_fwhm_gaia)
                                if sci_fwhm_gaia and float(sci_fwhm_gaia) > 0
                                else fwhm_sci_pix
                            )

                            # Backup corrected science catalog for reference SCAMP
                            sci_catalog_scamp_backup = str(
                                science_aligned_dir
                                / "science_corrected_PYSEx_CAT_scamp.cat"
                            )
                            shutil.copy2(sci_catalog_path, sci_catalog_scamp_backup)

                            self.logger.info(
                                "Corrected science catalog: %s sources, FWHM=%.2f px",
                                len(sci_catalog_gaia_raw)
                                if sci_catalog_gaia_raw is not None
                                else 0,
                                fwhm_sci_pix,
                            )

            n_sci = len(sci_sex.get("catalog", []))
            n_ref = len(ref_sex.get("catalog", []))

            fwhm_sci_pix = float(sci_sex["fwhm"]) if "fwhm" in sci_sex else 2.5
            fwhm_ref_pix = float(ref_sex["fwhm"]) if "fwhm" in ref_sex else 2.5

            # Cap pass-2 FWHM using header values (same logic as pass-1 cap).
            # Pass-2 values are used for SCAMP CROSSID_RADIUS, so inflation here
            # directly causes SCAMP to use a too-large search radius, accepting
            # poor WCS solutions with ~1 px systematic offset.
            # BUG 108: Skip capping when header FWHM is the stale config default.
            if sci_hdr_fwhm and np.isfinite(sci_hdr_fwhm) and sci_hdr_fwhm > 0:
                _sci_hdr_is_stale_p2 = abs(sci_hdr_fwhm - _config_fwhm_default) < 0.01
                if (
                    not _sci_hdr_is_stale_p2
                    and fwhm_sci_pix > FWHM_INFLATION_FACTOR * sci_hdr_fwhm
                ):
                    self.logger.warning(
                        "Pass-2 science FWHM %.1f px inflated (> %.1f x header %.1f px); capping.",
                        fwhm_sci_pix,
                        FWHM_INFLATION_FACTOR,
                        sci_hdr_fwhm,
                    )
                    fwhm_sci_pix = sci_hdr_fwhm
            if ref_hdr_fwhm and np.isfinite(ref_hdr_fwhm) and ref_hdr_fwhm > 0:
                _ref_hdr_is_stale_p2 = abs(ref_hdr_fwhm - _config_fwhm_default) < 0.01
                if (
                    not _ref_hdr_is_stale_p2
                    and fwhm_ref_pix > FWHM_INFLATION_FACTOR * ref_hdr_fwhm
                ):
                    self.logger.warning(
                        "Pass-2 reference FWHM %.1f px inflated (> %.1f x header %.1f px); capping.",
                        fwhm_ref_pix,
                        FWHM_INFLATION_FACTOR,
                        ref_hdr_fwhm,
                    )
                    fwhm_ref_pix = ref_hdr_fwhm

            # Recompute undersampling flags using the header FWHM when available.
            # The SExtractor-measured FWHM can be inflated even after point-source
            # quality cuts (e.g. ZTF science FWHM=2.03 px but SExtractor reports
            # 2.78 px).  Using the inflated value causes LANCZOS3 to be selected
            # for undersampled data, introducing ringing artifacts that distort
            # the PSF and produce dipoles in the subtraction.
            sci_fwhm_for_undersample = (
                sci_hdr_fwhm if (sci_hdr_fwhm and sci_hdr_fwhm > 0) else fwhm_sci_pix
            )
            ref_fwhm_for_undersample = (
                ref_hdr_fwhm if (ref_hdr_fwhm and ref_hdr_fwhm > 0) else fwhm_ref_pix
            )
            sci_is_undersampled = sci_fwhm_for_undersample < undersampled_thresh
            ref_is_undersampled = ref_fwhm_for_undersample < undersampled_thresh

            fwhm_sci_arcsec = fwhm_sci_pix * sci_pix_scale
            fwhm_ref_arcsec = fwhm_ref_pix * ref_pix_scale
            self.logger.info(
                'FWHM: sci=%.2f px (%.2f") ref=%.2f px (%.2f")  '
                "[header: sci=%.2f ref=%.2f  undersampled: sci=%s ref=%s]",
                fwhm_sci_pix,
                fwhm_sci_arcsec,
                fwhm_ref_pix,
                fwhm_ref_arcsec,
                sci_hdr_fwhm or -1,
                ref_hdr_fwhm or -1,
                sci_is_undersampled,
                ref_is_undersampled,
            )

            crossid_radius = max(2.0 * max(fwhm_sci_arcsec, fwhm_ref_arcsec), 3.0)
            self.logger.info("Cross-match radius: %.2f arcsec (2*FWHM)", crossid_radius)

            # Configurable minimum matched sources for a reliable SCAMP solution.
            # SCAMP needs at least ~6 matched sources for a linear WCS fit
            # (shift, scale, rotation = 4 params, plus a few extra for a stable fit).
            align_cfg = (
                iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
            )
            min_matched = int(align_cfg.get("alignment_min_matched_sources", 6))
            max_match_radius = float(
                align_cfg.get("alignment_max_match_radius_arcsec", 30.0)
            )

            # Adaptive minimum for sparse fields: if the science catalog has
            # few sources, requiring 6 matches may be impossible.  Lower the
            # gate so SCAMP can still run (a linear fit needs only 3-4 matches).
            n_sci_sources = len(sci_sex.get("catalog", []) or [])
            if n_sci_sources > 0 and n_sci_sources <= 25:
                adaptive_min = max(3, int(np.ceil(0.5 * n_sci_sources)))
                if adaptive_min < min_matched:
                    self.logger.info(
                        "Sparse field: science has only %d sources; lowering min_matched "
                        "from %d to %d (50%% of science catalog).",
                        n_sci_sources,
                        min_matched,
                        adaptive_min,
                    )
                    min_matched = adaptive_min

            def _do_match(radius_arcsec: float):
                return self.filter_matched_sources(
                    sci_cat_path=sci_sex["catalog_path"],
                    ref_cat_path=ref_sex["catalog_path"],
                    match_radius_arcsec=radius_arcsec,
                    sci_image_path=str(sci_image_copy),
                    ref_image_path=str(ref_image_copy),
                )

            try:
                _num_matched, _ = _do_match(crossid_radius)
                # Retry with larger radius if too few matches
                if _num_matched < min_matched and crossid_radius < max_match_radius:
                    retry_radius = min(crossid_radius * 2.0, max_match_radius)
                    self.logger.warning(
                        'Only %d matched sources (< %d minimum). Retrying with %.1f" radius (was %.1f").',
                        _num_matched,
                        min_matched,
                        retry_radius,
                        crossid_radius,
                    )
                    # filter_matched_sources rewrites both catalogs in place
                    # with matched-only subsets, so the unfiltered catalogs
                    # must be restored before re-matching or the retry can
                    # never find additional pairs.
                    try:
                        shutil.copy2(sci_catalog_scamp_backup, sci_catalog_path)
                        shutil.copy2(ref_catalog_scamp_backup, ref_catalog_path)
                    except OSError as _restore_err:
                        self.logger.debug(
                            "Could not restore full catalogs for retry: %s",
                            _restore_err,
                        )
                    _num_matched, _ = _do_match(retry_radius)
                    crossid_radius = retry_radius

                if _num_matched >= 3 and _num_matched < min_matched:
                    # We have enough matches for SCAMP to solve a linear WCS
                    # (4 parameters: shift+scale/rotation).  Don't inflate the
                    # radius - the WCS is good, we just have a sparse field.
                    self.logger.info(
                        'Sparse field: %d matched sources at %.1f" radius (< %d default minimum). '
                        "Proceeding with SCAMP - a linear fit needs only 3-4 matches.",
                        _num_matched,
                        crossid_radius,
                        min_matched,
                    )
                    min_matched = _num_matched

                elif _num_matched < 3:
                    # Wide-offset fallback: estimate global WCS offset from headers
                    # and retry with a radius that encompasses it. This handles cases
                    # where independently plate-solved images have large WCS discrepancies.
                    self.logger.info(
                        "Only %d matched sources after retry (< 3 minimum). "
                        "Attempting wide-offset estimation...",
                        _num_matched,
                    )
                    try:
                        # Restore original catalogs from backup before re-matching
                        shutil.copy2(sci_catalog_scamp_backup, sci_catalog_path)
                        shutil.copy2(ref_catalog_scamp_backup, ref_catalog_path)

                        dra, ddec = self._estimate_wcs_offset_from_headers(
                            str(sci_image_copy),
                            str(ref_image_copy),
                        )
                        offset_magnitude = float(np.sqrt(dra**2 + ddec**2))

                        if offset_magnitude > crossid_radius:
                            # Use a radius that encompasses the offset plus scatter
                            wide_radius = min(
                                offset_magnitude + 3.0 * crossid_radius,
                                max_match_radius * 3.0,
                            )
                            self.logger.info(
                                'Wide-offset match (from WCS headers): offset=%.1f" '
                                '(dRA=%.1f" dDec=%.1f"), using %.1f" match radius',
                                offset_magnitude,
                                dra,
                                ddec,
                                wide_radius,
                            )
                            _num_matched, _ = _do_match(wide_radius)
                            crossid_radius = wide_radius

                            if _num_matched >= min_matched:
                                self.logger.info(
                                    "Wide-offset matching succeeded: %d matched sources",
                                    _num_matched,
                                )
                            elif _num_matched >= 3:
                                self.logger.info(
                                    "Wide-offset matching found %d sources (< %d minimum). "
                                    "Proceeding with SCAMP using large CROSSID_RADIUS.",
                                    _num_matched,
                                    min_matched,
                                )
                                min_matched = _num_matched
                            else:
                                # Try catalog-based estimation as secondary
                                dra2, ddec2, n_consistent = self._estimate_wcs_offset(
                                    sci_catalog_scamp_backup,
                                    ref_catalog_scamp_backup,
                                )
                                cat_offset = float(np.sqrt(dra2**2 + ddec2**2))
                                if cat_offset > crossid_radius and n_consistent >= 3:
                                    wide_radius2 = min(
                                        cat_offset + 3.0 * crossid_radius,
                                        max_match_radius * 3.0,
                                    )
                                    if wide_radius2 > crossid_radius:
                                        shutil.copy2(
                                            sci_catalog_scamp_backup, sci_catalog_path
                                        )
                                        shutil.copy2(
                                            ref_catalog_scamp_backup, ref_catalog_path
                                        )
                                        _num_matched, _ = _do_match(wide_radius2)
                                        crossid_radius = wide_radius2
                                        if _num_matched >= 3:
                                            self.logger.info(
                                                "Catalog-based wide match: %d sources, proceeding",
                                                _num_matched,
                                            )
                                            min_matched = _num_matched
                        else:
                            self.logger.info(
                                'WCS header offset too small (%.1f").',
                                offset_magnitude,
                            )
                    except Exception as offset_err:
                        self.logger.warning(
                            "Wide-offset estimation failed: %s",
                            offset_err,
                        )

                if _num_matched < min_matched:
                    self.logger.warning(
                        "Only %d matched sources after all retries (< %d minimum). "
                        "Falling back to reproject/AstroAlign.",
                        _num_matched,
                        min_matched,
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )
            except Exception as e:
                self.logger.warning(
                    "Source matching failed: %s. Falling back to reproject/AstroAlign.",
                    e,
                )
                return self._align_fallback_reproject_then_astroalign(
                    science_image, reference_image, output_dir
                )

            self.logger.info(
                "SCAMP+SWarp alignment: %d matched sources (sci=%d ref=%d)",
                _num_matched,
                n_sci,
                n_ref,
            )
            pix_scale = sci_pix_scale

            # SCAMP: derive parameters from FWHM and pixel scale
            crossid_arcsec = max(
                1.5 * max(fwhm_sci_arcsec, fwhm_ref_arcsec), 1.5 * pix_scale, 2.0
            )
            # Use at least the cross-match radius that succeeded
            if crossid_radius > crossid_arcsec:
                crossid_arcsec = crossid_radius
            # POSITION_MAXERR: maximum positional uncertainty for sources
            # accepted in the astrometric fit.  Too tight -> SCAMP rejects
            # sources with any WCS imprecision.  Too loose -> contamination.
            # Floor at 1.0" to handle typical plate-solve uncertainties.
            is_sparse_field = _num_matched < 50
            _iy_align = getattr(self, "input_yaml", None) or {}
            _ts_align = (
                _iy_align.get("template_subtraction", {})
                if isinstance(_iy_align, dict)
                else {}
            )
            _use_extended = bool(
                isinstance(_ts_align, dict)
                and _ts_align.get("alignment_use_extended_sources", False)
            )
            position_maxerr_arcsec = max(
                1.0,
                2.0 * pix_scale,
                0.5 * fwhm_ref_arcsec,
            )
            # SN_THRESHOLDS: 2nd value controls the high-SN sample used for
            # quad formation.  For sparse fields, lower it so more sources
            # participate in pattern matching.  SCAMP's own outlier rejection
            # still discards bad sources; the quad sample just needs enough points.
            _sn_lo, _sn_hi = 1.5, 100000.0
            _iy_wcs = getattr(self, "input_yaml", None) or {}
            _wcs_cfg = _iy_wcs.get("wcs", {}) if isinstance(_iy_wcs, dict) else {}
            _yaml_sn = _wcs_cfg.get("scamp_sn_thresholds")
            if isinstance(_yaml_sn, str) and "," in _yaml_sn:
                try:
                    _parts = _yaml_sn.split(",")
                    _sn_lo = float(_parts[0])
                    _sn_hi = float(_parts[1])
                except (ValueError, IndexError):
                    pass
            # Adaptive high-SN threshold for sparse fields: if <50 matched
            # sources, lower the high-SN cut so more sources form quads.
            # With ~50 sources at SN>5, SCAMP gets ~30-40 quad candidates.
            # With <20 sources, even SN>3 may only give ~10 quads.
            if is_sparse_field and _sn_hi > 50:
                _sn_hi = 50.0 if _num_matched >= 30 else 20.0
                self.logger.info(
                    "Sparse field (%d matched): lowering SCAMP high-SN "
                    "threshold to %.0f for quad formation",
                    _num_matched,
                    _sn_hi,
                )
            sn_thresholds = f"{_sn_lo},{_sn_hi}"
            # MATCH_NMAX: limit detections for pattern matching.
            # 0=auto (use all).  For very dense fields (>500 sources), cap
            # at 500 to speed up quad matching without losing accuracy.
            _match_nmax = int(_wcs_cfg.get("scamp_match_nmax", 0) or 0)
            if _match_nmax == 0 and _num_matched > 500:
                _match_nmax = 500
                self.logger.info(
                    "Dense field (%d matched): capping SCAMP MATCH_NMAX at %d",
                    _num_matched,
                    _match_nmax,
                )
            # PIXSCALE_MAXERR / POSANGLE_MAXERR: quad matching tolerances.
            _pixscale_maxerr = float(_wcs_cfg.get("scamp_pixscale_maxerr", 1.2) or 1.2)
            _posangle_maxerr = float(_wcs_cfg.get("scamp_posangle_maxerr", 5.0) or 5.0)
            # Adaptive DISTORT_DEGREES: must be high enough to model the
            # reference image's existing distortion (SIP/PV), because SCAMP's
            # .head file REPLACES the reference WCS.  If DISTORT_DEGREES is
            # lower than the reference's distortion order, the .head degrades
            # the WCS - high-order SIP terms are lost and replaced with a
            # lower-order polynomial, introducing systematic offsets of several
            # pixels across the field.
            #
            # Polynomial degree N has (N+1)(N+2)/2 parameters per axis.
            # For sparse fields, degree 1 (linear: shift/rotation/scale) is
            # stable with as few as 5 sources.  Higher degrees require more
            # sources to avoid overfitting.
            #   Degree 1:  3 params/axis,  6 total, need >= 5 sources
            #   Degree 2:  6 params/axis, 12 total, need >= 12 sources
            #   Degree 3: 10 params/axis, 20 total, need >= 20 sources
            #   Degree 4: 15 params/axis, 30 total, need >= 30 sources
            # Minimum matched sources for each polynomial degree.
            # Degree 1 (linear WCS: shift/rotation/scale) needs only ~5 sources
            # to be stable for sparse fields.  SCAMP does not accept degree 0.
            # BUG 119: require ~2x the number of free parameters per axis
            # (degree d has (d+1)(d+2)/2 terms per axis; degree 2 -> 12 total,
            # degree 3 -> 20, degree 4 -> 30).  With 36 stars at degree 4 the
            # old threshold of 30 allowed 1.2 stars/param -> SCAMP residual
            # 0.68 px but post-SWarp RMS 2.94 px (a 4.4x overfitting ratio).
            _min_sources_for_degree = {0: 3, 1: 10, 2: 24, 3: 40, 4: 60}

            required_degree = ref_distort_order

            # Find the highest degree we can actually fit with available sources
            feasible_degree = 0
            for deg in range(required_degree, -1, -1):
                if _num_matched >= _min_sources_for_degree.get(deg, 999):
                    feasible_degree = deg
                    break

            # feasible_degree == 0 means the match count cannot support even
            # degree 1 (6 params on <5 stars).  SCAMP has no translation-only
            # mode (DISTORT_DEGREES=0 is rejected), so an under-constrained
            # degree-1 fit is worse than no SCAMP at all - use the sparse
            # field fallback instead.
            if feasible_degree == 0:
                self.logger.warning(
                    "Only %d matched sources - too few for SCAMP degree 1 "
                    "(need %d). Falling back to reproject/AstroAlign.",
                    _num_matched,
                    _min_sources_for_degree[1],
                )
                return self._align_fallback_reproject_then_astroalign(
                    science_image, reference_image, output_dir
                )
            # Track whether SCAMP's .head needs SIP preservation.
            # When SCAMP runs at a lower degree than the reference's distortion
            # order, the .head replaces high-order SIP with a lower-order PV
            # model that diverges from the true distortion at locations far
            # from matched sources.  Preserving the reference's original SIP
            # (while keeping SCAMP's linear CRVAL/CD correction) avoids this.
            preserve_sip_in_head = False
            if feasible_degree < required_degree:
                self.logger.info(
                    "Reference has distortion order %d but only %d matched sources "
                    "(need %d for degree %d). Running SCAMP at degree %d - "
                    "post-SWarp verification will reject if residuals are too large.",
                    required_degree,
                    _num_matched,
                    _min_sources_for_degree.get(required_degree, 999),
                    required_degree,
                    feasible_degree,
                )
                # Enable SIP-to-PV conversion: keep SCAMP's linear correction
                # (CRVAL/CD) but convert the reference's original high-order
                # SIP distortion to PV in the .head, so SWarp can apply both.
                preserve_sip_in_head = True

            distort_degrees = feasible_degree
            if scamp_distortion_degree is not None:
                distort_degrees = min(
                    feasible_degree, max(1, int(scamp_distortion_degree))
                )
                preserve_sip_in_head = distort_degrees < required_degree
                self.logger.info(
                    "SCAMP+SWarp retry: using conservative distortion degree %d "
                    "instead of feasible degree %d.",
                    distort_degrees,
                    feasible_degree,
                )
            # Relax ellipticity cut for sparse fields to include more sources.
            # When extended sources are enabled, allow highly elliptical galaxies
            # (up to 0.95) since they provide valuable alignment anchors.
            if _use_extended:
                _ellip_max = 0.95
            elif is_sparse_field:
                _ellip_max = 0.7
            else:
                _ellip_max = 0.5
            # Widen FWHM window when extended sources are enabled
            _fwhm_upper_mult = 10 if _use_extended else (5 if is_sparse_field else 3)
            scamp_config_base = {
                "CROSSID_RADIUS": crossid_arcsec,
                "POSITION_MAXERR": position_maxerr_arcsec,
                "SN_THRESHOLDS": sn_thresholds,
                "MATCH_NMAX": _match_nmax,
                "PIXSCALE_MAXERR": _pixscale_maxerr,
                "POSANGLE_MAXERR": _posangle_maxerr,
                "MATCH_RESOL": "0.0",  # Auto-select best matching resolution
                "ASTREF_WEIGHT": "1",  # Weight by magnitude (prioritize bright, well-measured)
                "VERBOSE_TYPE": "FULL" if self.verbose_level >= 2 else "NORMAL",
                "WRITE_XML": "Y",
                "ELLIPTICITY_MAX": _ellip_max,
            }
            scamp_config_ref = {
                **scamp_config_base,
                # Upper FWHM threshold: reject galaxies while allowing moderate
                # extension.  Extended sources need a wider window (10x) since
                # SExtractor FWHM can be inflated by blending/noise.
                "FWHM_THRESHOLDS": f"{0.3 * fwhm_ref_pix:.2f},{_fwhm_upper_mult * fwhm_ref_pix:.2f}",
            }
            # SCAMP does not accept DISTORT_DEGREES=0 ("keyword out of range").
            # Use 1 as the minimum - degree 1 is a linear WCS (shift/rotation/scale)
            # which is always valid and far better than falling back to reproject.
            scamp_config_ref["DISTORT_DEGREES"] = max(1, distort_degrees)
            sparse_note = " (sparse)" if is_sparse_field else ""
            ext_note = " (extended)" if _use_extended else ""
            distort_label = max(1, distort_degrees)
            self.logger.info(
                'SCAMP:\t\tcrossid=%.1f" maxerr=%.1f" distort=%d%s%s '
                "SN=[%s] nmax=%d pixscale=%.2f posangle=%.1f deg "
                "(ref SIP/PV order=%d, %d matched)",
                crossid_arcsec,
                position_maxerr_arcsec,
                distort_label,
                sparse_note,
                ext_note,
                sn_thresholds,
                _match_nmax,
                _pixscale_maxerr,
                _posangle_maxerr,
                ref_distort_order,
                _num_matched,
            )

            # Allow YAML to override the automatic SWarp resampling choice for expert tuning.
            # templates.swarp_resampling_science / templates.swarp_resampling_reference can be
            # set to any SWarp-supported RESAMPLING_TYPE (e.g. 'BILINEAR', 'LANCZOS2', 'LANCZOS3').
            override_sci = templates_cfg.get("swarp_resampling_science")
            override_ref = templates_cfg.get("swarp_resampling_reference")
            if isinstance(override_sci, str) and override_sci.strip():
                self.logger.info(
                    "Overriding science SWarp RESAMPLING_TYPE from config: %s -> %s",
                    sci_resampling_method,
                    override_sci.strip().upper(),
                )
                sci_resampling_method = override_sci.strip().upper()
            if isinstance(override_ref, str) and override_ref.strip():
                self.logger.info(
                    "Overriding reference SWarp RESAMPLING_TYPE from config: %s -> %s",
                    ref_resampling_method,
                    override_ref.strip().upper(),
                )
                ref_resampling_method = override_ref.strip().upper()

            swarp_config = {
                "CENTER_TYPE": "MANUAL",
                "CENTER": f"{center_ra:.8f},{center_dec:.8f}",
                "PIXELSCALE_TYPE": "MANUAL",
                "PIXEL_SCALE": pix_scale,
                "IMAGE_SIZE": f"{output_width},{output_height}",
                "RESAMPLING_TYPE": sci_resampling_method,
                # OVERSAMPLING>0 causes SWarp to compute grid extents at Nx sub-pixel
                # resolution internally then round back, producing off-by-one shape
                # mismatches when two images are resampled onto the same grid.
                # OVERSAMPLING=0 disables this entirely.
                "OVERSAMPLING": 0,
            }

            self.logger.info(
                "SWarp:\t\tsci=%s ref=%s (per-image preference; common_grid uses combined method below)",
                sci_resampling_method,
                ref_resampling_method,
            )

            self.logger.info(
                'SWarp grid:\tcenter=(%.4f, %.4f) size=%dx%d scale=%.3f"/px',
                center_ra,
                center_dec,
                output_width,
                output_height,
                pix_scale,
            )

            # Run SCAMP on reference catalog only, using science catalog as reference.
            # Science image is distortion-corrected first (no SCAMP for science).
            # Reference image is aligned to science using SCAMP, then .head file is used for SWarp.
            # Science .head is NOT used for alignment (only reference .head is included).

            ref_cat_tmp_stem = None  # will be set below if SCAMP runs with temp catalog

            if reference_already_scamp:
                self.logger.info(
                    "Reference header has SCAMP HISTORY; skipping SCAMP, using existing WCS."
                )
                scamp_result = {}
            else:
                # SCAMP uses the backup (full) catalogs, not the matched subsets.
                # The reference .head corrects the reference WCS to match the
                # science WCS; only it is placed next to the image before SWarp.
                ref_cat_path = Path(ref_catalog_scamp_backup)
                sci_cat_path = Path(sci_catalog_scamp_backup)
                ref_cat_tmp = reference_aligned_dir / f"{ref_cat_path.stem}_ref.cat"
                ref_cat_tmp_stem = ref_cat_tmp.stem

                try:
                    # Create temporary reference catalog with distinct FILTER value
                    # so SCAMP produces a .head file for it.
                    with fits.open(ref_cat_path, memmap=False) as hdul:
                        if len(hdul) > 1 and "FILTER" in hdul[1].header:
                            hdul[1].header["FILTER"] = "w_ref"
                        elif len(hdul) > 0 and "FILTER" in hdul[0].header:
                            hdul[0].header["FILTER"] = "w_ref"
                        hdul.writeto(ref_cat_tmp, overwrite=True)
                    self.logger.debug(
                        "Created temporary reference catalog with FILTER=w_ref: %s",
                        ref_cat_tmp,
                    )

                    self.logger.info(
                        "Running SCAMP on reference catalog (science catalog as astrometric anchor)..."
                    )
                    self.logger.info(
                        "Science catalog: %d sources (anchor), Reference catalog: %d sources (to be aligned)",
                        len(fits.getdata(sci_catalog_scamp_backup, ext=2)),
                        len(fits.getdata(ref_catalog_scamp_backup, ext=2)),
                    )
                    scamp_result = self.run_scamp(
                        str(ref_cat_tmp),
                        reference_cat=sci_catalog_scamp_backup,
                        output_dir=str(reference_aligned_dir),
                        config=scamp_config_ref,
                    )

                except Exception as e:
                    self.logger.error(
                        "Failed to create temporary catalog for SCAMP: %s", e
                    )
                    self.logger.warning(
                        "Falling back to single-catalog SCAMP on reference..."
                    )
                    scamp_result = self.run_scamp(
                        ref_catalog_scamp_backup,
                        reference_cat=sci_catalog_scamp_backup,
                        output_dir=str(reference_aligned_dir),
                        config=scamp_config_ref,
                    )

                if scamp_result is None:
                    # Retry SCAMP with degree 1 and larger cross-match radius
                    # before giving up on SCAMP+SWarp entirely.  SCAMP can fail
                    # due to too-strict matching parameters even when enough
                    # sources exist for a linear WCS correction.
                    _retry_config = dict(scamp_config_ref)
                    _retry_config["DISTORT_DEGREES"] = 1
                    _retry_config["CROSSID_RADIUS"] = max(float(crossid_arcsec), 5.0)
                    _retry_config["POSITION_MAXERR"] = max(
                        float(position_maxerr_arcsec), 2.0
                    )
                    # Relax quad matching tolerances for retry
                    _retry_config["PIXSCALE_MAXERR"] = max(_pixscale_maxerr * 1.5, 2.0)
                    _retry_config["POSANGLE_MAXERR"] = max(_posangle_maxerr * 1.5, 10.0)
                    self.logger.warning(
                        "SCAMP failed. Retrying with DISTORT_DEGREES=1, "
                        'CROSSID_RADIUS=%.1f", POSITION_MAXERR=%.1f", '
                        "PIXSCALE_MAXERR=%.2f, POSANGLE_MAXERR=%.1f.",
                        float(_retry_config["CROSSID_RADIUS"]),
                        float(_retry_config["POSITION_MAXERR"]),
                        float(_retry_config["PIXSCALE_MAXERR"]),
                        float(_retry_config["POSANGLE_MAXERR"]),
                    )
                    try:
                        scamp_result = self.run_scamp(
                            str(ref_cat_tmp),
                            reference_cat=sci_catalog_scamp_backup,
                            output_dir=str(reference_aligned_dir),
                            config=_retry_config,
                        )
                    except Exception as retry_err:
                        self.logger.warning("SCAMP retry also failed: %s", retry_err)
                        scamp_result = None

                if scamp_result is None:
                    self.logger.warning(
                        "SCAMP failed (both initial and retry). "
                        "Falling back to reproject/AstroAlign."
                    )
                    try:
                        ref_cat_tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

                try:
                    ref_cat_tmp.unlink(missing_ok=True)
                except Exception:
                    pass

                # Quality gate: check SCAMP astrometric residual
                scamp_distortion = (
                    scamp_result.get("distortion")
                    if isinstance(scamp_result, dict)
                    else None
                )
                max_scamp_residual = float(
                    align_cfg.get("alignment_max_scamp_residual_arcsec", 2.0)
                )
                if isinstance(scamp_distortion, dict):
                    scamp_rms = scamp_distortion.get("astrometric_rms_arcsec")
                    scamp_nstars = scamp_distortion.get("n_matched_stars")
                    if scamp_rms is not None and scamp_rms > max_scamp_residual:
                        self.logger.warning(
                            'SCAMP astrometric residual large (%.3f" > %.1f"). '
                            "Proceeding with SWarp - post-SWarp verification gate will decide.",
                            scamp_rms,
                            max_scamp_residual,
                        )
                    if scamp_nstars is not None and scamp_nstars < min_matched:
                        self.logger.warning(
                            "SCAMP matched only %d stars (< %d minimum). "
                            "Proceeding with SWarp - post-SWarp verification gate will decide.",
                            scamp_nstars,
                            min_matched,
                        )
                    if scamp_rms is None and scamp_nstars is None:
                        self.logger.warning(
                            "SCAMP XML parsing failed - quality gate bypassed. "
                            "Post-SWarp verification will be the only alignment check."
                        )
                else:
                    self.logger.warning(
                        "SCAMP distortion info unavailable - quality gate bypassed. "
                        "Post-SWarp verification will be the only alignment check."
                    )

            # Copy reference .head file next to reference image only.
            # Reference .head corrects reference WCS to match science WCS.
            # Both images are resampled onto the same fixed grid (CENTER/IMAGE_SIZE/PIXEL_SCALE).
            head_by_stem = (
                scamp_result.get("head_files_by_stem", {})
                if isinstance(scamp_result, dict)
                else {}
            )
            self.logger.debug(
                "SCAMP produced .head files for stems: %s", list(head_by_stem.keys())
            )

            label = "reference"
            cat_tmp_stem = ref_cat_tmp_stem
            orig_cat_path = ref_sex["catalog_path"]
            fits_copy = ref_image_copy

            # Try temp-catalog stem first (most common path), then original stem
            head_src = None
            if cat_tmp_stem:
                head_src = head_by_stem.get(cat_tmp_stem)
            if not head_src:
                orig_stem = Path(orig_cat_path).stem
                head_src = head_by_stem.get(orig_stem)
            # Fallback: single .head key (non-temp-catalog SCAMP path)
            if not head_src:
                head_src = (
                    scamp_result.get("head_file")
                    if isinstance(scamp_result, dict)
                    else None
                )

            if head_src and Path(head_src).exists():
                head_dst = fits_copy.with_suffix(".head")
                if Path(head_src).resolve() != head_dst.resolve():
                    try:
                        shutil.copy2(head_src, head_dst)
                        self.logger.info("Copied .head for %s SWarp", label)
                    except Exception as e:
                        log_warning_from_exception(
                            self.logger, f"Could not copy .head for {label}", e
                        )
                # Normalize CTYPE codes so SWarp recognizes PV/SIP distortion.
                if _normalize_head_file(head_dst):
                    self.logger.info(
                        "Normalized .head projection codes for %s SWarp", label
                    )
                # Convert reference's original SIP distortion to PV in the .head.
                # SCAMP writes PV (TPV) keywords at the feasible degree, which
                # loses high-order SIP when feasible_degree < required_degree.
                # _preserve_reference_sip_in_head uses sip_tpv to convert the
                # reference's full-order SIP to PV, then replaces SCAMP's
                # lower-degree PV while keeping SCAMP's linear CRVAL/CD/CRPIX.
                # SWarp only reads PV/TPV - it silently ignores SIP keywords.
                if preserve_sip_in_head:
                    self._preserve_reference_sip_in_head(head_dst, ref_image_copy)
            else:
                self.logger.warning(
                    "No SCAMP .head found for %s image (searched stems: %s, available: %s)",
                    label,
                    [cat_tmp_stem, Path(orig_cat_path).stem],
                    list(head_by_stem.keys()),
                )

            # Plot matched sources side-by-side with SCAMP-matched sources overlaid.
            # This runs after SCAMP so we can extract which sources SCAMP actually used
            # from the corrected WCS in the .head file.
            _scamp_sources = None
            if head_src and Path(head_src).exists():
                _scamp_sources = self._get_scamp_matched_sources(
                    head_path=str(head_src),
                    ref_cat_path=ref_catalog_scamp_backup,
                    sci_cat_path=sci_catalog_scamp_backup,
                    match_radius_arcsec=max(float(crossid_arcsec), 2.0),
                )
            try:
                from ..core.plotting_utils import get_plot_ext

                self.plot_matched_sources_side_by_side(
                    sci_image_path=str(sci_image_copy),
                    ref_image_path=str(ref_image_copy),
                    sci_cat_path=sci_sex["catalog_path"],
                    ref_cat_path=ref_sex["catalog_path"],
                    output_plot_path=output_dir
                    / f"Matched_Sources_{Path(sci_image_copy).stem}{get_plot_ext(self.input_yaml)}",
                    label_fontsize=7,
                    circle_radius_sci=fwhm_sci_pix,
                    circle_radius_ref=fwhm_ref_pix,
                    scamp_matched_sources=_scamp_sources,
                )
            except Exception as e:
                self.logger.debug("Matched-sources plot failed (non-fatal): %s", e)

            resample_dir = science_aligned_dir / "resampled_output"
            resample_dir.mkdir(parents=True, exist_ok=True)

            # Pre-SWarp precaution: warn if pixel scale ratio is large.
            # When the reference has a much finer pixel scale than the science,
            # resampling onto the coarser science grid degrades the reference PSF.
            # This is unavoidable (both images must share the same grid), but the
            # warning helps diagnose PSF mismatch issues in SFFT.
            if sci_pix_scale > 0 and ref_pix_scale > 0:
                _ps_ratio = max(sci_pix_scale, ref_pix_scale) / min(
                    sci_pix_scale, ref_pix_scale
                )
                if _ps_ratio > 1.5:
                    self.logger.warning(
                        'Large pixel scale ratio (%.2fx): sci=%.4f"/px\n'
                        '    ref=%.4f"/px. Resampling to the coarser grid\n'
                        "    will degrade the PSF of the finer-scale image.\n"
                        "    SFFT kernel should compensate, but subtraction\n"
                        "    quality may be reduced.",
                        _ps_ratio,
                        sci_pix_scale,
                        ref_pix_scale,
                    )

            # Science has no .head file (it defines the output grid via its WCS
            # + CRPIX at center); the reference's SCAMP .head is placed next to
            # it so SWarp applies the WCS correction.
            # Combined resampling: use the more conservative (lower quality) of
            # the two images' methods to preserve PSFs.
            sci_undersampled = (
                sci_is_undersampled if sci_is_undersampled is not None else False
            )
            ref_undersampled = (
                ref_is_undersampled if ref_is_undersampled is not None else False
            )
            # Use header-based FWHM for threshold checks - SExtractor FWHM can be
            # inflated by extended sources, causing undersampled images to be
            # treated as well-sampled (see BUG 92).
            sci_fwhm_resample = (
                sci_hdr_fwhm if (sci_hdr_fwhm and sci_hdr_fwhm > 0) else fwhm_sci_pix
            )
            ref_fwhm_resample = (
                ref_hdr_fwhm if (ref_hdr_fwhm and ref_hdr_fwhm > 0) else fwhm_ref_pix
            )
            sci_fwhm_valid = sci_fwhm_resample is not None and np.isfinite(
                sci_fwhm_resample
            )
            ref_fwhm_valid = ref_fwhm_resample is not None and np.isfinite(
                ref_fwhm_resample
            )

            # Use three-tier strategy for combined resampling
            # Default to most conservative method if either image needs it
            if sci_fwhm_valid and sci_fwhm_resample < 1.5:
                combined_resampling_method = "BILINEAR"
                reason = f"science FWHM < 1.5 px ({sci_fwhm_resample:.2f})"
            elif ref_fwhm_valid and ref_fwhm_resample < 1.5:
                combined_resampling_method = "BILINEAR"
                reason = f"reference FWHM < 1.5 px ({ref_fwhm_resample:.2f})"
            elif sci_undersampled or ref_undersampled:
                combined_resampling_method = "LANCZOS2"
                reason = "undersampled image(s) present"
            elif sci_fwhm_valid and sci_fwhm_resample < undersampled_thresh:
                combined_resampling_method = "LANCZOS2"
                reason = f"science FWHM < {undersampled_thresh} px"
            elif ref_fwhm_valid and ref_fwhm_resample < undersampled_thresh:
                combined_resampling_method = "LANCZOS2"
                reason = f"reference FWHM < {undersampled_thresh} px"
            else:
                combined_resampling_method = "LANCZOS3"
                reason = "both images well-sampled"

            swarp_config_combined = {
                **swarp_config,
                "RESAMPLING_TYPE": combined_resampling_method,
            }

            self.logger.info(
                "SWarp resampling: %s (%s)", combined_resampling_method, reason
            )

            # Run SWarp separately on each image with COMBINE=Y.
            # With COMBINE=N, SWarp clips each .resamp.fits to the input image sky footprint,
            # ignoring IMAGE_SIZE. With COMBINE=Y (single input per call), SWarp writes the
            # co-added output at exactly IMAGE_SIZE on the requested grid. This is the only
            # way to guarantee both outputs have the exact same shape.
            swarp_config_each = {
                **swarp_config_combined,
                "COMBINE": "Y",  # Force full-size output at IMAGE_SIZE
                "COMBINE_TYPE": "MEDIAN",
            }

            # SWarp run results (set only in the resampling branches) - kept in
            # scope so the resampled weight products can refresh stale sibling
            # weight maps when the aligned outputs overwrite the originals.
            swarp_res_sci = None
            swarp_res_ref = None

            if resample_mode == "wcs_only":
                # Skip SWarp resampling - apply SCAMP WCS correction to header only
                self.logger.info(
                    "Skipping SWarp resampling (WCS-only alignment for template subtraction)"
                )

                aligned_ref = (
                    output_dir / f"aligned_ref_{Path(reference_image).stem}.fits"
                )
                # Science image is never modified - use the copy as-is
                aligned_sci = Path(sci_image_for_swarp)

                shutil.copy2(ref_image_copy, aligned_ref)

                head_file = Path(ref_image_copy).with_suffix(".head")
                if head_file.exists():
                    self.logger.info(
                        "Applying SCAMP .head WCS to reference image header"
                    )
                    try:
                        from ..pipeline.wcs import _normalize_projection_codes

                        scamp_header = fits.Header.fromtextfile(str(head_file))
                        scamp_header = _normalize_projection_codes(
                            scamp_header, inplace=False
                        )
                        with fits.open(
                            aligned_ref, mode="update", memmap=False
                        ) as hdul:
                            hdr = hdul[0].header
                            hdr = remove_wcs_from_header(hdr)
                            # Validate the SCAMP .head solution itself before
                            # merging: refuse an uninvertible/malformed WCS
                            # rather than shipping a broken product.
                            _scamp_valid = False
                            try:
                                from astropy.wcs import WCS as _AWCS

                                _w = _AWCS(scamp_header, relax=True)
                                if _w.has_celestial:
                                    _nyv, _nxv = hdul[0].data.shape
                                    _ok = True
                                    for _px, _py in [
                                        (0.0, 0.0),
                                        (float(_nxv - 1), 0.0),
                                        (0.0, float(_nyv - 1)),
                                        (float(_nxv - 1), float(_nyv - 1)),
                                        ((_nxv - 1) / 2.0, (_nyv - 1) / 2.0),
                                    ]:
                                        _ra, _dec = _w.all_pix2world([_px], [_py], 0)
                                        if not (
                                            np.all(np.isfinite(_ra))
                                            and np.all(np.isfinite(_dec))
                                        ):
                                            _ok = False
                                            break
                                        _px2, _py2 = _w.all_world2pix(_ra, _dec, 0)
                                        if not (
                                            np.all(np.isfinite(_px2))
                                            and np.all(np.isfinite(_py2))
                                        ):
                                            _ok = False
                                            break
                                    if _ok:
                                        _scamp_valid = True
                            except Exception:
                                _scamp_valid = False
                            if not _scamp_valid:
                                raise ValueError(
                                    "SCAMP .head produces an invalid/non-invertible "
                                    "WCS; refusing to apply it."
                                )
                            _wcs_prefixes = (
                                "CRPIX",
                                "CRVAL",
                                "CTYPE",
                                "CD",
                                "PC",
                                "CDELT",
                                "CROTA",
                                "PV",
                                "LONPOLE",
                                "LATPOLE",
                                "EQUINOX",
                                "WCSNAME",
                                "CUNIT",
                                "WCSAXES",
                                "PROJP",
                                "LTV",
                                "LTM",
                                "RADECSYS",
                                "RADESYS",
                                "RADYSYS",
                                "LONGPOLE",
                                "TNX",
                                "SIP_",
                            )
                            _wcs_stems = ("A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_")
                            for key in scamp_header:
                                if key in ("NAXIS", "NAXIS1", "NAXIS2"):
                                    continue
                                is_wcs = any(key.startswith(p) for p in _wcs_prefixes)
                                if not is_wcs and "_" in key:
                                    stem = key.split("_")[0] + "_"
                                    is_wcs = stem in _wcs_stems and key.startswith(
                                        stem.rstrip("_")
                                    )
                                if is_wcs:
                                    hdr[key] = scamp_header[key]
                            hdr["NAXIS1"] = hdul[0].data.shape[1]
                            hdr["NAXIS2"] = hdul[0].data.shape[0]
                            hdul.flush()
                        self.logger.info(
                            "SCAMP WCS applied to reference image: %s", aligned_ref
                        )
                    except Exception as e:
                        self.logger.warning(
                            "Failed to apply SCAMP .head to reference image: %s. "
                            "Reference retains original WCS.",
                            e,
                        )
                else:
                    self.logger.warning(
                        "No SCAMP .head file found at %s; reference retains original WCS.",
                        head_file,
                    )

                self.logger.info(
                    "WCS-only alignment complete: sci=%s, ref=%s",
                    aligned_sci,
                    aligned_ref,
                )

            elif resample_mode == "native_scale":
                # Each image resampled independently keeping its native pixel scale,
                # but aligned to the same sky center. Output shapes differ if pixel
                # scales differ, but sky coverage is approximately matched.
                self.logger.info(
                    'Using native-scale resampling: science=%.4f"/px ref=%.4f"/px',
                    sci_pix_scale,
                    ref_pix_scale,
                )

                # Compute reference IMAGE_SIZE to match science sky coverage
                ref_output_width = int(
                    round(sci_shape[1] * sci_pix_scale / ref_pix_scale)
                )
                ref_output_height = int(
                    round(sci_shape[0] * sci_pix_scale / ref_pix_scale)
                )

                self.logger.info(
                    "Native-scale shapes: science=%dx%d reference=%dx%d",
                    sci_shape[1],
                    sci_shape[0],
                    ref_output_width,
                    ref_output_height,
                )

                resample_dir_sci = resample_dir / "sci"
                resample_dir_ref = resample_dir / "ref"
                resample_dir_sci.mkdir(parents=True, exist_ok=True)
                resample_dir_ref.mkdir(parents=True, exist_ok=True)

                # Science image: native pixel scale and original shape
                swarp_config_sci = {
                    **swarp_config_combined,
                    "COMBINE": "Y",
                    "COMBINE_TYPE": "MEDIAN",
                    "PIXEL_SCALE": sci_pix_scale,
                    "IMAGE_SIZE": f"{sci_shape[1]},{sci_shape[0]}",
                }

                # Reference image: native pixel scale, shape scaled to match sky coverage
                # Use combined_resampling_method for consistency - different kernels have
                # different phase responses that introduce systematic sub-pixel centroid
                # shifts between images even when the grid is identical.
                swarp_config_ref = {
                    **swarp_config_combined,
                    "COMBINE": "Y",
                    "COMBINE_TYPE": "MEDIAN",
                    "PIXEL_SCALE": ref_pix_scale,
                    "IMAGE_SIZE": f"{ref_output_width},{ref_output_height}",
                }

                # Never resample the science image - it defines the target grid.
                # SWarp resampling degrades the PSF and can introduce sub-pixel
                # shifts that produce dipoles in the subtracted image.
                aligned_sci = Path(sci_image_for_swarp)
                swarp_res_sci = {"corrected_image": str(aligned_sci)}
                self.logger.info("Native-scale: science image used as-is (no SWarp)")

                self.logger.debug("Running SWarp on reference image (native scale)...")
                swarp_res_ref = self.run_swarp(
                    [str(ref_image_copy)],
                    scamp_results=None,
                    output_dir=str(resample_dir_ref),
                    config=swarp_config_ref,
                    no_weight_maps=False,
                )

                if swarp_res_ref is None:
                    self.logger.warning("SWarp failed. Falling back to AstroAlign.")
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

                aligned_ref = Path(swarp_res_ref["corrected_image"])

                if not aligned_sci.exists() or not aligned_ref.exists():
                    self.logger.info(
                        "Could not find SWarp output images. Falling back to AstroAlign."
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

            else:
                # "common_grid" (default): Both images resampled by SWarp onto
                # the same common grid (CENTER, PIXEL_SCALE, IMAGE_SIZE).
                # This ensures consistent resampling - both images go through
                # the same SWarp interpolation kernel, producing matched PSFs
                # for subtraction.  The science image's WCS defines the grid;
                # the reference's SCAMP .head corrects its WCS before SWarp.
                resample_dir_sci = resample_dir / "sci"
                resample_dir_ref = resample_dir / "ref"
                resample_dir_sci.mkdir(parents=True, exist_ok=True)
                resample_dir_ref.mkdir(parents=True, exist_ok=True)

                # Run SWarp on science image (no .head - uses its own WCS).
                # SWarp reads WCS from the FITS header. SIP distortion was
                # already converted to PV above for SWarp compatibility.
                self.logger.info("Common-grid: resampling science image with SWarp")
                swarp_res_sci = self.run_swarp(
                    [str(sci_image_for_swarp)],
                    scamp_results=None,
                    output_dir=str(resample_dir_sci),
                    config=swarp_config_each,
                    no_weight_maps=False,
                )
                if swarp_res_sci is None:
                    self.logger.warning(
                        "SWarp failed for science image. Falling back to AstroAlign."
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )
                aligned_sci = Path(swarp_res_sci["corrected_image"])

                # Run SWarp on reference image (SCAMP .head already placed
                # next to ref_image_copy by the .head copy logic above).
                self.logger.info("Common-grid: resampling reference image with SWarp")
                swarp_res_ref = self.run_swarp(
                    [str(ref_image_copy)],
                    scamp_results=None,
                    output_dir=str(resample_dir_ref),
                    config=swarp_config_each,
                    no_weight_maps=False,
                )
                if swarp_res_ref is None:
                    self.logger.warning(
                        "SWarp failed for reference image. Falling back to AstroAlign."
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )
                aligned_ref = Path(swarp_res_ref["corrected_image"])

                if not aligned_sci.exists() or not aligned_ref.exists():
                    self.logger.info(
                        "Could not find SWarp output images. Falling back to AstroAlign."
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

                try:
                    _sci_out = fits.getdata(aligned_sci)
                    _ref_out = fits.getdata(aligned_ref)
                    _sci_nan_frac = (
                        float(np.count_nonzero(~np.isfinite(_sci_out))) / _sci_out.size
                    )
                    _ref_nan_frac = (
                        float(np.count_nonzero(~np.isfinite(_ref_out))) / _ref_out.size
                    )
                    self.logger.info(
                        "SWarp coverage:\tsci=%.1f%% ref=%.1f%%",
                        (1.0 - _sci_nan_frac) * 100,
                        (1.0 - _ref_nan_frac) * 100,
                    )
                except Exception as _diag_e:
                    self.logger.debug(
                        "Post-SWarp coverage diagnostic failed: %s", _diag_e
                    )

            # Copy to the expected resampled_dir location for downstream logic
            resampled_dir = resample_dir
            sci_target = resampled_dir / "science_image.resamp.fits"
            ref_target = resampled_dir / "reference_image.resamp.fits"
            shutil.copy2(aligned_sci, sci_target)
            shutil.copy2(aligned_ref, ref_target)
            aligned_sci = sci_target
            aligned_ref = ref_target

            # Diagnostic: measure post-SWarp alignment residual via centroid
            # cross-match. Log-only - no pixel-level corrections are applied;
            # SCAMP+SWarp is trusted as the definitive alignment.
            #
            # BUG 97: Pixel-space centroid matching is only valid for common_grid
            # mode where both images share the same pixel grid. For wcs_only and
            # native_scale, images are on different pixel grids - pixel coordinates
            # don't correspond, so matching produces meaningless offsets.
            alignment_metadata = {}
            # post_swarp_verify is the current key; the older
            # alignment_require_post_swarp_verification name is honoured when
            # the new one is unset.  An explicit False on either disables
            # verification - a plain `or` of both defaults would make
            # post_swarp_verify=False ineffective.
            _post_swarp_verify = bool(
                align_cfg.get(
                    "post_swarp_verify",
                    align_cfg.get("alignment_require_post_swarp_verification", True),
                )
            )
            if not _post_swarp_verify:
                self.logger.info(
                    "Post-SWarp verification disabled (post_swarp_verify=False); "
                    "skipping SExtractor cross-match."
                )
            elif resample_mode in ("wcs_only", "native_scale"):
                self.logger.warning(
                    "Skipping pixel-space alignment verification for "
                    "resample_mode=%s (images on different pixel grids).  A "
                    "SCAMP error of several pixels would not be caught here; "
                    "downstream consumers must re-verify alignment after "
                    "resampling to a common grid.",
                    resample_mode,
                )
            else:
                try:
                    self.logger.info(
                        "Verifying post-SWarp alignment via SExtractor cross-match..."
                    )
                    _verify_dir = str(Path(output_dir) / "post_swarp_verify")
                    # Use the actual PSF FWHM for detection so windowed centroids are
                    # measured with a matched filter.  Keep the match-tolerance FWHM
                    # capped at 4 px so the nearest-neighbor search stays tight and
                    # false matches are rejected.
                    _verify_fwhm = max(max(fwhm_sci_pix, fwhm_ref_pix), 2.5)
                    _match_tol_fwhm = min(_verify_fwhm, 4.0)

                    # Sparse-field retry: if the first SExtractor pass detects
                    # very few sources, retry with an even lower detection
                    # threshold.  Sparse fields (e.g. high-Galactic-latitude) can
                    # have only 3-10 detectable sources; the standard alignment
                    # config (DETECT_THRESH=0.8) may still miss the faintest ones.
                    _SPARSE_RETRY_THRESH = 5
                    _SPARSE_SEX_OVERRIDE = {
                        "DETECT_THRESH": 0.5,
                        "ANALYSIS_THRESH": 0.3,
                        "DETECT_MINAREA": 1,
                        "BACK_SIZE": 16,
                    }

                    with ThreadPoolExecutor(max_workers=2) as _pool:
                        _sci_fut = _pool.submit(
                            self.run_sextractor,
                            str(aligned_sci),
                            output_dir=str(Path(_verify_dir) / "sci"),
                            for_alignment=True,
                            fwhm_pixels=_verify_fwhm,
                        )
                        _ref_fut = _pool.submit(
                            self.run_sextractor,
                            str(aligned_ref),
                            output_dir=str(Path(_verify_dir) / "ref"),
                            for_alignment=True,
                            fwhm_pixels=_verify_fwhm,
                        )
                        sci_sex_result = _sci_fut.result()
                        ref_sex_result = _ref_fut.result()

                    sci_cat_verify = sci_sex_result.get("catalog")
                    ref_cat_verify = ref_sex_result.get("catalog")

                    # Filter verification catalogs to point-like sources only.
                    # Extended galaxies have centroids that differ between filters and
                    # exposures, which inflates the measured RMS/P95 and causes false
                    # rejection of good SCAMP+SWarp alignments.  Alignment itself still
                    # uses extended sources when enabled; verification must measure
                    # astrometric residuals on a clean stellar sample.
                    _verify_fwhm_ref = max(fwhm_sci_pix, fwhm_ref_pix)
                    sci_cat_verify = self._filter_pointlike_sources(
                        sci_cat_verify, _verify_fwhm_ref
                    )
                    ref_cat_verify = self._filter_pointlike_sources(
                        ref_cat_verify, _verify_fwhm_ref
                    )

                    n_sci_det = len(sci_cat_verify) if sci_cat_verify is not None else 0
                    n_ref_det = len(ref_cat_verify) if ref_cat_verify is not None else 0

                    # Sparse-field retry with even lower threshold
                    if (
                        n_sci_det < _SPARSE_RETRY_THRESH
                        or n_ref_det < _SPARSE_RETRY_THRESH
                    ):
                        self.logger.info(
                            "Sparse field detected (%d sci / %d ref sources); "
                            "retrying SExtractor with DETECT_THRESH=0.5",
                            n_sci_det,
                            n_ref_det,
                        )
                        if n_sci_det < _SPARSE_RETRY_THRESH:
                            sci_sex_result = self.run_sextractor(
                                str(aligned_sci),
                                output_dir=str(Path(_verify_dir) / "sci_sparse"),
                                for_alignment=True,
                                fwhm_pixels=_verify_fwhm,
                                config=_SPARSE_SEX_OVERRIDE,
                            )
                            sci_cat_verify = self._filter_pointlike_sources(
                                sci_sex_result.get("catalog"), _verify_fwhm_ref
                            )
                            n_sci_det = (
                                len(sci_cat_verify) if sci_cat_verify is not None else 0
                            )
                        if n_ref_det < _SPARSE_RETRY_THRESH:
                            ref_sex_result = self.run_sextractor(
                                str(aligned_ref),
                                output_dir=str(Path(_verify_dir) / "ref_sparse"),
                                for_alignment=True,
                                fwhm_pixels=_verify_fwhm,
                                config=_SPARSE_SEX_OVERRIDE,
                            )
                            ref_cat_verify = self._filter_pointlike_sources(
                                ref_sex_result.get("catalog"), _verify_fwhm_ref
                            )
                            n_ref_det = (
                                len(ref_cat_verify) if ref_cat_verify is not None else 0
                            )

                    self.logger.info(
                        "Alignment verification: detected %d sci / %d ref sources",
                        n_sci_det,
                        n_ref_det,
                    )

                    # Sparse-field: allow verification with as few as 2 sources
                    # on each side.  With 2 mutual matches we still get a
                    # meaningful median offset.
                    _min_det_for_verify = 2 if min(n_sci_det, n_ref_det) < 5 else 3

                    if (
                        sci_cat_verify is not None
                        and ref_cat_verify is not None
                        and n_sci_det >= _min_det_for_verify
                        and n_ref_det >= _min_det_for_verify
                    ):
                        from scipy.spatial import cKDTree

                        _x_col = (
                            "XWIN_IMAGE"
                            if "XWIN_IMAGE" in sci_cat_verify.colnames
                            else "X_IMAGE"
                        )
                        _y_col = (
                            "YWIN_IMAGE"
                            if "YWIN_IMAGE" in sci_cat_verify.colnames
                            else "Y_IMAGE"
                        )
                        # SExtractor uses 1-based pixel coordinates; convert to 0-based
                        sci_xy = np.column_stack(
                            [
                                np.asarray(sci_cat_verify[_x_col], float) - 1.0,
                                np.asarray(sci_cat_verify[_y_col], float) - 1.0,
                            ]
                        )
                        ref_xy = np.column_stack(
                            [
                                np.asarray(ref_cat_verify[_x_col], float) - 1.0,
                                np.asarray(ref_cat_verify[_y_col], float) - 1.0,
                            ]
                        )

                        # Mutual nearest-neighbor matching: a sci source
                        # matches a ref source only if each is the other's
                        # closest neighbor.  This eliminates false matches
                        # that artificially lower the measured offset.
                        tree_ref = cKDTree(ref_xy)
                        tree_sci = cKDTree(sci_xy)

                        d_sr, i_sr = tree_ref.query(sci_xy, k=1)
                        d_rs, i_rs = tree_sci.query(ref_xy, k=1)

                        idx_s = np.arange(len(sci_xy), dtype=int)
                        mutual = (i_rs[i_sr] == idx_s) & np.isfinite(d_sr)

                        # Adaptive match tolerance: in sparse fields the
                        # SWarp resampling kernel can shift centroids by
                        # up to ~1 px.  Use 2*FWHM normally, but widen to
                        # 3*FWHM when very few sources are available.
                        _n_total = len(sci_xy) + len(ref_xy)
                        if _n_total < 10:
                            match_tol = 3.0 * _match_tol_fwhm
                        else:
                            match_tol = 2.0 * _match_tol_fwhm
                        good = mutual & (d_sr < match_tol)
                        n_matched_verify = int(good.sum())

                        # Sparse-field: accept 2 matches (median of 2 still
                        # estimates a constant offset).
                        _min_matches = 2 if _n_total < 10 else 3

                        if n_matched_verify >= _min_matches:
                            dx = sci_xy[good, 0] - ref_xy[i_sr[good], 0]
                            dy = sci_xy[good, 1] - ref_xy[i_sr[good], 1]

                            # Skip sigma clipping for small samples -
                            # MAD-based sigma estimates are unstable for
                            # N < 8 and can discard valid matches.
                            if n_matched_verify >= 8:
                                from astropy.stats import sigma_clip as _sc_verify

                                dx_clipped = _sc_verify(dx, sigma=2.5, maxiters=3)
                                dy_clipped = _sc_verify(dy, sigma=2.5, maxiters=3)
                                both_ok = ~dx_clipped.mask & ~dy_clipped.mask
                                if np.sum(both_ok) >= _min_matches:
                                    _dx_use = dx[both_ok]
                                    _dy_use = dy[both_ok]
                                    _matched_xy = sci_xy[good][both_ok]
                                else:
                                    _dx_use = dx
                                    _dy_use = dy
                                    _matched_xy = sci_xy[good]
                            else:
                                _dx_use = dx
                                _dy_use = dy
                                _matched_xy = sci_xy[good]

                            med_dx = float(np.median(_dx_use))
                            med_dy = float(np.median(_dy_use))
                            rms_dx = float(np.std(_dx_use))
                            rms_dy = float(np.std(_dy_use))
                            _indiv_offsets = np.sqrt(_dx_use**2 + _dy_use**2)
                            _p95_offset = float(np.percentile(_indiv_offsets, 95))
                            _max_offset = float(np.max(_indiv_offsets))
                            _local_k = min(3, len(_matched_xy))
                            _local_indices = cKDTree(_matched_xy).query(
                                _matched_xy, k=_local_k
                            )[1]
                            _local_dx = np.median(_dx_use[_local_indices], axis=1)
                            _local_dy = np.median(_dy_use[_local_indices], axis=1)
                            _local_offsets = np.hypot(_local_dx, _local_dy)
                            _local_offset_p95 = float(np.percentile(_local_offsets, 95))
                            _local_offset_max = float(np.max(_local_offsets))

                            # --- Per-quadrant verification ---
                            # Ensure ALL parts of the image are aligned, not just
                            # the field center.  A good global median can hide a
                            # systematic offset in one quadrant caused by
                            # distortion-model divergence at the field edges.
                            # We split the matched sources into a 2x2 grid based
                            # on the median (x, y) of the matched sample and
                            # report per-quadrant median offset and max offset.
                            _quad_med_x = float(np.median(_matched_xy[:, 0]))
                            _quad_med_y = float(np.median(_matched_xy[:, 1]))
                            _quadrant_stats = {}
                            _quadrant_labels = [
                                (
                                    "bottom_left",
                                    _matched_xy[:, 0] <= _quad_med_x,
                                    _matched_xy[:, 1] <= _quad_med_y,
                                ),
                                (
                                    "bottom_right",
                                    _matched_xy[:, 0] > _quad_med_x,
                                    _matched_xy[:, 1] <= _quad_med_y,
                                ),
                                (
                                    "top_left",
                                    _matched_xy[:, 0] <= _quad_med_x,
                                    _matched_xy[:, 1] > _quad_med_y,
                                ),
                                (
                                    "top_right",
                                    _matched_xy[:, 0] > _quad_med_x,
                                    _matched_xy[:, 1] > _quad_med_y,
                                ),
                            ]
                            _worst_quadrant_offset = 0.0
                            for _qlabel, _qx_mask, _qy_mask in _quadrant_labels:
                                _qmask = _qx_mask & _qy_mask
                                _qn = int(_qmask.sum())
                                if _qn >= 2:
                                    _q_dx = _dx_use[_qmask]
                                    _q_dy = _dy_use[_qmask]
                                    _q_med_off = float(
                                        np.sqrt(
                                            np.median(_q_dx) ** 2
                                            + np.median(_q_dy) ** 2
                                        )
                                    )
                                    _q_max_off = float(
                                        np.max(np.sqrt(_q_dx**2 + _q_dy**2))
                                    )
                                    _quadrant_stats[_qlabel] = {
                                        "n": _qn,
                                        "median_offset_px": _q_med_off,
                                        "max_offset_px": _q_max_off,
                                    }
                                    if _q_med_off > _worst_quadrant_offset:
                                        _worst_quadrant_offset = _q_med_off
                            if _quadrant_stats:
                                _quad_summary = ", ".join(
                                    f"{_ql}: n={_qd['n']} med={_qd['median_offset_px']:.2f}px max={_qd['max_offset_px']:.2f}px"
                                    for _ql, _qd in _quadrant_stats.items()
                                )
                                self.logger.info(
                                    "Per-quadrant alignment: %s; worst_quadrant_median=%.2f px",
                                    _quad_summary,
                                    _worst_quadrant_offset,
                                )

                            total_offset = np.sqrt(med_dx**2 + med_dy**2)
                            self.logger.info(
                                stat_block(
                                    "Alignment verification:",
                                    f"offset=({med_dx:.3f}, {med_dy:.3f}) px",
                                    f"RMS=({rms_dx:.3f}, {rms_dy:.3f}) px "
                                    f"total={total_offset:.3f} px",
                                    f"P95={_p95_offset:.3f} px "
                                    f"max={_max_offset:.3f} px "
                                    f"local-P95/max={_local_offset_p95:.3f}/"
                                    f"{_local_offset_max:.3f} px",
                                    f"{n_matched_verify} matches",
                                )
                            )

                            alignment_metadata = {
                                "offset_x": med_dx,
                                "offset_y": med_dy,
                                "rms_x": rms_dx,
                                "rms_y": rms_dy,
                                "n_matched": n_matched_verify,
                                "p95_offset": _p95_offset,
                                "max_offset": _max_offset,
                                "local_offset_p95": _local_offset_p95,
                                "local_offset_max": _local_offset_max,
                                "quadrant_stats": _quadrant_stats,
                                "worst_quadrant_offset": _worst_quadrant_offset,
                            }

                            # Spatial coverage check: matched sources confined to
                            # a small region of the detector cannot validate
                            # rotation/scale over the full field.  Defer the
                            # decision to SCAMP's own astrometric residuals (the
                            # elif branch below) instead of accepting on the
                            # cluster alone.
                            try:
                                _v_hdr = fits.getheader(str(aligned_sci))
                                _v_nx = float(_v_hdr.get("NAXIS1") or 0.0)
                                _v_ny = float(_v_hdr.get("NAXIS2") or 0.0)
                            except Exception:
                                _v_nx = _v_ny = 0.0
                            if _v_nx > 0 and _v_ny > 0 and len(_matched_xy) >= 2:
                                _span_x = (
                                    float(_matched_xy[:, 0].max())
                                    - float(_matched_xy[:, 0].min())
                                ) / _v_nx
                                _span_y = (
                                    float(_matched_xy[:, 1].max())
                                    - float(_matched_xy[:, 1].min())
                                ) / _v_ny
                                if _span_x < 0.25 or _span_y < 0.25:
                                    self.logger.warning(
                                        "Post-SWarp verification: %d matched sources "
                                        "cover only %.0f%%x%.0f%% of the field - "
                                        "cluster-limited verification; deferring "
                                        "acceptance to SCAMP astrometric residuals.",
                                        n_matched_verify,
                                        100 * _span_x,
                                        100 * _span_y,
                                    )
                                    alignment_metadata = {
                                        "coverage_ok": False,
                                        "n_matched": n_matched_verify,
                                    }

                        else:
                            self.logger.info(
                                "Alignment verification: only %d matches (< %d); "
                                "checking for a coherent offset among mutual pairs.",
                                n_matched_verify,
                                _min_matches,
                            )
                            # Distinguish a genuinely sparse field from a coherent
                            # misregistration larger than the match tolerance: if
                            # most mutual nearest neighbours share a common
                            # displacement, the alignment is measurably wrong even
                            # though few pairs survive the tolerance cut.
                            _n_mut = int(mutual.sum())
                            if _n_mut >= 3:
                                _dx_all = sci_xy[mutual, 0] - ref_xy[i_sr[mutual], 0]
                                _dy_all = sci_xy[mutual, 1] - ref_xy[i_sr[mutual], 1]
                                _mdx = float(np.median(_dx_all))
                                _mdy = float(np.median(_dy_all))
                                _res = np.hypot(_dx_all - _mdx, _dy_all - _mdy)
                                _n_coh = int(np.sum(_res <= match_tol))
                                _coh_min = max(3, int(np.ceil(0.6 * _n_mut)))
                                _med_off = float(np.hypot(_mdx, _mdy))
                                if _n_coh >= _coh_min and _med_off > match_tol:
                                    self.logger.warning(
                                        "Post-SWarp verification: %d mutual pairs "
                                        "share a coherent offset of %.2f px "
                                        "(> %.2f px tolerance) - misregistration "
                                        "detected.",
                                        _n_coh,
                                        _med_off,
                                        match_tol,
                                    )
                                    alignment_metadata = {
                                        "offset_x": _mdx,
                                        "offset_y": _mdy,
                                        "rms_x": float(np.std(_dx_all)),
                                        "rms_y": float(np.std(_dy_all)),
                                        "n_matched": _n_coh,
                                        "coherent_misregistration": True,
                                    }
                    else:
                        self.logger.info(
                            "Alignment verification: SExtractor detected insufficient sources "
                            "(%d sci / %d ref; need >= %d each).",
                            n_sci_det,
                            n_ref_det,
                            _min_det_for_verify,
                        )
                except Exception as e:
                    self.logger.warning(
                        "Alignment verification failed (non-fatal): %s", e
                    )
                    alignment_metadata = {}

            # Post-SWarp quality gate: reject alignment if systematic offset
            # or RMS is too large.  A small median offset with large RMS
            # indicates widespread misalignment (e.g., bad SCAMP solution or
            # WCS distortion mismatch) that the median hides.
            #
            max_acceptable_offset = float(align_cfg.get("alignment_max_offset_px", 0.5))
            max_acceptable_rms = float(align_cfg.get("alignment_max_rms_px", 0.75))
            # True P95 tail statistic; prefer the dedicated p95 key but fall
            # back to the renamed alignment_max_p90_px threshold (stricter).
            max_acceptable_p95 = float(
                align_cfg.get(
                    "alignment_max_p95_px",
                    align_cfg.get("alignment_max_p90_px", 1.5),
                )
            )
            _min_n_for_percentile = int(
                align_cfg.get("alignment_min_sources_for_field_gate", 20)
            )
            # Scale ALL thresholds by FWHM: centroid uncertainty is
            # proportional to PSF size.  Reference FWHM = 3 px (typical good
            # seeing); clamp scaling to [0.5, 3.0] to avoid extremes.
            _gate_fwhm = max(fwhm_sci_pix, fwhm_ref_pix)
            _fwhm_scale = max(0.5, min(3.0, _gate_fwhm / 3.0))
            max_acceptable_offset *= _fwhm_scale
            max_acceptable_rms *= _fwhm_scale
            max_acceptable_p95 *= _fwhm_scale
            if alignment_metadata and "offset_x" in alignment_metadata:
                _off = np.sqrt(
                    alignment_metadata["offset_x"] ** 2
                    + alignment_metadata["offset_y"] ** 2
                )
                _rms = np.sqrt(
                    alignment_metadata.get("rms_x", 0) ** 2
                    + alignment_metadata.get("rms_y", 0) ** 2
                )
                _p95 = alignment_metadata.get("p95_offset", 0.0)
                _local_offset_max = alignment_metadata.get("local_offset_max", 0.0)
                # FWHM-scaled like every other threshold above: a coherent
                # local warp that is fatal for a 3-px PSF is a small fraction
                # of the PSF on a well-sampled image.
                _local_offset_limit = (
                    float(align_cfg.get("alignment_max_local_offset_px", 0.5))
                    * _fwhm_scale
                )
                _n_match = alignment_metadata.get("n_matched", 0)

                # Sparse-field: use adaptive minimum for offset gate.
                # With 2 matches, only check offset (RMS/P95 are meaningless
                # for N < _min_n_for_percentile anyway).
                _gate_min_matches = 2 if _n_match < 8 else 3
                # Worst-case displacement: a small median offset can hide one
                # badly placed source caused by SCAMP distortion divergence at
                # the field edges. Keep the threshold tight but FWHM-scaled.
                _max_off = alignment_metadata.get("max_offset", float("inf"))
                # Worst-case offset: keep it sub-PSF but allow a small amount of
                # field-edge flex for large, undersampled PSFs.
                _max_off_threshold = max(2.0, min(5.0, 0.4 * _gate_fwhm))
                # Per-quadrant check: if any quadrant has a median offset much
                # larger than the global median, the distortion model is
                # diverging in that region.  Use a generous threshold (2x the
                # global offset threshold, floored at 1.5px) so we only reject
                # when a quadrant is clearly misaligned, not when it's just
                # slightly worse than the field average.
                _worst_quad = alignment_metadata.get("worst_quadrant_offset", 0.0)
                _worst_quad_limit = max(1.5, max_acceptable_offset * 2.0)
                _reject = (
                    (_n_match >= _gate_min_matches and _off > max_acceptable_offset)
                    or (_n_match >= _gate_min_matches and _max_off > _max_off_threshold)
                    or (_n_match >= 3 and _local_offset_max > _local_offset_limit)
                    or (_n_match >= 8 and _worst_quad > _worst_quad_limit)
                )
                if _n_match >= _min_n_for_percentile:
                    _reject = (
                        _reject
                        or _rms > max_acceptable_rms
                        or _p95 > max_acceptable_p95
                    )

                if _reject:
                    _reasons = []
                    if _off > max_acceptable_offset:
                        _reasons.append(
                            "offset=%.2f px (> %.2f px)" % (_off, max_acceptable_offset)
                        )
                    if _max_off > _max_off_threshold:
                        _reasons.append(
                            "max_offset=%.2f px (> %.2f px)"
                            % (_max_off, _max_off_threshold)
                        )
                    if _n_match >= 3 and _local_offset_max > _local_offset_limit:
                        _reasons.append(
                            "local_offset=%.2f px (> %.2f px)"
                            % (_local_offset_max, _local_offset_limit)
                        )
                    if _n_match >= 8 and _worst_quad > _worst_quad_limit:
                        _reasons.append(
                            "worst_quadrant=%.2f px (> %.2f px)"
                            % (_worst_quad, _worst_quad_limit)
                        )
                    if _n_match >= _min_n_for_percentile:
                        if _rms > max_acceptable_rms:
                            _reasons.append(
                                "RMS=%.2f px (> %.2f px)" % (_rms, max_acceptable_rms)
                            )
                        if _p95 > max_acceptable_p95:
                            _reasons.append(
                                "P95=%.2f px (> %.2f px)" % (_p95, max_acceptable_p95)
                            )
                    # BUG 116: Galaxy-contaminated verification override.
                    # When the median offset passes the gate but RMS/P95 fail,
                    # check whether SCAMP's own residual (measured on filtered
                    # stars) is good.  Post-SWarp verification uses all SExtractor
                    # detections including galaxies with poor centroids, which
                    # inflate RMS/P95 without indicating actual misalignment.
                    _scamp_distort_info = (
                        scamp_result.get("distortion")
                        if isinstance(scamp_result, dict)
                        else None
                    )
                    _scamp_rms_pix_check = None
                    _scamp_nstars_check = None
                    if isinstance(_scamp_distort_info, dict):
                        _scamp_rms_arcsec = _scamp_distort_info.get(
                            "astrometric_rms_arcsec"
                        )
                        _scamp_nstars_check = _scamp_distort_info.get("n_matched_stars")
                        if _scamp_rms_arcsec is not None and sci_pix_scale > 0:
                            _scamp_rms_pix_check = _scamp_rms_arcsec / sci_pix_scale
                    _scamp_rms_threshold = max(1.0, min(3.0, 0.3 * _gate_fwhm))
                    _scamp_min_stars = 8 if _n_match < 20 else 15
                    # A trustworthy SCAMP solution must also have no single
                    # matched source displaced by more than the P95 tolerance;
                    # otherwise the distortion model is diverging away from the
                    # matched stars and the median offset is hiding real misalignment.
                    _max_off = alignment_metadata.get("max_offset", float("inf"))
                    _scamp_trustworthy_override = (
                        _off <= max_acceptable_offset
                        and _max_off <= _max_off_threshold
                        and _local_offset_max <= _local_offset_limit
                        and _worst_quad <= _worst_quad_limit
                        and _scamp_rms_pix_check is not None
                        and _scamp_rms_pix_check < _scamp_rms_threshold
                        and _scamp_nstars_check is not None
                        and _scamp_nstars_check >= _scamp_min_stars
                    )
                    if _scamp_trustworthy_override:
                        self.logger.info(
                            "Post-SWarp gate rejected on RMS/P95 (%s;\n"
                            "    %d matches) but median offset=%.2f px is\n"
                            "    good and SCAMP residual=%.3f px (%d stars).\n"
                            "    Galaxy contamination in verification likely.\n"
                            "    Accepting SCAMP+SWarp alignment.",
                            "; ".join(_reasons),
                            _n_match,
                            _off,
                            _scamp_rms_pix_check,
                            _scamp_nstars_check,
                        )
                    else:
                        if not bool(
                            align_cfg.get("alignment_allow_non_scamp_fallback", False)
                        ):
                            if distort_degrees > 1:
                                self.logger.warning(
                                    "Post-SWarp alignment rejected: %s (%d matches, FWHM=%.1f px). "
                                    "Retrying SCAMP+SWarp with distortion degree %d.",
                                    "; ".join(_reasons) if _reasons else "unknown",
                                    _n_match,
                                    _gate_fwhm,
                                    distort_degrees - 1,
                                )
                                return self.align_and_resample_both_images(
                                    science_image,
                                    reference_image,
                                    output_dir=output_dir,
                                    science_already_resampled=science_already_resampled,
                                    reference_already_resampled=reference_already_resampled,
                                    resample_mode=resample_mode,
                                    scamp_distortion_degree=distort_degrees - 1,
                                )
                            self.logger.warning(
                                "Post-SWarp alignment remains above the quality gate at "
                                "the minimum SCAMP distortion degree; retaining SCAMP+SWarp "
                                "instead of switching alignment methods."
                            )
                            # The aligned products still live inside the
                            # aligned_sci_*/aligned_ref_* working dirs, which the
                            # function-level finally removes on return.  Move
                            # them onto the stable in-place paths first - same
                            # convention as the normal success path (aligned
                            # image overwrites the input paths atomically).
                            for _lbl, _src, _dst in (
                                ("reference", aligned_ref, reference_image),
                                ("science", aligned_sci, science_image),
                            ):
                                _tmp = f"{_dst}.part-{os.getpid()}"
                                try:
                                    shutil.copy2(str(_src), _tmp)
                                    os.replace(_tmp, str(_dst))
                                except Exception as _mv_e:
                                    try:
                                        if os.path.isfile(_tmp):
                                            os.remove(_tmp)
                                    except OSError:
                                        pass
                                    self.logger.error(
                                        "Could not move retained SCAMP+SWarp %s "
                                        "product to %s: %s",
                                        _lbl, _dst, _mv_e,
                                    )
                                    raise
                                invalidate_fits_cache(str(_dst))
                            return {
                                "science_aligned": str(science_image),
                                "reference_aligned": str(reference_image),
                                "science_resampling_method": sci_resampling_method,
                                "reference_resampling_method": ref_resampling_method,
                                "science_undersampled": sci_is_undersampled,
                                "reference_undersampled": ref_is_undersampled,
                                "science_fwhm_pixels": fwhm_sci_pix,
                                "reference_fwhm_pixels": fwhm_ref_pix,
                                "alignment_method": "scamp_swarp",
                                "alignment_verification": alignment_metadata,
                            }
                        self.logger.warning(
                            "Post-SWarp alignment rejected: %s (%d matches, FWHM=%.1f px). "
                            "Falling back to reproject/AstroAlign.",
                            "; ".join(_reasons) if _reasons else "unknown",
                            _n_match,
                            _gate_fwhm,
                        )
                        # BUG 109: Save SWarp result as last-resort fallback.
                        # If reproject and astroalign also fail, the SWarp result
                        # (even with 2px offset) is far better than no alignment.
                        # BUG 112: Copy resampled files to persistent paths before
                        # calling fallback - reproject/AstroAlign delete the
                        # aligned_sci_* working directory, destroying the originals.
                        # BUG 113: Track all rejected results and pick the best by
                        # RMS instead of always returning SWarp. AstroAlign often
                        # has better RMS than SWarp but is still gate-rejected.
                        # BUG 115: Backup original reference_image before calling
                        # fallbacks - reproject/AstroAlign write to output_dir/{base}
                        # which is the same path as reference_image when it's already
                        # in the output dir.  Without backup, the second fallback
                        # reads the first fallback's output, not the original template.
                        _last_resort_sci = (
                            output_dir / f"swarp_last_resort_{Path(science_image).name}"
                        )
                        _last_resort_ref = (
                            output_dir
                            / f"swarp_last_resort_{Path(reference_image).name}"
                        )
                        shutil.copy2(str(aligned_sci), str(_last_resort_sci))
                        shutil.copy2(str(aligned_ref), str(_last_resort_ref))
                        # Backups go in a subdirectory: reproject names its
                        # output after the input filename, so a backup inside
                        # output_dir would be overwritten by the aligned
                        # product and the originals would be lost.
                        _backup_dir = output_dir / "._align_backup"
                        _backup_dir.mkdir(parents=True, exist_ok=True)
                        _ref_backup = (
                            _backup_dir / f"._ref_backup_{Path(reference_image).name}"
                        )
                        _sci_backup = (
                            _backup_dir / f"._sci_backup_{Path(science_image).name}"
                        )
                        shutil.copy2(reference_image, str(_ref_backup))
                        shutil.copy2(science_image, str(_sci_backup))
                        _swarp_last_resort = {
                            "science_aligned": str(_last_resort_sci),
                            "reference_aligned": str(_last_resort_ref),
                            "alignment_method": "scamp_swarp_last_resort",
                            "rejected": True,
                            "reject_rms": _rms,
                            "reject_p95": _p95,
                            "reject_offset": _off,
                            "reject_max": alignment_metadata.get(
                                "max_offset", float("inf")
                            ),
                            "reject_n_matched": _n_match,
                        }
                        # Try reproject directly (not through combined method) so
                        # we can capture rejected results with metrics.
                        _reproj_result = self.align_with_reproject(
                            str(_sci_backup), str(_ref_backup), output_dir=output_dir
                        )
                        if (
                            _reproj_result
                            and not _reproj_result.get("rejected")
                            and _reproj_result.get("science_aligned")
                        ):
                            # The aligned product was named after the backup
                            # filename; move it to the conventional in-place
                            # path before deleting the backups.
                            _res_ref = _reproj_result.get("reference_aligned")
                            try:
                                if (
                                    _res_ref
                                    and os.path.isfile(_res_ref)
                                    and os.path.abspath(str(_res_ref))
                                    != os.path.abspath(str(reference_image))
                                ):
                                    shutil.copy2(str(_res_ref), str(reference_image))
                                    invalidate_fits_cache(str(reference_image))
                                _reproj_result["reference_aligned"] = str(
                                    reference_image
                                )
                            except Exception:
                                pass
                            for _tmp in [_ref_backup, _sci_backup, _res_ref]:
                                try:
                                    if (
                                        _tmp
                                        and os.path.exists(_tmp)
                                        and os.path.abspath(str(_tmp))
                                        != os.path.abspath(
                                            str(_reproj_result.get("reference_aligned"))
                                        )
                                    ):
                                        os.remove(_tmp)
                                except OSError:
                                    pass
                            shutil.rmtree(str(_backup_dir), ignore_errors=True)
                            _reproj_result["science_aligned"] = science_image
                            return _reproj_result
                        # Save reproject rejected result to persistent path
                        _reproj_rejected = None
                        if _reproj_result and _reproj_result.get("rejected"):
                            _reproj_ref_src = _reproj_result.get("reference_aligned")
                            if _reproj_ref_src and os.path.isfile(_reproj_ref_src):
                                _reproj_ref_persist = (
                                    output_dir
                                    / f"reproject_last_resort_{Path(reference_image).name}"
                                )
                                shutil.copy2(_reproj_ref_src, str(_reproj_ref_persist))
                                _reproj_rejected = {
                                    "science_aligned": science_image,
                                    "reference_aligned": str(_reproj_ref_persist),
                                    "alignment_method": "reproject_last_resort",
                                    "rejected": True,
                                    "reject_rms": _reproj_result.get(
                                        "reject_rms", float("inf")
                                    ),
                                    "reject_p95": _reproj_result.get(
                                        "reject_p95", float("inf")
                                    ),
                                    "reject_offset": _reproj_result.get(
                                        "reject_offset", float("inf")
                                    ),
                                    "reject_max": _reproj_result.get(
                                        "reject_max", float("inf")
                                    ),
                                    "reject_n_matched": _reproj_result.get(
                                        "reject_n_matched", 0
                                    ),
                                }
                        self.logger.warning(
                            "Reproject failed. Falling back to AstroAlign."
                        )
                        _aa_result = self.align_with_astroalign(
                            str(_sci_backup), str(_ref_backup), output_dir
                        )
                        if (
                            _aa_result
                            and not _aa_result.get("rejected")
                            and _aa_result.get("science_aligned")
                        ):
                            # Same backup-filename collision as reproject:
                            # the aligned product is named after _ref_backup.
                            _res_ref = _aa_result.get("reference_aligned")
                            try:
                                if (
                                    _res_ref
                                    and os.path.isfile(_res_ref)
                                    and os.path.abspath(str(_res_ref))
                                    != os.path.abspath(str(reference_image))
                                ):
                                    shutil.copy2(str(_res_ref), str(reference_image))
                                    invalidate_fits_cache(str(reference_image))
                                _aa_result["reference_aligned"] = str(reference_image)
                            except Exception:
                                pass
                            for _tmp in [_ref_backup, _sci_backup, _res_ref]:
                                try:
                                    if (
                                        _tmp
                                        and os.path.exists(_tmp)
                                        and os.path.abspath(str(_tmp))
                                        != os.path.abspath(
                                            str(_aa_result.get("reference_aligned"))
                                        )
                                    ):
                                        os.remove(_tmp)
                                except OSError:
                                    pass
                            shutil.rmtree(str(_backup_dir), ignore_errors=True)
                            _aa_result["science_aligned"] = science_image
                            return _aa_result
                        # Save AstroAlign rejected result to persistent path
                        _aa_rejected = None
                        if _aa_result and _aa_result.get("rejected"):
                            _aa_ref_src = _aa_result.get("reference_aligned")
                            if _aa_ref_src and os.path.isfile(_aa_ref_src):
                                _aa_ref_persist = (
                                    output_dir
                                    / f"astroalign_last_resort_{Path(reference_image).name}"
                                )
                                shutil.copy2(_aa_ref_src, str(_aa_ref_persist))
                                _aa_rejected = {
                                    "science_aligned": science_image,
                                    "reference_aligned": str(_aa_ref_persist),
                                    "alignment_method": "astroalign_last_resort",
                                    "rejected": True,
                                    "reject_rms": _aa_result.get(
                                        "reject_rms", float("inf")
                                    ),
                                    "reject_p95": _aa_result.get(
                                        "reject_p95", float("inf")
                                    ),
                                    "reject_offset": _aa_result.get(
                                        "reject_offset", float("inf")
                                    ),
                                    "reject_max": _aa_result.get(
                                        "reject_max", float("inf")
                                    ),
                                    "reject_n_matched": _aa_result.get(
                                        "reject_n_matched", 0
                                    ),
                                }
                        # BUG 113: All methods rejected - pick the best by RMS.
                        # BUG 115: Exclude candidates whose aligned output is all-NaN
                        # (can happen when AstroAlign's affine_transform maps the
                        # entire reference outside the science grid).
                        _candidates = [_swarp_last_resort]
                        if _reproj_rejected:
                            _candidates.append(_reproj_rejected)
                        if _aa_rejected:
                            _candidates.append(_aa_rejected)
                        _valid_candidates = []
                        for _c in _candidates:
                            _ref_path = _c.get("reference_aligned")
                            if not _ref_path or not os.path.isfile(_ref_path):
                                continue
                            try:
                                with fits.open(_ref_path) as _h:
                                    _data = _h[0].data
                                if _data is not None and np.isfinite(_data).sum() > 0:
                                    _valid_candidates.append(_c)
                                else:
                                    self.logger.warning(
                                        "Excluding %s from last-resort: output is all-NaN/Inf.",
                                        _c.get("alignment_method", "unknown"),
                                    )
                            except Exception:
                                self.logger.warning(
                                    "Excluding %s from last-resort: cannot read output.",
                                    _c.get("alignment_method", "unknown"),
                                )
                        if not _valid_candidates:
                            self.logger.error(
                                "All alignment methods produced invalid (all-NaN) output. "
                                "No usable alignment available."
                            )
                            for _tmp in [_ref_backup, _sci_backup]:
                                try:
                                    if _tmp and os.path.exists(_tmp):
                                        os.remove(_tmp)
                                except OSError:
                                    pass
                            shutil.rmtree(str(_backup_dir), ignore_errors=True)
                            return None
                        # Prefer the candidate with the smallest worst-case offset
                        # (reject_max); if tied, use RMS and then P95. A single star
                        # displaced by many pixels is the dominant cause of dipoles,
                        # so it should outweigh a slightly lower RMS.
                        _best = min(
                            _valid_candidates,
                            key=lambda c: (
                                c.get("reject_max", float("inf")),
                                c.get("reject_rms", float("inf")),
                                c.get("reject_p95", float("inf")),
                            ),
                        )
                        for _tmp in [_ref_backup, _sci_backup]:
                            try:
                                if _tmp and os.path.exists(_tmp):
                                    os.remove(_tmp)
                            except OSError:
                                pass
                        shutil.rmtree(str(_backup_dir), ignore_errors=True)
                        self.logger.warning(
                            "All alignment methods rejected; accepting best result: %s\n"
                            "  offset=%.2f px RMS=%.2f px P95=%.2f px (%d matches)\n"
                            "  Subtraction quality may be degraded.",
                            _best.get("alignment_method", "unknown"),
                            _best.get("reject_offset", 0),
                            _best.get("reject_rms", 0),
                            _best.get("reject_p95", 0),
                            _best.get("reject_n_matched", 0),
                        )
                        return _best
                else:
                    self.logger.info(
                        stat_block(
                            "Post-SWarp alignment accepted:",
                            f"offset={_off:.2f} px",
                            f"RMS={_rms:.2f} px P95={_p95:.2f} px",
                            f"{_n_match} matches, FWHM={_gate_fwhm:.1f} px",
                        )
                    )
            elif (
                _post_swarp_verify
                and resample_mode == "common_grid"
                and bool(
                    align_cfg.get("alignment_require_post_swarp_verification", True)
                )
            ):
                # Sparse-field fallback: when post-SWarp verification cannot
                # measure offsets (too few sources detected/matched), check
                # whether SCAMP itself reported good astrometric residuals.
                # If SCAMP succeeded with a reasonable RMS and matched enough
                # stars, the SCAMP+SWarp alignment is trustworthy even without
                # independent post-SWarp source matching.  Only fall back to
                # reproject/AstroAlign if SCAMP residuals were also poor or
                # unavailable.
                _scamp_distortion = (
                    scamp_result.get("distortion")
                    if isinstance(scamp_result, dict)
                    else None
                )
                _scamp_rms_val = None
                _scamp_nstars_val = None
                if isinstance(_scamp_distortion, dict):
                    _scamp_rms_val = _scamp_distortion.get("astrometric_rms_arcsec")
                    _scamp_nstars_val = _scamp_distortion.get("n_matched_stars")

                _scamp_max_rms = float(
                    align_cfg.get("alignment_max_scamp_residual_arcsec", 2.0)
                )
                # Convert SCAMP arcsec residual to pixels for comparison
                _pixel_scale_arcsec = (
                    abs(float(fits.getheader(str(aligned_sci)).get("CDELT2", 0)))
                    * 3600.0
                )
                if _pixel_scale_arcsec > 0 and _scamp_rms_val is not None:
                    _scamp_rms_pix = _scamp_rms_val / _pixel_scale_arcsec
                else:
                    _scamp_rms_pix = None

                _scamp_trustworthy = (
                    _scamp_rms_val is not None
                    and _scamp_rms_val <= _scamp_max_rms
                    and _scamp_nstars_val is not None
                    and _scamp_nstars_val >= 3
                )

                if _scamp_trustworthy:
                    self.logger.info(
                        "Post-SWarp verification could not measure offsets (sparse field), "
                        'but SCAMP residuals are good (RMS=%.3f" / %.2f px, %d stars). '
                        "Accepting SCAMP+SWarp alignment.",
                        _scamp_rms_val,
                        _scamp_rms_pix or -1,
                        _scamp_nstars_val,
                    )
                else:
                    self.logger.warning(
                        "Post-SWarp alignment could not be measured (sparse field) "
                        "and SCAMP residuals are poor or unavailable "
                        "(SCAMP RMS=%s, stars=%s). Falling back to reproject/AstroAlign.",
                        _scamp_rms_val,
                        _scamp_nstars_val,
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

            # Sub-pixel shift correction after SWarp has been removed. The
            # alignment must be correct from the astrometric solution (SCAMP
            # distortion correction + SWarp resampling). Empirical subpixel
            # shifts generally make dipoles worse, especially when faint
            # extended sources contaminate the offset measurement.

            # Log SWarp output WCS for both images so alignment can be verified.
            # Since CENTER = overlap sky midpoint and IMAGE_SIZE = overlap region size,
            # both outputs should have identical shapes.
            sci_wcs_info = None
            ref_wcs_info = None
            for _label, _path in [("science", aligned_sci), ("reference", aligned_ref)]:
                try:
                    with fits.open(_path) as _hdul:
                        _hdr = _hdul[0].header
                        _ny, _nx = _hdul[0].data.shape
                    wcs_info = {
                        "label": _label,
                        "shape": (_ny, _nx),
                        "crpix1": float(_hdr.get("CRPIX1", 0)),
                        "crpix2": float(_hdr.get("CRPIX2", 0)),
                        "crval1": float(_hdr.get("CRVAL1", 0)),
                        "crval2": float(_hdr.get("CRVAL2", 0)),
                        "ctype1": _hdr.get("CTYPE1", "?"),
                        "ctype2": _hdr.get("CTYPE2", "?"),
                    }
                    if _label == "science":
                        sci_wcs_info = wcs_info
                    else:
                        ref_wcs_info = wcs_info
                    self.logger.info(
                        "SWarp [%s]:\tshape=%dx%d CRPIX=(%.1f,%.1f) CTYPE=%s/%s",
                        _label,
                        _ny,
                        _nx,
                        wcs_info["crpix1"],
                        wcs_info["crpix2"],
                        wcs_info["ctype1"],
                        wcs_info["ctype2"],
                    )
                except Exception as _e:
                    self.logger.debug(
                        "Could not read WCS from SWarp output [%s]: %s", _label, _e
                    )

            # Verify CRPIX consistency between science and reference outputs
            if sci_wcs_info and ref_wcs_info:
                if sci_wcs_info["shape"] != ref_wcs_info["shape"]:
                    self.logger.warning(
                        "SWarp shapes differ: sci=%s ref=%s",
                        sci_wcs_info["shape"],
                        ref_wcs_info["shape"],
                    )
                crpix_diff_x = abs(sci_wcs_info["crpix1"] - ref_wcs_info["crpix1"])
                crpix_diff_y = abs(sci_wcs_info["crpix2"] - ref_wcs_info["crpix2"])
                if crpix_diff_x > 0.01 or crpix_diff_y > 0.01:
                    self.logger.warning(
                        "CRPIX mismatch: sci=(%.1f,%.1f) ref=(%.1f,%.1f)",
                        sci_wcs_info["crpix1"],
                        sci_wcs_info["crpix2"],
                        ref_wcs_info["crpix1"],
                        ref_wcs_info["crpix2"],
                    )
                else:
                    self.logger.debug(
                        "CRPIX consistent: (%.1f,%.1f)",
                        sci_wcs_info["crpix1"],
                        sci_wcs_info["crpix2"],
                    )

            # Verify output shapes match. Only relevant for common_grid mode where
            # both images are resampled to the same grid. For wcs_only and
            # native_scale, different shapes are expected and should not trigger
            # trim/pad or fallback.
            if resample_mode in ("wcs_only", "native_scale"):
                self.logger.debug(
                    "Skipping shape verification for resample_mode=%s", resample_mode
                )
            else:
                try:
                    with fits.open(aligned_sci) as _h:
                        _sci_data = _h[0].data
                        _sci_header = _h[0].header
                        _sci_shape = _sci_data.shape
                    with fits.open(aligned_ref) as _h:
                        _ref_data = _h[0].data
                        _ref_header = _h[0].header
                        _ref_wcs = get_wcs(_ref_header)
                        _ref_shape = _ref_data.shape

                    if _sci_shape != _ref_shape:
                        dy = abs(_sci_shape[0] - _ref_shape[0])
                        dx = abs(_sci_shape[1] - _ref_shape[1])
                        self.logger.warning(
                            "SWarp shape mismatch: sci=%s ref=%s (delta %d,%d)",
                            _sci_shape,
                            _ref_shape,
                            dy,
                            dx,
                        )

                        # Large shape mismatch (>500 px) means SCAMP shifted the reference
                        # WCS enough that it no longer covers the output grid - padding with
                        # NaN would produce a spatially misaligned image.  Trigger fallback.
                        # Increased threshold to handle SWarp clipping when CRPIX is offset.
                        if dy > 500 or dx > 500:
                            self.logger.warning(
                                "Shape mismatch too large (%d,%d); falling back to reproject/AstroAlign.",
                                dy,
                                dx,
                            )
                            return self._align_fallback_reproject_then_astroalign(
                                science_image, reference_image, output_dir
                            )

                        # Small mismatch (<=20 px): SWarp rounding artefact - safe to trim/pad.
                        # Center the cutout on the same sky position used as the SWarp CENTER
                        # (center_ra, center_dec) projected into the reference pixel frame, so
                        # science and reference share the same celestial anchor point.
                        ny_target, nx_target = _sci_shape

                        from ..core.functions import nan_crop

                        try:
                            ref_cx_arr, ref_cy_arr = _ref_wcs.all_world2pix(
                                [center_ra], [center_dec], 0
                            )
                            ref_cx = float(ref_cx_arr[0])
                            ref_cy = float(ref_cy_arr[0])
                            if not (np.isfinite(ref_cx) and np.isfinite(ref_cy)):
                                raise ValueError(
                                    f"non-finite ref center: ({ref_cx}, {ref_cy})"
                                )
                        except Exception as _ce:
                            self.logger.debug(
                                "Could not project SWarp CENTER into reference WCS (%s); using pixel center instead.",
                                _ce,
                            )
                            # Use correct numpy 0-based center
                            ref_cx = (_ref_shape[1] - 1) / 2.0
                            ref_cy = (_ref_shape[0] - 1) / 2.0

                        _ref_header = _ref_header.copy()
                        _ref_data_adjusted, _ref_header = nan_crop(
                            _ref_data,
                            _ref_header,
                            ref_cx,
                            ref_cy,
                            ny_target,
                            nx_target,
                        )

                        # Do NOT overwrite CRPIX/CRVAL to the science values.  nan_crop
                        # has already shifted CRPIX by the integer slice offset so the
                        # reference WCS remains valid for the resliced data; forcing the
                        # reference CRPIX to the science centre without moving the data
                        # introduces a sub-pixel WCS/data misalignment.
                        fits.writeto(
                            aligned_ref, _ref_data_adjusted, _ref_header, overwrite=True
                        )

                        self.logger.info(
                            "Reference adjusted to science shape=%s (centered on SWarp sky CENTER, pad/trim <=20 px).",
                            (ny_target, nx_target),
                        )
                    else:
                        self.logger.info(
                            "SWarp match:\tboth images shape=%s",
                            _sci_shape,
                        )
                except Exception as _e:
                    self.logger.error(
                        "Could not verify or fix SWarp output shapes: %s. Falling back.",
                        _e,
                    )
                    return self._align_fallback_reproject_then_astroalign(
                        science_image, reference_image, output_dir
                    )

            # Overwrite the reference_image path in-place with the aligned version.
            # reference_image is already a per-science-image copy so overwriting it
            # does not affect other science images using the same original template.
            aligned_science_fpath = science_image
            aligned_reference_fpath = reference_image

            # SWarp reads the SCAMP .head file next to the input FITS during resampling
            # and writes the correct aligned WCS into the .resamp.fits output.
            # No post-SWarp WCS injection is needed or correct: the SCAMP .head has
            # CRPIX/CRVAL from the original (pre-resample) image space, so injecting
            # it after SWarp would overwrite the valid resampled-grid WCS with
            # coordinates from the wrong pixel space.

            # Validate WCS of aligned images before overwriting originals
            # Test both pix2world and world2pix to ensure WCS is fully invertible
            try:
                with fits.open(aligned_ref) as hdul:
                    ref_wcs = get_wcs(hdul[0].header)
                    nx, ny = hdul[0].data.shape[1], hdul[0].data.shape[0]
                    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
                    ref_ra, ref_dec = ref_wcs.all_pix2world([cx], [cy], 0)
                    if not (np.isfinite(ref_ra[0]) and np.isfinite(ref_dec[0])):
                        self.logger.error(
                            f"SWarp-aligned reference has invalid WCS pix2world: RA={ref_ra[0]}, Dec={ref_dec[0]}. "
                            f"Falling back to AstroAlign."
                        )
                        return self._align_fallback_reproject_then_astroalign(
                            science_image, reference_image, output_dir
                        )
                    # Test world2pix (critical for nan_crop center calculation)
                    test_px, test_py = _safe_world2pix(
                        ref_wcs, ref_ra[0], ref_dec[0], 0
                    )
                    test_px, test_py = (
                        float(np.atleast_1d(test_px)[0]),
                        float(np.atleast_1d(test_py)[0]),
                    )
                    if not (np.isfinite(test_px) and np.isfinite(test_py)):
                        self.logger.error(
                            f"SWarp-aligned reference has non-invertible WCS: world2pix returned NaN/Inf. "
                            f"Falling back to AstroAlign."
                        )
                        return self._align_fallback_reproject_then_astroalign(
                            science_image, reference_image, output_dir
                        )
            except Exception as e:
                self.logger.error(
                    "Failed to validate WCS of SWarp-aligned reference: %s", e
                )
                return self._align_fallback_reproject_then_astroalign(
                    science_image, reference_image, output_dir
                )

            try:
                with fits.open(aligned_sci) as hdul:
                    sci_wcs = get_wcs(hdul[0].header)
                    nx, ny = hdul[0].data.shape[1], hdul[0].data.shape[0]
                    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
                    sci_ra, sci_dec = sci_wcs.all_pix2world([cx], [cy], 0)
                    if not (np.isfinite(sci_ra[0]) and np.isfinite(sci_dec[0])):
                        self.logger.error(
                            f"SWarp-aligned science has invalid WCS pix2world: RA={sci_ra[0]}, Dec={sci_dec[0]}. "
                            f"Falling back to AstroAlign."
                        )
                        return self._align_fallback_reproject_then_astroalign(
                            science_image, reference_image, output_dir
                        )
                    # Test world2pix (critical for nan_crop center calculation)
                    test_px, test_py = _safe_world2pix(
                        sci_wcs, sci_ra[0], sci_dec[0], 0
                    )
                    test_px, test_py = (
                        float(np.atleast_1d(test_px)[0]),
                        float(np.atleast_1d(test_py)[0]),
                    )
                    if not (np.isfinite(test_px) and np.isfinite(test_py)):
                        self.logger.error(
                            f"SWarp-aligned science has non-invertible WCS: world2pix returned NaN/Inf. "
                            f"Falling back to AstroAlign."
                        )
                        return self._align_fallback_reproject_then_astroalign(
                            science_image, reference_image, output_dir
                        )
            except Exception as e:
                self.logger.error(
                    "Failed to validate WCS of SWarp-aligned science: %s", e
                )
                return self._align_fallback_reproject_then_astroalign(
                    science_image, reference_image, output_dir
                )

            # Copy aligned products into place ATOMICALLY: copy to a sibling
            # temp then os.replace, so a mid-copy failure can never leave a
            # truncated FITS that downstream subtraction would consume.  Any
            # failure is a hard error (raised), not a warning - a partial
            # primary science frame is worse than failing the alignment.
            for _label, _src, _dst in (
                ("reference", aligned_ref, aligned_reference_fpath),
                ("science", aligned_sci, aligned_science_fpath),
            ):
                _tmp = f"{_dst}.part-{os.getpid()}"
                try:
                    shutil.copy2(str(_src), _tmp)
                    os.replace(_tmp, str(_dst))
                except Exception as _copy_e:
                    try:
                        if os.path.isfile(_tmp):
                            os.remove(_tmp)
                    except OSError:
                        pass
                    self.logger.error(
                        "Could not save aligned %s image %s atomically: %s",
                        _label,
                        _dst,
                        _copy_e,
                    )
                    self.logger.error(
                        "Destructive aligned copy for %s image failed; "
                        "aborting this alignment (originals left in place).",
                        _label,
                    )
                    raise
            try:
                self.logger.debug(
                    "Saved aligned reference image to: %s",
                    aligned_reference_fpath,
                )
                refresh_sibling_weight_map(
                    str(aligned_reference_fpath),
                    weight_fpath=(
                        (swarp_res_ref or {}).get("weight_image")
                        if isinstance(swarp_res_ref, dict)
                        else None
                    ),
                    logger=self.logger,
                )
            except Exception as e:
                self.logger.warning(
                    "Could not refresh weight map for aligned reference %s: %s",
                    aligned_reference_fpath,
                    e,
                )

            try:
                self.logger.debug(
                    "Overwrote science image with aligned version: %s",
                    aligned_science_fpath,
                )
                if str(aligned_sci) != str(aligned_science_fpath):
                    refresh_sibling_weight_map(
                        str(aligned_science_fpath),
                        weight_fpath=(
                            (swarp_res_sci or {}).get("weight_image")
                            if isinstance(swarp_res_sci, dict)
                            else None
                        ),
                        logger=self.logger,
                    )
            except Exception as e:
                self.logger.warning(
                    "Could not refresh weight map for aligned science %s: %s",
                    aligned_science_fpath,
                    e,
                )
            # Keep SIP/TPV distortion coefficients in header to preserve distortion correction
            # SWarp outputs TAN projection but the distortion model is still needed for accurate WCS
            # Removing SIP coefficients causes systematic WCS errors across the field
            # SWarp resampling does not inherently correct distortion - it just applies linear transforms
            self.logger.debug(
                "Preserving SIP/TPV distortion coefficients in aligned science image header"
            )

            # Working dirs removed only after the aligned copies are in place.
            if science_aligned_dir.exists():
                shutil.rmtree(science_aligned_dir, ignore_errors=True)
                self.logger.debug(
                    "Removed aligned working dir: %s", science_aligned_dir
                )
            if (
                reference_aligned_dir.exists()
                and reference_aligned_dir != science_aligned_dir
            ):
                shutil.rmtree(reference_aligned_dir, ignore_errors=True)
                self.logger.debug(
                    "Removed aligned working dir: %s", reference_aligned_dir
                )

            return {
                "science_aligned": str(aligned_science_fpath),
                "reference_aligned": str(aligned_reference_fpath),
                "science_resampling_method": sci_resampling_method,
                "reference_resampling_method": ref_resampling_method,
                "science_undersampled": sci_is_undersampled,
                "reference_undersampled": ref_is_undersampled,
                "science_fwhm_pixels": fwhm_sci_pix,
                "reference_fwhm_pixels": fwhm_ref_pix,
                "alignment_method": "scamp_swarp",
                "alignment_verification": alignment_metadata,
            }

        except Exception as e:
            import sys

            exc_type, _, exc_tb = sys.exc_info()
            fname = os.path.basename(exc_tb.tb_frame.f_code.co_filename)
            lineno = exc_tb.tb_lineno
            self.logger.error(
                f"Alignment failed: Type: {exc_type.__name__} File: {fname} Line: {lineno} Message: {e}"
            )
            return None
        finally:
            # Every early-return/exception path must release the working dirs
            # (success already removes them; rmtree is a no-op there).  These
            # contain full copies of both images.
            for _wd in (
                locals().get("science_aligned_dir"),
                locals().get("reference_aligned_dir"),
            ):
                if _wd is None:
                    continue
                try:
                    shutil.rmtree(str(_wd), ignore_errors=True)
                except Exception:
                    pass

    # ------------------------------ Reproject (WCS-based) path ------------------------------

    def align_with_reproject(
        self,
        science_image: str,
        reference_image: str,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[Dict]:
        """
        Align the reference image onto the science image pixel grid using WCS reprojection.
        Requires valid WCS in both FITS headers. Returns same dict as align_with_astroalign, or None on failure.

        Uses ReprojectConfig from input_yaml to select the reproject method (adaptive,
        interp, exact) with automatic fallback.  This respects user-configured options
        such as reproject_method, reproject_interp_order, and reproject_parallel.
        """
        if not HAS_REPROJECT:
            self.logger.debug(
                "reproject package not available; skipping reproject alignment."
            )
            return None
        try:
            output_dir = (
                Path(output_dir)
                if output_dir is not None
                else Path(science_image).parent
            )
            with fits.open(science_image, mode="readonly") as h_sci:
                sci_data = h_sci[0].data
                sci_header = h_sci[0].header
                if sci_data is None or sci_data.size == 0:
                    return None
                if sci_data.dtype.kind != "f":
                    sci_data = sci_data.astype(np.float32)
            with fits.open(reference_image, mode="readonly") as h_ref:
                ref_data = h_ref[0].data
                ref_header = h_ref[0].header
                if ref_data is None or ref_data.size == 0:
                    return None
                if ref_data.dtype.kind != "f":
                    ref_data = ref_data.astype(np.float32)
            sci_wcs = get_wcs(sci_header)
            ref_wcs = get_wcs(ref_header)
            if sci_wcs is None or ref_wcs is None:
                self.logger.debug(
                    "Reproject: missing WCS in science or reference header."
                )
                return None

            # --- Source-based WCS refinement ---
            # Reproject trusts both WCS blindly - independently plate-solved
            # images can disagree by several pixels due to differential
            # atmospheric refraction, flexure, or plate-solution drift.  We
            # refine the reference WCS using matched source positions before
            # reprojection, preserving the reference's SIP distortion.
            # _compute_relative_wcs_correction fits an affine model
            # (shift + rotation + scale) to the pixel-space residuals and
            # applies it as a CRVAL + CD correction.
            try:
                _reproj_refine_dir = Path(output_dir) / "reproject_wcs_refine"
                _reproj_refine_dir.mkdir(parents=True, exist_ok=True)

                # input_yaml["fwhm"] is still the config default here (the
                # measured value is only written back after subtraction); the
                # measured FWHM lives on the science header.
                _refine_fwhm = max(
                    self._science_header_fwhm(science_image)
                    or (
                        float(self.input_yaml.get("fwhm", 3.0))
                        if hasattr(self, "input_yaml")
                        else 3.0
                    ),
                    2.5,
                )
                with ThreadPoolExecutor(max_workers=2) as _pool:
                    _sci_fut = _pool.submit(
                        self.run_sextractor,
                        science_image,
                        output_dir=str(_reproj_refine_dir / "sci"),
                        for_alignment=True,
                        fwhm_pixels=_refine_fwhm,
                    )
                    _ref_fut = _pool.submit(
                        self.run_sextractor,
                        reference_image,
                        output_dir=str(_reproj_refine_dir / "ref"),
                        for_alignment=True,
                        fwhm_pixels=_refine_fwhm,
                    )
                    _sci_sex_refine = _sci_fut.result()
                    _ref_sex_refine = _ref_fut.result()
                _sci_cat_refine = _sci_sex_refine.get("catalog")
                _ref_cat_refine = _ref_sex_refine.get("catalog")
                _n_sci_refine = (
                    len(_sci_cat_refine) if _sci_cat_refine is not None else 0
                )
                _n_ref_refine = (
                    len(_ref_cat_refine) if _ref_cat_refine is not None else 0
                )

                # Sparse-field retry with lower threshold
                if _n_sci_refine < 5 or _n_ref_refine < 5:
                    self.logger.info(
                        "Reproject WCS refine: sparse field (%d sci / %d ref); "
                        "retrying SExtractor with DETECT_THRESH=0.5",
                        _n_sci_refine,
                        _n_ref_refine,
                    )
                    _SPARSE_REFINE_OVERRIDE = {
                        "DETECT_THRESH": 0.5,
                        "ANALYSIS_THRESH": 0.3,
                        "DETECT_MINAREA": 1,
                        "BACK_SIZE": 16,
                    }
                    if _n_sci_refine < 5:
                        _sci_sex_refine = self.run_sextractor(
                            science_image,
                            output_dir=str(_reproj_refine_dir / "sci_sparse"),
                            for_alignment=True,
                            fwhm_pixels=_refine_fwhm,
                            config=_SPARSE_REFINE_OVERRIDE,
                        )
                        _sci_cat_refine = _sci_sex_refine.get("catalog")
                        _n_sci_refine = (
                            len(_sci_cat_refine) if _sci_cat_refine is not None else 0
                        )
                    if _n_ref_refine < 5:
                        _ref_sex_refine = self.run_sextractor(
                            reference_image,
                            output_dir=str(_reproj_refine_dir / "ref_sparse"),
                            for_alignment=True,
                            fwhm_pixels=_refine_fwhm,
                            config=_SPARSE_REFINE_OVERRIDE,
                        )
                        _ref_cat_refine = _ref_sex_refine.get("catalog")
                        _n_ref_refine = (
                            len(_ref_cat_refine) if _ref_cat_refine is not None else 0
                        )

                if (
                    _sci_cat_refine is not None
                    and _ref_cat_refine is not None
                    and _n_sci_refine >= 3
                    and _n_ref_refine >= 3
                ):
                    # Filter science catalog to only sources with reference counterparts
                    _reproj_filter_radius = max(
                        3.0
                        * _refine_fwhm
                        * (
                            float(self.input_yaml.get("pixel_scale", 1.0))
                            if hasattr(self, "input_yaml")
                            else 1.0
                        ),
                        10.0,
                    )
                    self._filter_sci_to_ref_counterparts(
                        sci_cat_path=_sci_sex_refine["catalog_path"],
                        ref_cat_path=_ref_sex_refine["catalog_path"],
                        match_radius_arcsec=_reproj_filter_radius,
                    )
                    _refine_crossid = max(
                        2.0
                        * _refine_fwhm
                        * (
                            float(self.input_yaml.get("pixel_scale", 1.0))
                            if hasattr(self, "input_yaml")
                            else 1.0
                        ),
                        3.0,
                    )
                    _n_matched_refine, _ = self.filter_matched_sources(
                        sci_cat_path=_sci_sex_refine["catalog_path"],
                        ref_cat_path=_ref_sex_refine["catalog_path"],
                        match_radius_arcsec=_refine_crossid,
                        sci_image_path=science_image,
                        ref_image_path=reference_image,
                    )
                    if _n_matched_refine >= 3:
                        _refine_head_path = str(
                            _reproj_refine_dir / "reference_wcs_corrected.head"
                        )
                        _refine_result = self._compute_relative_wcs_correction(
                            sci_image_path=science_image,
                            ref_image_path=reference_image,
                            sci_cat_path=_sci_sex_refine["catalog_path"],
                            ref_cat_path=_ref_sex_refine["catalog_path"],
                            output_head_path=_refine_head_path,
                        )
                        if (
                            _refine_result is not None
                            and Path(_refine_head_path).exists()
                        ):
                            from ..pipeline.wcs import _normalize_projection_codes

                            _corrected_hdr = fits.Header.fromtextfile(_refine_head_path)
                            _corrected_hdr = _normalize_projection_codes(
                                _corrected_hdr, inplace=False
                            )
                            ref_header = remove_wcs_from_header(ref_header)
                            _wcs_prefixes = (
                                "CRPIX",
                                "CRVAL",
                                "CTYPE",
                                "CD",
                                "PC",
                                "CDELT",
                                "CROTA",
                                "PV",
                                "LONPOLE",
                                "LATPOLE",
                                "EQUINOX",
                                "WCSNAME",
                                "CUNIT",
                                "WCSAXES",
                                "PROJP",
                                "LTV",
                                "LTM",
                                "RADECSYS",
                                "RADESYS",
                                "RADYSYS",
                                "LONGPOLE",
                                "TNX",
                                "SIP_",
                            )
                            _wcs_stems = ("A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_")
                            for _key in _corrected_hdr:
                                if _key in ("NAXIS", "NAXIS1", "NAXIS2"):
                                    continue
                                _is_wcs = any(_key.startswith(p) for p in _wcs_prefixes)
                                if not _is_wcs and "_" in _key:
                                    _stem = _key.split("_")[0] + "_"
                                    _is_wcs = _stem in _wcs_stems and _key.startswith(
                                        _stem.rstrip("_")
                                    )
                                if _is_wcs:
                                    ref_header[_key] = _corrected_hdr[_key]
                            ref_wcs = get_wcs(ref_header)
                            if ref_wcs is not None:
                                self.logger.info(
                                    "Reproject: reference WCS refined via source matching "
                                    "(%d sources, method=%s, RMS=%.3f px). "
                                    "Using corrected WCS for reprojection.",
                                    _refine_result.get("n_sources", 0),
                                    _refine_result.get("method", "unknown"),
                                    _refine_result.get("rms_px", 0.0),
                                )
                            else:
                                self.logger.warning(
                                    "Reproject: corrected WCS is invalid; "
                                    "falling back to original reference WCS."
                                )
                                ref_wcs = get_wcs(
                                    fits.open(reference_image, mode="readonly")[
                                        0
                                    ].header
                                )
                        else:
                            self.logger.info(
                                "Reproject: relative WCS correction failed or "
                                "produced no .head; using original reference WCS."
                            )
                    else:
                        self.logger.info(
                            "Reproject: only %d matched sources for WCS refine "
                            "(< 3 minimum); using original reference WCS.",
                            _n_matched_refine,
                        )
                else:
                    self.logger.info(
                        "Reproject: insufficient sources for WCS refine "
                        "(%d sci / %d ref); using original reference WCS.",
                        _n_sci_refine,
                        _n_ref_refine,
                    )
            except Exception as _refine_exc:
                self.logger.debug(
                    "Reproject WCS refinement skipped (non-fatal): %s",
                    _refine_exc,
                )
                # Ensure ref_wcs is still valid (reload from original header)
                try:
                    ref_wcs = get_wcs(ref_header)
                except Exception:
                    pass

            # reproject handles NaN poorly; zero them and rely on footprint coverage
            ref_valid_mask = np.isfinite(ref_data)
            n_nan = int(np.sum(~ref_valid_mask))
            if n_nan > 0:
                self.logger.info(
                    "Reference has %d NaN pixels (%.2f%%) - replacing with 0 before reprojection.",
                    n_nan,
                    100.0 * n_nan / ref_data.size,
                )
                ref_data = np.where(ref_valid_mask, ref_data, 0.0)

            # Build reproject config from input_yaml (same as templates.py)
            iy = getattr(self, "input_yaml", None) or {}
            align_cfg = iy.get("alignment", {}) if isinstance(iy, dict) else {}
            quality_cfg = (
                iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
            )
            req_method = (
                str(align_cfg.get("reproject_method", "adaptive")).lower().strip()
            )
            interp_order = (
                str(align_cfg.get("reproject_interp_order", "bicubic")).lower().strip()
            )
            use_parallel = bool(align_cfg.get("reproject_parallel", False))
            roundtrip = bool(align_cfg.get("reproject_roundtrip_coords", True))
            conserve_flux = bool(
                align_cfg.get("reproject_adaptive_conserve_flux", False)
            )
            center_jacobian = bool(
                align_cfg.get("reproject_adaptive_center_jacobian", False)
            )

            # center_jacobian needed for large rotation differences (>30 deg);
            # the default Jacobian approximation degrades there
            try:
                sci_rot = np.degrees(
                    np.arctan2(sci_wcs.wcs.cd[0, 1], sci_wcs.wcs.cd[0, 0])
                )
                ref_rot = np.degrees(
                    np.arctan2(ref_wcs.wcs.cd[0, 1], ref_wcs.wcs.cd[0, 0])
                )
                _rot_diff = abs(sci_rot - ref_rot)
                if _rot_diff > 180:
                    _rot_diff = 360 - _rot_diff
                if not center_jacobian and _rot_diff > 30.0:
                    center_jacobian = True
                    self.logger.info(
                        "Large rotation (%.1f deg) - enabling center_jacobian for "
                        "more accurate reproject_adaptive resampling.",
                        _rot_diff,
                    )
            except Exception:
                pass

            # Normalise interp_order string for reproject_interp
            _interp_map = {
                "nearest": "nearest-neighbor",
                "nearest-neighbor": "nearest-neighbor",
                "nn": "nearest-neighbor",
                "bilinear": "bilinear",
                "linear": "bilinear",
                "1": "bilinear",
                "biquadratic": "biquadratic",
                "2": "biquadratic",
                "bicubic": "bicubic",
                "cubic": "bicubic",
                "3": "bicubic",
            }
            interp_order_norm = _interp_map.get(interp_order, "bilinear")

            # Bicubic/biquadratic ring on undersampled PSFs - downgrade to bilinear
            # input_yaml["fwhm"] is still the config default during alignment;
            # the measured FWHM lives on the science header.
            _fwhm = self._science_header_fwhm(science_image) or (
                float(iy.get("fwhm", 0.0)) if isinstance(iy, dict) else 0.0
            )
            _us_thresh_reproj = (
                float(
                    (iy.get("photometry", {}) or {}).get(
                        "undersampled_fwhm_threshold", 2.5
                    )
                )
                if isinstance(iy, dict)
                else 2.5
            )
            if (
                _fwhm > 0
                and _fwhm < _us_thresh_reproj
                and interp_order_norm in ("bicubic", "biquadratic")
            ):
                self.logger.info(
                    "Undersampled image (FWHM=%.2f px < %.1f) - downgrading %s to bilinear "
                    "to avoid ringing artifacts.",
                    _fwhm,
                    _us_thresh_reproj,
                    interp_order_norm,
                )
                interp_order_norm = "bilinear"

            # Fallback order: exact-first for best geometric accuracy
            all_methods = ("exact", "adaptive", "interp")
            if req_method in all_methods:
                fallbacks = [req_method] + [m for m in all_methods if m != req_method]
            else:
                fallbacks = ["exact", "adaptive", "interp"]

            aligned_ref = None
            footprint = None
            used_method = None
            last_exc = None

            for m in fallbacks:
                try:
                    if m == "adaptive":
                        if reproject_adaptive is None:
                            continue
                        aligned_ref, footprint = reproject_adaptive(
                            (ref_data, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            roundtrip_coords=roundtrip,
                            parallel=use_parallel,
                            conserve_flux=conserve_flux,
                            center_jacobian=center_jacobian,
                            **(
                                {"despike_jacobian": True}
                                if "despike_jacobian" in _ADAPTIVE_PARAMS
                                else {}
                            ),
                        )
                    elif m == "interp":
                        aligned_ref, footprint = reproject_interp(
                            (ref_data, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            order=interp_order_norm,
                            roundtrip_coords=roundtrip,
                        )
                    else:  # exact
                        try:
                            from reproject import reproject_exact
                        except ImportError:
                            continue
                        aligned_ref, footprint = reproject_exact(
                            (ref_data, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            parallel=use_parallel,
                        )
                    used_method = m
                    break
                except Exception as _e:
                    last_exc = _e
                    self.logger.debug("Reproject (%s) failed: %s", m, _e)

            if used_method is None or aligned_ref is None or footprint is None:
                self.logger.warning(
                    "Reproject alignment failed (all methods): %s", last_exc
                )
                return None

            # Footprint coverage check - zero overlap means WCS mismatch
            fp_mask = footprint.astype(bool)
            # Zero-filled NaN pixels contribute 0 flux but full overlap
            # weight: an output pixel partly over invalid input is diluted
            # by the valid fraction, and one fully inside a hole reads as
            # real ~zero data.  Reproject the validity map with the same
            # backend: rescale where most input was real, mask where not.
            _weight_fp = np.asarray(footprint, dtype=np.float32)
            if not ref_valid_mask.all():
                try:
                    _vsrc = ref_valid_mask.astype(np.float64)
                    if used_method == "adaptive":
                        _vf, _ = reproject_adaptive(
                            (_vsrc, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            roundtrip_coords=roundtrip,
                            parallel=use_parallel,
                            conserve_flux=conserve_flux,
                            center_jacobian=center_jacobian,
                            **(
                                {"despike_jacobian": True}
                                if "despike_jacobian" in _ADAPTIVE_PARAMS
                                else {}
                            ),
                        )
                    elif used_method == "interp":
                        _vf, _ = reproject_interp(
                            (_vsrc, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            order=interp_order_norm,
                            roundtrip_coords=roundtrip,
                        )
                    else:
                        from reproject import reproject_exact

                        _vf, _ = reproject_exact(
                            (_vsrc, ref_wcs),
                            sci_wcs,
                            shape_out=sci_data.shape,
                            parallel=use_parallel,
                        )
                    _vf = np.asarray(_vf, dtype=float)
                    _majority = fp_mask & np.isfinite(_vf) & (_vf > 0.5)
                    aligned_ref = np.asarray(aligned_ref, dtype=float)
                    aligned_ref[_majority] = aligned_ref[_majority] / _vf[_majority]
                    fp_mask &= _majority
                    # The downstream weight map should carry partial
                    # coverage, not just the binary footprint.
                    _weight_fp = np.asarray(footprint, dtype=np.float32)
                    _vf_clip = np.clip(np.where(np.isfinite(_vf), _vf, 0.0), 0.0, 1.0)
                    # Pixels rejected as majority-invalid become NaN in
                    # aligned_ref; they must carry zero weight too.
                    _weight_fp = (_weight_fp * _vf_clip * fp_mask).astype(np.float32)
                except Exception as _ve:
                    self.logger.debug("Valid-fraction correction skipped: %s", _ve)
            else:
                _weight_fp = np.asarray(footprint, dtype=np.float32)
            n_footprint = int(np.sum(fp_mask))
            n_total = int(fp_mask.size)
            if n_footprint == 0:
                self.logger.warning(
                    "Reproject has zero footprint coverage (%d/%d pixels). "
                    "Template and science WCS do not overlap.",
                    n_footprint,
                    n_total,
                )
                return None
            if n_footprint < n_total * 0.5:
                self.logger.warning(
                    "Reproject footprint coverage is low: %d/%d pixels (%.1f%%). "
                    "Large unmasked borders may affect subtraction quality.",
                    n_footprint,
                    n_total,
                    100.0 * n_footprint / n_total,
                )

            aligned_ref = np.asarray(aligned_ref, dtype=float)
            aligned_ref[~fp_mask] = np.nan

            out_header = ref_header.copy()
            out_header = remove_wcs_from_header(out_header)
            from ..core.functions import copy_wcs_from_header

            copy_wcs_from_header(sci_header, out_header)
            base_ref = Path(reference_image).stem
            ext_ref = Path(reference_image).suffix
            aligned_reference_fpath = output_dir / f"{base_ref}{ext_ref}"
            from ..core.functions import safe_fits_write

            safe_fits_write(str(aligned_reference_fpath), aligned_ref, out_header)
            # The write may have overwritten the original template in place;
            # a sibling weight map still on the old grid must be refreshed.
            refresh_sibling_weight_map(
                str(aligned_reference_fpath),
                weight_data=_weight_fp,
                logger=self.logger,
            )
            self.logger.info(
                "Alignment via WCS reproject succeeded (method=%s, coverage=%.1f%%).",
                used_method,
                100.0 * n_footprint / n_total,
            )

            # Post-reproject alignment verification via centroid cross-match.
            # Reproject trusts both WCS blindly - independently plate-solved
            # images can disagree by several pixels.  Log the residual so
            # downstream stages know the alignment quality.
            reproject_metadata = {}
            try:
                from scipy.spatial import cKDTree

                _reproj_fwhm_est = max(
                    self._science_header_fwhm(science_image)
                    or (
                        float(self.input_yaml.get("fwhm", 3.0))
                        if hasattr(self, "input_yaml")
                        else 3.0
                    ),
                    2.5,
                )
                # Use the actual PSF FWHM for detection; keep the tolerance FWHM
                # capped at 4 px so the nearest-neighbor search stays tight.
                _verify_fwhm = _reproj_fwhm_est
                _match_tol_fwhm = min(_verify_fwhm, 4.0)

                _reproj_verify_dir = str(Path(output_dir) / "reproject_verify")
                with ThreadPoolExecutor(max_workers=2) as _pool:
                    _sci_fut = _pool.submit(
                        self.run_sextractor,
                        science_image,
                        output_dir=str(Path(_reproj_verify_dir) / "sci"),
                        for_alignment=True,
                        fwhm_pixels=_verify_fwhm,
                    )
                    _ref_fut = _pool.submit(
                        self.run_sextractor,
                        str(aligned_reference_fpath),
                        output_dir=str(Path(_reproj_verify_dir) / "ref"),
                        for_alignment=True,
                        fwhm_pixels=_verify_fwhm,
                    )
                    _sci_sex = _sci_fut.result()
                    _ref_sex = _ref_fut.result()
                _sci_cat_v = _sci_sex.get("catalog")
                _ref_cat_v = _ref_sex.get("catalog")

                # Filter verification catalogs to point-like sources only so galaxy
                # centroid scatter does not inflate the measured RMS/P95.
                _reproj_fwhm_ref = max(
                    float(_sci_sex.get("fwhm", _reproj_fwhm_est)),
                    float(_ref_sex.get("fwhm", _reproj_fwhm_est)),
                    2.5,
                )
                _sci_cat_v = self._filter_pointlike_sources(
                    _sci_cat_v, _reproj_fwhm_ref
                )
                _ref_cat_v = self._filter_pointlike_sources(
                    _ref_cat_v, _reproj_fwhm_ref
                )
                _n_sci_reproj = len(_sci_cat_v) if _sci_cat_v is not None else 0
                _n_ref_reproj = len(_ref_cat_v) if _ref_cat_v is not None else 0

                # Sparse-field retry with lower threshold
                if _n_sci_reproj < 5 or _n_ref_reproj < 5:
                    self.logger.info(
                        "Sparse field in reproject verify (%d sci / %d ref); "
                        "retrying SExtractor with DETECT_THRESH=0.5",
                        _n_sci_reproj,
                        _n_ref_reproj,
                    )
                    _SPARSE_REPROJ_OVERRIDE = {
                        "DETECT_THRESH": 0.5,
                        "ANALYSIS_THRESH": 0.3,
                        "DETECT_MINAREA": 1,
                        "BACK_SIZE": 16,
                    }
                    if _n_sci_reproj < 5:
                        _sci_sex = self.run_sextractor(
                            science_image,
                            output_dir=str(Path(_reproj_verify_dir) / "sci_sparse"),
                            for_alignment=True,
                            fwhm_pixels=_verify_fwhm,
                            config=_SPARSE_REPROJ_OVERRIDE,
                        )
                        _sci_cat_v = self._filter_pointlike_sources(
                            _sci_sex.get("catalog"), _reproj_fwhm_ref
                        )
                        _n_sci_reproj = len(_sci_cat_v) if _sci_cat_v is not None else 0
                    if _n_ref_reproj < 5:
                        _ref_sex = self.run_sextractor(
                            str(aligned_reference_fpath),
                            output_dir=str(Path(_reproj_verify_dir) / "ref_sparse"),
                            for_alignment=True,
                            fwhm_pixels=_verify_fwhm,
                            config=_SPARSE_REPROJ_OVERRIDE,
                        )
                        _ref_cat_v = self._filter_pointlike_sources(
                            _ref_sex.get("catalog"), _reproj_fwhm_ref
                        )
                        _n_ref_reproj = len(_ref_cat_v) if _ref_cat_v is not None else 0

                _reproj_min_det = 2 if min(_n_sci_reproj, _n_ref_reproj) < 5 else 3
                if (
                    _sci_cat_v is not None
                    and _ref_cat_v is not None
                    and _n_sci_reproj >= _reproj_min_det
                    and _n_ref_reproj >= _reproj_min_det
                ):
                    _x_col = (
                        "XWIN_IMAGE"
                        if "XWIN_IMAGE" in _sci_cat_v.colnames
                        else "X_IMAGE"
                    )
                    _y_col = (
                        "YWIN_IMAGE"
                        if "YWIN_IMAGE" in _sci_cat_v.colnames
                        else "Y_IMAGE"
                    )
                    # SExtractor uses 1-based pixel coordinates; convert to 0-based
                    _sci_xy = np.column_stack(
                        [
                            np.asarray(_sci_cat_v[_x_col], float) - 1.0,
                            np.asarray(_sci_cat_v[_y_col], float) - 1.0,
                        ]
                    )
                    _ref_xy = np.column_stack(
                        [
                            np.asarray(_ref_cat_v[_x_col], float) - 1.0,
                            np.asarray(_ref_cat_v[_y_col], float) - 1.0,
                        ]
                    )

                    # Mutual nearest neighbors only - rejects false matches
                    _tree_ref = cKDTree(_ref_xy)
                    _tree_sci = cKDTree(_sci_xy)
                    _d_sr, _i_sr = _tree_ref.query(_sci_xy, k=1)
                    _d_rs, _i_rs = _tree_sci.query(_ref_xy, k=1)
                    _idx_s = np.arange(len(_sci_xy), dtype=int)
                    _mutual = (_i_rs[_i_sr] == _idx_s) & np.isfinite(_d_sr)

                    # Adaptive match tolerance for sparse fields
                    _n_total_reproj = len(_sci_xy) + len(_ref_xy)
                    _reproj_match_tol = (
                        3.0 if _n_total_reproj < 10 else 2.0
                    ) * _match_tol_fwhm
                    _good = _mutual & (_d_sr < _reproj_match_tol)
                    _reproj_min_matches = 2 if _n_total_reproj < 10 else 3
                    if _good.sum() >= _reproj_min_matches:
                        _dx = _sci_xy[_good, 0] - _ref_xy[_i_sr[_good], 0]
                        _dy = _sci_xy[_good, 1] - _ref_xy[_i_sr[_good], 1]
                        _med_dx = float(np.median(_dx))
                        _med_dy = float(np.median(_dy))
                        _rms_dx = float(np.std(_dx))
                        _rms_dy = float(np.std(_dy))
                        _total = float(np.sqrt(_med_dx**2 + _med_dy**2))
                        _rms = float(np.sqrt(_rms_dx**2 + _rms_dy**2))
                        _n_match_reproj = int(_good.sum())
                        _indiv = np.sqrt(_dx**2 + _dy**2)
                        _max_reproj = float(np.max(_indiv))
                        _p95_reproj = float(np.percentile(_indiv, 95))

                        # --- Per-quadrant verification (matches SCAMP+SWarp path) ---
                        # Ensure ALL parts of the image are aligned, not just
                        # the field center.  A good global median can hide a
                        # systematic offset in one quadrant.
                        _reproj_matched_xy = _sci_xy[_good]
                        _reproj_quad_med_x = float(np.median(_reproj_matched_xy[:, 0]))
                        _reproj_quad_med_y = float(np.median(_reproj_matched_xy[:, 1]))
                        _reproj_quadrant_stats = {}
                        _reproj_quad_labels = [
                            (
                                "bottom_left",
                                _reproj_matched_xy[:, 0] <= _reproj_quad_med_x,
                                _reproj_matched_xy[:, 1] <= _reproj_quad_med_y,
                            ),
                            (
                                "bottom_right",
                                _reproj_matched_xy[:, 0] > _reproj_quad_med_x,
                                _reproj_matched_xy[:, 1] <= _reproj_quad_med_y,
                            ),
                            (
                                "top_left",
                                _reproj_matched_xy[:, 0] <= _reproj_quad_med_x,
                                _reproj_matched_xy[:, 1] > _reproj_quad_med_y,
                            ),
                            (
                                "top_right",
                                _reproj_matched_xy[:, 0] > _reproj_quad_med_x,
                                _reproj_matched_xy[:, 1] > _reproj_quad_med_y,
                            ),
                        ]
                        _reproj_worst_quad = 0.0
                        for _rql, _rqx, _rqy in _reproj_quad_labels:
                            _rqmask = _rqx & _rqy
                            _rqn = int(_rqmask.sum())
                            if _rqn >= 2:
                                _rq_dx = _dx[_rqmask]
                                _rq_dy = _dy[_rqmask]
                                _rq_med_off = float(
                                    np.sqrt(
                                        np.median(_rq_dx) ** 2 + np.median(_rq_dy) ** 2
                                    )
                                )
                                _reproj_quadrant_stats[_rql] = {
                                    "n": _rqn,
                                    "median_offset_px": _rq_med_off,
                                }
                                if _rq_med_off > _reproj_worst_quad:
                                    _reproj_worst_quad = _rq_med_off
                        if _reproj_quadrant_stats:
                            _rq_summary = ", ".join(
                                f"{_rql}: n={_rqd['n']} med={_rqd['median_offset_px']:.2f}px"
                                for _rql, _rqd in _reproj_quadrant_stats.items()
                            )
                            self.logger.info(
                                "Reproject per-quadrant: %s; worst=%.2f px",
                                _rq_summary,
                                _reproj_worst_quad,
                            )

                        self.logger.info(
                            stat_block(
                                "Post-reproject alignment:",
                                f"offset=({_med_dx:.3f}, {_med_dy:.3f}) px",
                                f"RMS=({_rms_dx:.3f}, {_rms_dy:.3f}) px "
                                f"total={_total:.3f} px rms={_rms:.3f} px",
                                f"P95={_p95_reproj:.3f} px ({_n_match_reproj} matches)",
                            )
                        )

                        _max_off = float(
                            quality_cfg.get("alignment_max_offset_px", 0.5)
                        )
                        _max_rms = float(quality_cfg.get("alignment_max_rms_px", 0.75))
                        _max_p95 = float(
                            quality_cfg.get(
                                "alignment_max_p95_px",
                                quality_cfg.get("alignment_max_p90_px", 1.5),
                            )
                        )
                        _reproj_min_n = int(
                            quality_cfg.get("alignment_min_sources_for_field_gate", 20)
                        )
                        # FWHM-adaptive thresholds for fallback gates; use the
                        # measured header FWHM (input_yaml["fwhm"] is still the
                        # config default at this stage).
                        _reproj_fwhm = self._science_header_fwhm(
                            science_image
                        ) or float(self.input_yaml.get("fwhm", 3.0))
                        _reproj_scale = max(0.5, min(3.0, _reproj_fwhm / 3.0))
                        _max_off *= _reproj_scale
                        _max_rms *= _reproj_scale
                        _max_p95 *= _reproj_scale
                        # Per-quadrant threshold (generous: 2x global, floored at 1.5px)
                        _reproj_worst_quad_limit = max(1.5, _max_off * 2.0)
                        _reproj_reject = (
                            _n_match_reproj >= _reproj_min_matches and _total > _max_off
                        ) or (
                            _n_match_reproj >= 8
                            and _reproj_worst_quad > _reproj_worst_quad_limit
                        )
                        if _n_match_reproj >= _reproj_min_n:
                            _reproj_reject = (
                                _reproj_reject
                                or _rms > _max_rms
                                or _p95_reproj > _max_p95
                            )
                        if _reproj_reject:
                            _reasons = []
                            if _total > _max_off:
                                _reasons.append(
                                    "offset=%.2f px (> %.2f px)" % (_total, _max_off)
                                )
                            if (
                                _n_match_reproj >= 8
                                and _reproj_worst_quad > _reproj_worst_quad_limit
                            ):
                                _reasons.append(
                                    "worst_quadrant=%.2f px (> %.2f px)"
                                    % (_reproj_worst_quad, _reproj_worst_quad_limit)
                                )
                            if _n_match_reproj >= _reproj_min_n:
                                if _rms > _max_rms:
                                    _reasons.append(
                                        "RMS=%.2f px (> %.2f px)" % (_rms, _max_rms)
                                    )
                                if _p95_reproj > _max_p95:
                                    _reasons.append(
                                        "P95=%.2f px (> %.2f px)"
                                        % (_p95_reproj, _max_p95)
                                    )
                            self.logger.warning(
                                "Reproject alignment rejected: %s (%d matches). "
                                "Falling through to next alignment method.",
                                "; ".join(_reasons) if _reasons else "unknown",
                                _n_match_reproj,
                            )
                            return {
                                "science_aligned": science_image,
                                "reference_aligned": str(aligned_reference_fpath),
                                "alignment_method": f"reproject/{used_method}",
                                "rejected": True,
                                "reject_rms": _rms,
                                "reject_p95": _p95_reproj,
                                "reject_offset": _total,
                                "reject_max": _max_reproj,
                                "reject_n_matched": _n_match_reproj,
                            }
                        else:
                            self.logger.info(
                                "Reproject alignment accepted: offset=%.2f px, "
                                "RMS=%.2f px, P95=%.2f px (%d matches).",
                                _total,
                                _rms,
                                _p95_reproj,
                                _n_match_reproj,
                            )
                            reproject_metadata = {
                                "offset_x": _med_dx,
                                "offset_y": _med_dy,
                                "rms_x": _rms_dx,
                                "rms_y": _rms_dy,
                                "n_matched": _n_match_reproj,
                                "p95_offset": _p95_reproj,
                                "worst_quadrant_offset": _reproj_worst_quad,
                            }
                            # Spatial coverage warning: clustered matched
                            # sources cannot validate the full field.  The
                            # reproject transform is WCS-derived (not fit to
                            # the cluster), so coverage limits the
                            # verification, not the solution itself.
                            try:
                                _v_hdr2 = fits.getheader(science_image)
                                _v_nx2 = float(_v_hdr2.get("NAXIS1") or 0.0)
                                _v_ny2 = float(_v_hdr2.get("NAXIS2") or 0.0)
                            except Exception:
                                _v_nx2 = _v_ny2 = 0.0
                            if (
                                _v_nx2 > 0
                                and _v_ny2 > 0
                                and len(_reproj_matched_xy) >= 2
                            ):
                                _rspan_x = (
                                    float(_reproj_matched_xy[:, 0].max())
                                    - float(_reproj_matched_xy[:, 0].min())
                                ) / _v_nx2
                                _rspan_y = (
                                    float(_reproj_matched_xy[:, 1].max())
                                    - float(_reproj_matched_xy[:, 1].min())
                                ) / _v_ny2
                                if _rspan_x < 0.25 or _rspan_y < 0.25:
                                    self.logger.warning(
                                        "Reproject verification: %d matched "
                                        "sources cover only %.0f%%x%.0f%% of "
                                        "the field - coverage-limited "
                                        "verification.",
                                        _n_match_reproj,
                                        100 * _rspan_x,
                                        100 * _rspan_y,
                                    )
                                    reproject_metadata["coverage_ok"] = False
                    else:
                        # Few pairs survive the tolerance cut - distinguish a
                        # genuinely sparse field from a coherent
                        # misregistration larger than the tolerance: mutual
                        # nearest neighbours sharing a common displacement are
                        # evidence the reprojected image is measurably wrong.
                        _n_mut_r = int(_mutual.sum())
                        if _n_mut_r >= 3:
                            _dx_all_r = _sci_xy[_mutual, 0] - _ref_xy[_i_sr[_mutual], 0]
                            _dy_all_r = _sci_xy[_mutual, 1] - _ref_xy[_i_sr[_mutual], 1]
                            _mdx_r = float(np.median(_dx_all_r))
                            _mdy_r = float(np.median(_dy_all_r))
                            _res_r = np.hypot(_dx_all_r - _mdx_r, _dy_all_r - _mdy_r)
                            _n_coh_r = int(np.sum(_res_r <= _reproj_match_tol))
                            _coh_min_r = max(3, int(np.ceil(0.6 * _n_mut_r)))
                            _med_off_r = float(np.hypot(_mdx_r, _mdy_r))
                            if (
                                _n_coh_r >= _coh_min_r
                                and _med_off_r > _reproj_match_tol
                            ):
                                self.logger.warning(
                                    "Reproject verification: %d mutual pairs "
                                    "share a coherent offset of %.2f px "
                                    "(> %.2f px tolerance) - misregistration "
                                    "detected; rejecting.",
                                    _n_coh_r,
                                    _med_off_r,
                                    _reproj_match_tol,
                                )
                                return {
                                    "science_aligned": science_image,
                                    "reference_aligned": str(aligned_reference_fpath),
                                    "alignment_method": f"reproject/{used_method}",
                                    "rejected": True,
                                    "reject_rms": float(
                                        np.hypot(np.std(_dx_all_r), np.std(_dy_all_r))
                                    ),
                                    "reject_p95": float("inf"),
                                    "reject_offset": _med_off_r,
                                    "reject_max": float(
                                        np.max(np.hypot(_dx_all_r, _dy_all_r))
                                    ),
                                    "reject_n_matched": _n_coh_r,
                                }
            except Exception as _ve:
                self.logger.debug(
                    "Post-reproject verification failed (non-fatal): %s", _ve
                )

            if not reproject_metadata:
                self.logger.warning(
                    "Reproject alignment could not be verified (insufficient sources); "
                    "accepting as best available fallback."
                )

            return {
                "science_aligned": science_image,
                "reference_aligned": str(aligned_reference_fpath),
                "alignment_method": f"reproject/{used_method}",
                **(reproject_metadata if reproject_metadata else {}),
            }
        except Exception as e:
            self.logger.warning("Reproject alignment failed: %s", e)
            return None

    def _compute_optimal_output_shape(
        self,
        sci_data: np.ndarray,
        sci_wcs,
        ref_data: np.ndarray,
        ref_wcs,
        pix_scale: float,
        target_ra: Optional[float] = None,
        target_dec: Optional[float] = None,
    ) -> Tuple[int, int, float, float]:
        """Compute optimal output shape as intersection of valid (non-NaN) regions.

        This reduces output size when images have different coverage or significant
        masked edges, avoiding computation on regions where only one image has data.

        Parameters
        ----------
        sci_data, ref_data : ndarray
            Image data arrays (may contain NaN for masked regions)
        sci_wcs, ref_wcs : WCS
            World coordinate systems for each image
        pix_scale : float
            Output pixel scale in arcsec/pixel
        target_ra, target_dec : float, optional
            Target position in degrees. If provided, the output shape is guaranteed
            to include this position (expanded if necessary, up to science image bounds).

        Returns
        -------
        (width, height, center_ra, center_dec) : tuple
            Optimal output dimensions in pixels and sky centre of the overlap
            region (degrees).  Callers should use center_ra/center_dec as the
            SWarp CENTER so the output grid lies within both images' footprints.
        """
        try:
            sci_valid = np.isfinite(sci_data)
            ref_valid = np.isfinite(ref_data)

            def _valid_bbox(valid_mask):
                rows = np.any(valid_mask, axis=1)
                cols = np.any(valid_mask, axis=0)
                if not np.any(rows) or not np.any(cols):
                    return None
                rmin, rmax = np.where(rows)[0][[0, -1]]
                cmin, cmax = np.where(cols)[0][[0, -1]]
                return (cmin, rmin, cmax, rmax)  # x1,y1,x2,y2 in pixel coords

            sci_bbox = _valid_bbox(sci_valid)
            ref_bbox = _valid_bbox(ref_valid)

            if sci_bbox is None or ref_bbox is None:
                # Fall back to science shape if no valid data found
                _scx = (sci_data.shape[1] - 1) / 2.0
                _scy = (sci_data.shape[0] - 1) / 2.0
                _fb_ra, _fb_dec = sci_wcs.all_pix2world([_scx], [_scy], 0)
                return (
                    sci_data.shape[1],
                    sci_data.shape[0],
                    float(_fb_ra[0]),
                    float(_fb_dec[0]),
                )

            # Convert bounding box corners to world coordinates.
            # _valid_bbox gives the first/last 0-based pixel indices that contain
            # valid data.  The actual footprint extends half a pixel beyond those
            # centers, so offset by +/-0.5 to get the outer corners.
            def _bbox_corners(bbox):
                x1, y1, x2, y2 = bbox
                return np.array(
                    [
                        [x1 - 0.5, y1 - 0.5],
                        [x2 + 0.5, y1 - 0.5],
                        [x2 + 0.5, y2 + 0.5],
                        [x1 - 0.5, y2 + 0.5],
                    ]
                )

            sci_corners = _bbox_corners(sci_bbox)
            ref_corners = _bbox_corners(ref_bbox)

            sci_world = sci_wcs.all_pix2world(sci_corners, 0)
            ref_world = ref_wcs.all_pix2world(ref_corners, 0)

            # Wrap RAs into a branch cut at the field centre - raw
            # min/max over corner RAs gives ra_min~0, ra_max~360 for a
            # field straddling RA=0, producing a ~360-degree "overlap".
            _ra_ref = float(
                np.median(np.concatenate([sci_world[:, 0], ref_world[:, 0]]))
            )

            def _unwrap_ra(ra):
                return (
                    (np.asarray(ra, float) - _ra_ref + 180.0) % 360.0 - 180.0 + _ra_ref
                )

            _sci_ra = _unwrap_ra(sci_world[:, 0])
            _ref_ra = _unwrap_ra(ref_world[:, 0])
            ra_min = max(np.min(_sci_ra), np.min(_ref_ra))
            ra_max = min(np.max(_sci_ra), np.max(_ref_ra))
            dec_min = max(np.min(sci_world[:, 1]), np.min(ref_world[:, 1]))
            dec_max = min(np.max(sci_world[:, 1]), np.max(ref_world[:, 1]))

            if ra_min >= ra_max or dec_min >= dec_max:
                self.logger.warning(
                    "No overlap in valid regions; using science image shape."
                )
                _scx = (sci_data.shape[1] - 1) / 2.0
                _scy = (sci_data.shape[0] - 1) / 2.0
                _fb_ra, _fb_dec = sci_wcs.all_pix2world([_scx], [_scy], 0)
                return (
                    sci_data.shape[1],
                    sci_data.shape[0],
                    float(_fb_ra[0]),
                    float(_fb_dec[0]),
                )

            # Convert overlap size to pixels at output pixel scale
            # cos(dec) factor for RA separation
            overlap_center_ra = (ra_min + ra_max) / 2
            overlap_center_dec = (dec_min + dec_max) / 2
            cos_dec = np.cos(np.radians(overlap_center_dec))
            ra_sep = (ra_max - ra_min) * cos_dec * 3600  # arcsec
            dec_sep = (dec_max - dec_min) * 3600  # arcsec

            width = int(ra_sep / pix_scale)
            height = int(dec_sep / pix_scale)

            width = max(width, 100)
            height = max(height, 100)

            # Grow the output if needed so the target stays inside the grid
            if target_ra is not None and target_dec is not None:
                # Output grid center is (width/2, height/2); pix_scale in arcsec/px
                cos_dec = np.cos(np.radians(target_dec))

                # overlap_center_ra is in the unwrapped frame; bring the
                # target into it before differencing.
                dra_arcsec = (
                    (_unwrap_ra(target_ra) - overlap_center_ra) * cos_dec * 3600
                )
                ddec_arcsec = (target_dec - overlap_center_dec) * 3600

                dx_pix = dra_arcsec / pix_scale
                dy_pix = ddec_arcsec / pix_scale

                half_w = width / 2
                half_h = height / 2

                if abs(dx_pix) >= half_w - 5:  # 5 pixel margin
                    new_half_w = abs(dx_pix) + 10  # Add margin
                    width = int(2 * new_half_w)
                    self.logger.debug(
                        "Expanded output width to include target: %d -> %d",
                        int(2 * half_w),
                        width,
                    )

                if abs(dy_pix) >= half_h - 5:  # 5 pixel margin
                    new_half_h = abs(dy_pix) + 10  # Add margin
                    height = int(2 * new_half_h)
                    self.logger.debug(
                        "Expanded output height to include target: %d -> %d",
                        int(2 * half_h),
                        height,
                    )

            # Cap at original science size (don't expand beyond input)
            # But ensure target is included even if it means using full science size
            width = min(width, sci_data.shape[1])
            height = min(height, sci_data.shape[0])

            # Final check: if target is provided, verify it's within the output bounds
            # If not, use full science image size to ensure target is included
            if target_ra is not None and target_dec is not None:
                sci_target_x, sci_target_y = sci_wcs.all_world2pix(
                    [target_ra], [target_dec], 0
                )
                sci_target_x, sci_target_y = (
                    float(sci_target_x[0]),
                    float(sci_target_y[0]),
                )

                margin = 50  # pixels
                if not (
                    margin <= sci_target_x < width - margin
                    and margin <= sci_target_y < height - margin
                ):
                    self.logger.warning(
                        "Target (%.1f, %.1f) is outside output bounds (%dx%d). Using full science image size (%dx%d) to ensure target is included.",
                        sci_target_x,
                        sci_target_y,
                        width,
                        height,
                        sci_data.shape[1],
                        sci_data.shape[0],
                    )
                    width = sci_data.shape[1]
                    height = sci_data.shape[0]

            return width, height, overlap_center_ra, overlap_center_dec

        except Exception as e:
            self.logger.warning(
                "Could not compute optimal output shape: %s. Using science shape.", e
            )
            _scx = (sci_data.shape[1] - 1) / 2.0
            _scy = (sci_data.shape[0] - 1) / 2.0
            try:
                _fb_ra, _fb_dec = sci_wcs.all_pix2world([_scx], [_scy], 0)
                return (
                    sci_data.shape[1],
                    sci_data.shape[0],
                    float(_fb_ra[0]),
                    float(_fb_dec[0]),
                )
            except Exception:
                return (
                    sci_data.shape[1],
                    sci_data.shape[0],
                    float(sci_wcs.wcs.crval[0]),
                    float(sci_wcs.wcs.crval[1]),
                )

    def _compute_relative_wcs_correction(
        self,
        sci_image_path: str,
        ref_image_path: str,
        sci_cat_path: str,
        ref_cat_path: str,
        output_head_path: str,
    ) -> Optional[dict]:
        """
        Compute a relative WCS correction from matched sources, preserving
        the reference's SIP distortion.

        Instead of SCAMP replacing the entire WCS (which loses high-order SIP
        when insufficient sources are available), this computes a constant
        CRVAL + CD matrix correction from matched source positions and writes
        a .head file with the full corrected WCS (including original SIP
        coefficients).

        The correction is computed by:
        1. Converting reference source pixels -> sky via reference WCS
        2. Converting sky -> science pixels via science WCS
        3. Measuring the residual (science_actual - science_predicted)
        4. Fitting an affine model to the residual field (dx, dy vs rx, ry)
        5. Converting the affine correction to WCS terms:
           - Constant part -> CRVAL shift
           - Linear part -> CD matrix adjustment
        6. Applying both corrections to the reference's original WCS header,
           preserving all SIP distortion coefficients.

        This is equivalent to SCAMP degree 1 (shift + rotation + scale) but
        preserves the reference's high-order SIP distortion, which SCAMP
        would replace entirely.
        """
        try:
            from ..pipeline.wcs import get_wcs as _get_wcs

            with fits.open(sci_cat_path) as hs, fits.open(ref_cat_path) as hr:
                sci_tab = Table(hs[2].data)
                ref_tab = Table(hr[2].data)

            if len(sci_tab) == 0 or len(ref_tab) == 0 or len(sci_tab) != len(ref_tab):
                self.logger.warning(
                    "Relative WCS correction: no matched sources available"
                )
                return None

            # Extract pixel positions (SExtractor is 1-indexed, WCS is 0-indexed)
            def _get_xy(tbl):
                xcol = "XWIN_IMAGE" if "XWIN_IMAGE" in tbl.colnames else "X_IMAGE"
                ycol = "YWIN_IMAGE" if "YWIN_IMAGE" in tbl.colnames else "Y_IMAGE"
                return (
                    np.asarray(tbl[xcol], float) - 1.0,
                    np.asarray(tbl[ycol], float) - 1.0,
                )

            sx, sy = _get_xy(sci_tab)
            rx, ry = _get_xy(ref_tab)

            with fits.open(sci_image_path, memmap=False) as h_sci:
                sci_wcs = _get_wcs(h_sci[0].header)
            with fits.open(ref_image_path, memmap=False) as h_ref:
                ref_wcs = _get_wcs(h_ref[0].header)
                ref_header = h_ref[0].header.copy()

            if sci_wcs is None or ref_wcs is None:
                self.logger.warning(
                    "Relative WCS correction: invalid WCS in science or reference"
                )
                return None

            # Compute pixel-space residuals:
            # ref pixel -> sky (via ref WCS) -> science pixel (via sci WCS)
            ra, dec = ref_wcs.all_pix2world(rx, ry, 0)
            x_pred, y_pred = sci_wcs.all_world2pix(ra, dec, 0)

            dx = sx - x_pred
            dy = sy - y_pred

            median_dx = float(np.median(dx))
            median_dy = float(np.median(dy))
            rms_before = float(np.sqrt(np.mean(dx**2 + dy**2)))
            n_sources = len(dx)

            self.logger.info(
                "Relative WCS correction: %d sources, "
                "median offset=(%.3f, %.3f) px, RMS=%.3f px",
                n_sources,
                median_dx,
                median_dy,
                rms_before,
            )

            # Fit affine model: dx = a0 + a1*rx + a2*ry, dy = b0 + b1*rx + b2*ry
            # This captures shift (a0, b0) + rotation/scale (a1, a2, b1, b2)
            # Linear matrix of each WCS.  ``wcs.cd`` is None for PC+CDELT
            # headers (very common), so fall back to diag(CDELT) @ PC.
            def _pix_matrix(_w):
                _m = getattr(_w.wcs, "cd", None)
                if _m is not None and np.asarray(_m).shape == (2, 2):
                    return np.asarray(_m, dtype=float)
                _pc = getattr(_w.wcs, "pc", None)
                _cdelt = getattr(_w.wcs, "cdelt", None)
                if (
                    _pc is not None
                    and _cdelt is not None
                    and np.asarray(_pc).shape == (2, 2)
                    and np.size(_cdelt) >= 2
                ):
                    return np.diag(np.asarray(_cdelt[:2])) @ np.asarray(_pc)
                return None

            cd_sci = _pix_matrix(sci_wcs)
            cd_ref = _pix_matrix(ref_wcs)
            crpix_ref = ref_wcs.wcs.crpix
            if cd_sci is None or cd_ref is None:
                self.logger.error(
                    "Relative WCS correction: cannot derive a linear CD/PC "
                    "matrix from one of the WCSes; skipping correction."
                )
                return None

            if n_sources >= 6:
                # >=6 sources allow the full affine fit (6 parameters)
                A_design = np.column_stack([np.ones(n_sources), rx, ry])
                dx_coeffs, _, _, _ = np.linalg.lstsq(A_design, dx, rcond=None)
                dy_coeffs, _, _, _ = np.linalg.lstsq(A_design, dy, rcond=None)

                a0, a1, a2 = dx_coeffs
                b0, b1, b2 = dy_coeffs

                self.logger.info(
                    "Affine fit: dx=%.4f + %.6f*rx + %.6f*ry, "
                    "dy=%.4f + %.6f*rx + %.6f*ry",
                    a0,
                    a1,
                    a2,
                    b0,
                    b1,
                    b2,
                )

                # Convert affine correction to WCS terms:
                # The residual in science pixel space is:
                #   delta_pix = [a0 + a1*rx + a2*ry, b0 + b1*rx + b2*ry]
                #
                # We want the corrected reference WCS to produce sky positions
                # that, when converted to science pixels, shift by delta_pix.
                #
                # sky_shift = CD_sci @ delta_pix  (in degrees)
                #
                # The sky shift has a constant part and a linear part:
                #   sky_shift = CD_sci @ [a0, b0] + CD_sci @ M @ [rx, ry]
                # where M = [[a1, a2], [b1, b2]]
                #
                # Constant part -> CRVAL shift
                # Linear part -> CD matrix correction:
                #   We want: CD_new @ x = CD_old @ x + CD_sci @ M @ x
                #   (where x = pix - CRPIX, and rx = x + CRPIX_x)
                #   But the linear part also has a constant contribution from
                #   M @ CRPIX, which we absorb into CRVAL.
                #
                # So:
                #   CD_new = CD_old + CD_sci @ M
                #   delta_CRVAL = CD_sci @ [a0, b0] + CD_sci @ M @ CRPIX

                M = np.array([[a1, a2], [b1, b2]])
                constant_pix = np.array([a0, b0])
                crpix_arr = np.array([crpix_ref[0], crpix_ref[1]])

                delta_cd = cd_sci @ M
                delta_crval = cd_sci @ constant_pix + cd_sci @ M @ crpix_arr

                corrected_header = ref_header.copy()
                corrected_header["CRVAL1"] = float(ref_header["CRVAL1"]) + float(
                    delta_crval[0]
                )
                corrected_header["CRVAL2"] = float(ref_header["CRVAL2"]) + float(
                    delta_crval[1]
                )

                cd_old = np.array(
                    [
                        [
                            float(ref_header.get("CD1_1", cd_ref[0, 0])),
                            float(ref_header.get("CD1_2", cd_ref[0, 1])),
                        ],
                        [
                            float(ref_header.get("CD2_1", cd_ref[1, 0])),
                            float(ref_header.get("CD2_2", cd_ref[1, 1])),
                        ],
                    ]
                )
                cd_new = cd_old + delta_cd
                corrected_header["CD1_1"] = float(cd_new[0, 0])
                corrected_header["CD1_2"] = float(cd_new[0, 1])
                corrected_header["CD2_1"] = float(cd_new[1, 0])
                corrected_header["CD2_2"] = float(cd_new[1, 1])

                self.logger.info(
                    'Affine WCS correction: dCRVAL=(%.6f, %.6f) deg (%.3f", %.3f"), '
                    "dCD=(%.2e, %.2e, %.2e, %.2e)",
                    delta_crval[0],
                    delta_crval[1],
                    delta_crval[0] * 3600.0,
                    delta_crval[1] * 3600.0,
                    delta_cd[0, 0],
                    delta_cd[0, 1],
                    delta_cd[1, 0],
                    delta_cd[1, 1],
                )

            else:
                # Too few sources for affine fit - use constant CRVAL shift only
                self.logger.info(
                    "Only %d sources - using constant CRVAL shift (no affine)",
                    n_sources,
                )
                delta_ra = float(cd_sci[0, 0] * median_dx + cd_sci[0, 1] * median_dy)
                delta_dec = float(cd_sci[1, 0] * median_dx + cd_sci[1, 1] * median_dy)

                corrected_header = ref_header.copy()
                corrected_header["CRVAL1"] = float(ref_header["CRVAL1"]) + delta_ra
                corrected_header["CRVAL2"] = float(ref_header["CRVAL2"]) + delta_dec

                self.logger.info(
                    'CRVAL correction: dRA=%.6f deg (%.3f"), dDec=%.6f deg (%.3f")',
                    delta_ra,
                    delta_ra * 3600.0,
                    delta_dec,
                    delta_dec * 3600.0,
                )

            # Verify correction: re-compute residuals with corrected WCS
            corrected_wcs = _get_wcs(corrected_header)
            if corrected_wcs is not None:
                ra_c, dec_c = corrected_wcs.all_pix2world(rx, ry, 0)
                x_pred_c, y_pred_c = sci_wcs.all_world2pix(ra_c, dec_c, 0)
                dx_c = sx - x_pred_c
                dy_c = sy - y_pred_c
                rms_after = float(np.sqrt(np.mean(dx_c**2 + dy_c**2)))
                median_after = float(
                    np.sqrt(np.median(dx_c) ** 2 + np.median(dy_c) ** 2)
                )
                self.logger.info(
                    "Relative WCS correction verified: median %.3f -> %.3f px, "
                    "RMS %.3f -> %.3f px",
                    float(np.sqrt(median_dx**2 + median_dy**2)),
                    median_after,
                    rms_before,
                    rms_after,
                )
                rms_before = rms_after  # Use post-correction RMS for quality gate

            # Write corrected header as .head file (WCS keys only)
            wcs_prefixes = (
                "CRPIX",
                "CRVAL",
                "CTYPE",
                "CD",
                "PC",
                "CDELT",
                "CROTA",
                "PV",
                "LONPOLE",
                "LATPOLE",
                "EQUINOX",
                "WCSNAME",
                "CUNIT",
                "WCSAXES",
                "PROJP",
                "LTV",
                "LTM",
                "RADECSYS",
                "RADESYS",
                "RADYSYS",
                "LONGPOLE",
                "TNX",
                "SIP_",
            )
            wcs_stems = ("A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_")

            head_header = fits.Header()
            for key in corrected_header:
                if key in ("NAXIS", "NAXIS1", "NAXIS2", "SIMPLE", "BITPIX", "EXTEND"):
                    continue
                is_wcs = any(key.startswith(p) for p in wcs_prefixes)
                if not is_wcs and "_" in key:
                    stem = key.split("_")[0] + "_"
                    is_wcs = stem in wcs_stems and key.startswith(stem.rstrip("_"))
                if is_wcs:
                    head_header[key] = corrected_header[key]

            # overwrite=True: this file lives in a persistent refine dir,
            # so retries (and rerun jobs reusing the directory) otherwise
            # fail at the write and silently skip the WCS correction.
            head_header.totextfile(output_head_path, overwrite=True)

            return {
                "method": "relative_wcs_correction",
                "median_offset_px": (median_dx, median_dy),
                "rms_px": rms_before,
                "n_sources": n_sources,
                "distortion": {
                    "astrometric_rms_arcsec": rms_before * abs(cd_sci[0, 0]) * 3600.0,
                    "n_matched_stars": n_sources,
                },
            }

        except Exception as e:
            self.logger.warning("Relative WCS correction failed: %s", e)
            import traceback

            self.logger.debug(traceback.format_exc())
            return None

    def _preserve_reference_sip_in_head(
        self,
        head_path: Path,
        ref_image_path: Path,
    ) -> None:
        """
        Ensure SCAMP .head has PV distortion keywords for SWarp.

        SWarp does NOT support SIP distortion - it only reads PV/TPV keywords.
        However, SCAMP already converts the reference's SIP distortion into PV
        keywords in its .head file.  SCAMP solves CD + PV jointly, producing a
        self-consistent WCS solution.

        Previous attempts to replace SCAMP's PV with sip_tpv-converted PV from
        the reference's original SIP broke this joint solution: SCAMP's CD was
        optimized for its own PV, not for the reference's SIP-derived PV.  Even
        when the CD matrices matched within 1%, the PV coefficients were
        incompatible, causing flux scaling mismatches and position offsets.

        The correct approach is to leave SCAMP's .head untouched - it already
        contains the PV keywords that SWarp needs.  SCAMP's degree may be lower
        than the reference's original SIP order, but a self-consistent low-degree
        PV is far better than an incompatible high-degree PV.
        """
        try:
            scamp_header = fits.Header.fromtextfile(str(head_path))

            pv_count = sum(
                1
                for k in scamp_header
                if str(k).startswith("PV") and len(str(k)) > 2 and str(k)[2:3].isdigit()
            )

            # Check reference SIP order for logging
            with fits.open(str(ref_image_path), memmap=False) as h_ref:
                ref_header = h_ref[0].header
                ref_a_order = int(ref_header.get("A_ORDER", 0))
                ref_b_order = int(ref_header.get("B_ORDER", 0))
                ref_sip_order = max(ref_a_order, ref_b_order)

            if pv_count > 0:
                self.logger.info(
                    "SCAMP .head has %d PV keywords (self-consistent CD+PV). "
                    "Reference original SIP order was %d. "
                    "Using SCAMP's PV solution as-is - SWarp will apply it correctly.",
                    pv_count,
                    ref_sip_order,
                )
            else:
                self.logger.info(
                    "SCAMP .head has no PV keywords (degree-0 solution). "
                    "Reference original SIP order was %d. "
                    "No distortion correction will be applied by SWarp.",
                    ref_sip_order,
                )

        except Exception as e:
            self.logger.warning(
                "Failed to inspect SCAMP .head for PV keywords (%s). "
                "Using SCAMP .head as-is.",
                e,
            )

    def _scamp_reproject_reference_to_science(
        self,
        ref_image_copy: Path,
        sci_image_path: str,
        output_dir: str,
        reproject_cfg: Optional[Dict] = None,
    ) -> Optional[Path]:
        """
        Apply SCAMP .head WCS correction to reference, then reproject onto
        the science image's exact WCS pixel grid.

        This replaces SWarp for common_grid alignment.  Unlike SWarp which
        creates a new TAN grid (different CRPIX, no rotation, scalar pixel
        scale), reproject maps directly from the SCAMP-corrected reference
        WCS to the science WCS - preserving rotation, CD matrix, non-square
        pixels, and SIP distortion exactly.

        Science image is never touched.  Only the reference is resampled.

        Parameters
        ----------
        ref_image_copy : Path
            Path to the reference image copy (with .head file next to it).
        sci_image_path : str
            Path to the science image (defines target WCS grid).
        output_dir : str
            Directory for the reprojected reference output.
        reproject_cfg : dict, optional
            Alignment config from input_yaml (reproject_method, interp_order, etc.).

        Returns
        -------
        Optional[Path]
            Path to reprojected reference, or None on failure.
        """
        if not HAS_REPROJECT:
            self.logger.warning(
                "reproject package not available; cannot use SCAMP+reproject path."
            )
            return None

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "reference_reprojected.fits"

        try:
            # --- Read science WCS (the target grid) ---
            with fits.open(sci_image_path, memmap=False) as h_sci:
                sci_header = h_sci[0].header
                sci_data = h_sci[0].data
                if sci_data is None or sci_data.size == 0:
                    self.logger.error("Science image has no data for reproject target.")
                    return None
                sci_shape = sci_data.shape
                sci_wcs = get_wcs(sci_header)
                if sci_wcs is None:
                    self.logger.error(
                        "Science image has no valid WCS for reproject target."
                    )
                    return None

            # --- Read reference data and header ---
            with fits.open(str(ref_image_copy), memmap=False) as h_ref:
                ref_data = np.asarray(h_ref[0].data, dtype=float)
                ref_header = h_ref[0].header.copy()

            if ref_data is None or ref_data.size == 0:
                self.logger.error("Reference image has no data for reproject.")
                return None

            # --- Pre-mask NaN pixels in reference data ---
            # reproject_adaptive/interp treat NaN as 0, which creates artifacts.
            # Replace NaNs with 0 and track the mask via footprint afterwards.
            n_nan_ref = int(np.sum(~np.isfinite(ref_data)))
            if n_nan_ref > 0:
                self.logger.info(
                    "Reference has %d NaN pixels (%.2f%%) - replacing with 0 before reprojection.",
                    n_nan_ref,
                    100.0 * n_nan_ref / ref_data.size,
                )
                ref_data = np.where(np.isfinite(ref_data), ref_data, 0.0)

            # --- Log WCS diagnostics for both images ---
            try:
                sci_ps = (
                    np.sqrt(
                        abs(
                            sci_wcs.wcs.cd[0, 0] * sci_wcs.wcs.cd[1, 1]
                            - sci_wcs.wcs.cd[0, 1] * sci_wcs.wcs.cd[1, 0]
                        )
                    )
                    * 3600.0
                )
                sci_rot = np.degrees(
                    np.arctan2(sci_wcs.wcs.cd[0, 1], sci_wcs.wcs.cd[0, 0])
                )
                self.logger.info(
                    "Reproject diagnostics - science: shape=%s, pixscale=%.3f arcsec/px, "
                    "rotation=%.2f deg, CRPIX=(%.1f, %.1f)",
                    sci_shape,
                    sci_ps,
                    sci_rot,
                    sci_wcs.wcs.crpix[0],
                    sci_wcs.wcs.crpix[1],
                )
            except Exception:
                pass

            # --- Apply SCAMP .head to reference header (in memory) ---
            head_file = Path(ref_image_copy).with_suffix(".head")
            if head_file.exists():
                self.logger.info("Applying SCAMP .head WCS to reference for reproject")
                try:
                    from ..pipeline.wcs import _normalize_projection_codes

                    scamp_header = fits.Header.fromtextfile(str(head_file))
                    scamp_header = _normalize_projection_codes(
                        scamp_header, inplace=False
                    )

                    # Remove old WCS from reference header, then copy SCAMP WCS in
                    ref_header = remove_wcs_from_header(ref_header)
                    _wcs_prefixes = (
                        "CRPIX",
                        "CRVAL",
                        "CTYPE",
                        "CD",
                        "PC",
                        "CDELT",
                        "CROTA",
                        "PV",
                        "LONPOLE",
                        "LATPOLE",
                        "EQUINOX",
                        "WCSNAME",
                        "CUNIT",
                        "WCSAXES",
                        "PROJP",
                        "LTV",
                        "LTM",
                        "RADECSYS",
                        "RADESYS",
                        "RADYSYS",
                        "LONGPOLE",
                        "TNX",
                        "SIP_",
                    )
                    _wcs_stems = ("A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_")
                    for key in scamp_header:
                        if key in ("NAXIS", "NAXIS1", "NAXIS2"):
                            continue
                        is_wcs = any(key.startswith(p) for p in _wcs_prefixes)
                        if not is_wcs and "_" in key:
                            stem = key.split("_")[0] + "_"
                            is_wcs = stem in _wcs_stems and key.startswith(
                                stem.rstrip("_")
                            )
                        if is_wcs:
                            ref_header[key] = scamp_header[key]
                except Exception as e:
                    self.logger.warning(
                        "Failed to apply SCAMP .head to reference header (%s). "
                        "Reproject will use reference's original WCS.",
                        e,
                    )
            else:
                self.logger.warning(
                    "No SCAMP .head found at %s; reproject will use reference's original WCS.",
                    head_file,
                )

            ref_wcs_corrected = get_wcs(ref_header)
            if ref_wcs_corrected is None:
                self.logger.error(
                    "Could not build WCS from SCAMP-corrected reference header."
                )
                return None

            # --- Log reference WCS diagnostics ---
            try:
                ref_ps = (
                    np.sqrt(
                        abs(
                            ref_wcs_corrected.wcs.cd[0, 0]
                            * ref_wcs_corrected.wcs.cd[1, 1]
                            - ref_wcs_corrected.wcs.cd[0, 1]
                            * ref_wcs_corrected.wcs.cd[1, 0]
                        )
                    )
                    * 3600.0
                )
                ref_rot = np.degrees(
                    np.arctan2(
                        ref_wcs_corrected.wcs.cd[0, 1], ref_wcs_corrected.wcs.cd[0, 0]
                    )
                )
                self.logger.info(
                    "Reproject diagnostics - reference: shape=%s, pixscale=%.3f arcsec/px, "
                    "rotation=%.2f deg, CRPIX=(%.1f, %.1f)",
                    ref_data.shape,
                    ref_ps,
                    ref_rot,
                    ref_wcs_corrected.wcs.crpix[0],
                    ref_wcs_corrected.wcs.crpix[1],
                )
                ps_ratio = ref_ps / sci_ps if sci_ps > 0 else 0.0
                rot_diff = abs(ref_rot - sci_rot)
                if rot_diff > 180:
                    rot_diff = 360 - rot_diff
                self.logger.info(
                    "Reproject diagnostics - pixel scale ratio=%.3f, rotation difference=%.2f deg",
                    ps_ratio,
                    rot_diff,
                )
            except Exception:
                pass

            # --- Read reproject config ---
            cfg = reproject_cfg or {}
            req_method = str(cfg.get("reproject_method", "adaptive")).lower().strip()
            interp_order = (
                str(cfg.get("reproject_interp_order", "bicubic")).lower().strip()
            )
            use_parallel = bool(cfg.get("reproject_parallel", False))
            roundtrip = bool(cfg.get("reproject_roundtrip_coords", True))
            conserve_flux = bool(cfg.get("reproject_adaptive_conserve_flux", False))
            center_jacobian = bool(cfg.get("reproject_adaptive_center_jacobian", False))

            # --- Auto-enable center_jacobian for large rotation differences ---
            # The default Jacobian approximation (center_jacobian=False) is
            # inaccurate when the rotation between input and output is large
            # (>30 deg), causing sub-pixel misregistration that varies across
            # the field.  This is especially problematic for ~180 deg flips.
            try:
                if not center_jacobian and rot_diff > 30.0:
                    center_jacobian = True
                    self.logger.info(
                        "Large rotation (%.1f deg) - enabling center_jacobian for "
                        "more accurate reproject_adaptive resampling.",
                        rot_diff,
                    )
            except Exception:
                pass

            # --- Warn about TPV/SIP projection mismatch ---
            try:
                sci_ctype1 = str(sci_wcs.wcs.ctype[0]).upper()
                ref_ctype1 = str(ref_wcs_corrected.wcs.ctype[0]).upper()
                if "SIP" in sci_ctype1 and "TPV" in ref_ctype1:
                    self.logger.warning(
                        "Projection mismatch: science uses SIP distortion but SCAMP "
                        "produced TPV for reference. Reproject will convert between "
                        "models - residual distortion errors of ~0.5 px are possible."
                    )
            except Exception:
                pass

            _interp_map = {
                "nearest": "nearest-neighbor",
                "nearest-neighbor": "nearest-neighbor",
                "nn": "nearest-neighbor",
                "bilinear": "bilinear",
                "linear": "bilinear",
                "1": "bilinear",
                "biquadratic": "biquadratic",
                "2": "biquadratic",
                "bicubic": "bicubic",
                "cubic": "bicubic",
                "3": "bicubic",
            }
            interp_order_norm = _interp_map.get(interp_order, "bilinear")

            # --- Auto-downgrade interpolation for undersampled images ---
            # Bicubic/biquadratic introduce ringing artifacts when the PSF is
            # undersampled (FWHM < 2.5 px).  Bilinear is safer in that regime.
            iy = getattr(self, "input_yaml", None) or {}
            # input_yaml["fwhm"] is still the config default during alignment;
            # the measured FWHM lives on the science header.
            _fwhm = self._science_header_fwhm(sci_image_path) or (
                float(iy.get("fwhm", 0.0)) if isinstance(iy, dict) else 0.0
            )
            if (
                _fwhm > 0
                and _fwhm < 2.5
                and interp_order_norm in ("bicubic", "biquadratic")
            ):
                self.logger.info(
                    "Undersampled image (FWHM=%.2f px < 2.5) - downgrading %s to bilinear "
                    "to avoid ringing artifacts.",
                    _fwhm,
                    interp_order_norm,
                )
                interp_order_norm = "bilinear"

            # --- Run reproject: reference -> science grid ---
            # exact is most geometrically accurate (exact pixel-area resampling);
            # adaptive is faster fallback; interp is last resort.
            all_methods = ("exact", "adaptive", "interp")
            if req_method in all_methods:
                fallbacks = [req_method] + [m for m in all_methods if m != req_method]
            else:
                fallbacks = ["exact", "adaptive", "interp"]

            aligned_ref = None
            footprint = None
            used_method = None
            last_exc = None

            for m in fallbacks:
                try:
                    if m == "adaptive":
                        if reproject_adaptive is None:
                            continue
                        aligned_ref, footprint = reproject_adaptive(
                            (ref_data, ref_wcs_corrected),
                            sci_wcs,
                            shape_out=sci_shape,
                            roundtrip_coords=roundtrip,
                            parallel=use_parallel,
                            conserve_flux=conserve_flux,
                            center_jacobian=center_jacobian,
                            **(
                                {"despike_jacobian": True}
                                if "despike_jacobian" in _ADAPTIVE_PARAMS
                                else {}
                            ),
                        )
                    elif m == "interp":
                        aligned_ref, footprint = reproject_interp(
                            (ref_data, ref_wcs_corrected),
                            sci_wcs,
                            shape_out=sci_shape,
                            order=interp_order_norm,
                            roundtrip_coords=roundtrip,
                        )
                    else:  # exact
                        try:
                            from reproject import reproject_exact
                        except ImportError:
                            continue
                        aligned_ref, footprint = reproject_exact(
                            (ref_data, ref_wcs_corrected),
                            sci_wcs,
                            shape_out=sci_shape,
                            parallel=use_parallel,
                        )
                    used_method = m
                    break
                except Exception as _e:
                    last_exc = _e
                    self.logger.debug("Reproject (%s) failed: %s", m, _e)

            if used_method is None or aligned_ref is None or footprint is None:
                self.logger.warning(
                    "All reproject methods failed for reference: %s", last_exc
                )
                return None

            # --- Post-process: mask non-footprint pixels, write output ---
            aligned_ref = np.asarray(aligned_ref, dtype=float)
            fp_mask = footprint.astype(bool)
            n_footprint = int(np.sum(fp_mask))
            n_total = int(fp_mask.size)
            if n_footprint == 0:
                self.logger.warning(
                    "Reproject footprint has zero coverage - WCS mismatch."
                )
                return None
            if n_footprint < n_total * 0.5:
                self.logger.warning(
                    "Reproject footprint coverage low: %d/%d pixels (%.1f%%).",
                    n_footprint,
                    n_total,
                    100.0 * n_footprint / n_total,
                )
            aligned_ref[~fp_mask] = np.nan

            # Build output header: science WCS keywords copied into ref header
            from ..core.functions import copy_wcs_from_header, safe_fits_write

            out_header = ref_header.copy()
            out_header = remove_wcs_from_header(out_header)
            copy_wcs_from_header(sci_header, out_header)
            out_header["NAXIS1"] = sci_shape[1]
            out_header["NAXIS2"] = sci_shape[0]
            out_header["REPROJ"] = (
                True,
                "Reprojected to science grid via SCAMP+reproject",
            )

            safe_fits_write(str(output_path), aligned_ref, out_header)

            self.logger.info(
                "SCAMP+reproject succeeded (method=%s, coverage=%.1f%%): %s",
                used_method,
                100.0 * n_footprint / n_total,
                output_path,
            )
            return output_path

        except Exception as e:
            self.logger.warning("SCAMP+reproject failed: %s", e)
            return None

    def _reproject_to_match(
        self, source_image: str, target_image: str, output_path: str
    ) -> Path:
        """
        Reproject source image to match target image's WCS grid.

        Uses reproject_interp with the configured interpolation order from
        input_yaml (alignment.reproject_interp_order, default bicubic).

        Parameters
        ----------
        source_image : str
            Path to image to reproject (reference)
        target_image : str
            Path to image defining the target WCS grid (science)
        output_path : str
            Path for output reprojected image

        Returns
        -------
        Path
            Path to reprojected output image
        """
        from astropy.io import fits
        from astropy.wcs import WCS
        from reproject import reproject_exact, reproject_adaptive, reproject_interp

        iy = getattr(self, "input_yaml", None) or {}
        align_cfg = iy.get("alignment", {}) if isinstance(iy, dict) else {}
        interp_order = (
            str(align_cfg.get("reproject_interp_order", "bicubic")).lower().strip()
        )
        _interp_map = {
            "nearest": "nearest-neighbor",
            "nearest-neighbor": "nearest-neighbor",
            "nn": "nearest-neighbor",
            "bilinear": "bilinear",
            "linear": "bilinear",
            "1": "bilinear",
            "biquadratic": "biquadratic",
            "2": "biquadratic",
            "bicubic": "bicubic",
            "cubic": "bicubic",
            "3": "bicubic",
        }
        interp_order_norm = _interp_map.get(interp_order, "bilinear")
        use_parallel = bool(align_cfg.get("reproject_parallel", True))

        from ..pipeline.wcs import get_wcs as _get_wcs_for_reproj

        with fits.open(target_image) as target_hdul:
            target_wcs = _get_wcs_for_reproj(target_hdul[0].header)
            if target_wcs is None:
                self.logger.error(
                    "_reproject_to_match: get_wcs failed for target image"
                )
                return None
            target_shape = target_hdul[0].data.shape

        with fits.open(source_image) as source_hdul:
            source_data = source_hdul[0].data
            source_header = source_hdul[0].header.copy()
            source_wcs = _get_wcs_for_reproj(source_header)
            if source_wcs is None:
                self.logger.error(
                    "_reproject_to_match: get_wcs failed for source image"
                )
                return None

        # Reproject source onto target grid - exact-first for best accuracy
        reprojected_data = None
        footprint = None
        for m in ("exact", "adaptive", "interp"):
            try:
                if m == "exact":
                    reprojected_data, footprint = reproject_exact(
                        (source_data, source_wcs),
                        target_wcs,
                        shape_out=target_shape,
                        parallel=use_parallel,
                    )
                elif m == "adaptive":
                    if reproject_adaptive is None:
                        continue
                    reprojected_data, footprint = reproject_adaptive(
                        (source_data, source_wcs),
                        target_wcs,
                        shape_out=target_shape,
                        roundtrip_coords=True,
                        parallel=use_parallel,
                        **(
                            {"despike_jacobian": True}
                            if "despike_jacobian" in _ADAPTIVE_PARAMS
                            else {}
                        ),
                    )
                else:
                    reprojected_data, footprint = reproject_interp(
                        (source_data, source_wcs),
                        target_wcs,
                        shape_out=target_shape,
                        order=interp_order_norm,
                    )
                break
            except Exception as _e:
                self.logger.debug("_reproject_to_match (%s) failed: %s", m, _e)

        if reprojected_data is None:
            self.logger.error("_reproject_to_match: all reproject methods failed")
            return None

        from ..core.functions import update_header_from_wcs

        output_header = source_header.copy()
        update_header_from_wcs(output_header, target_wcs)
        output_header["REPROJ"] = (True, "Reprojected to match science grid")

        fits.PrimaryHDU(data=reprojected_data, header=output_header).writeto(
            output_path, overwrite=True
        )

        self.logger.debug("Reprojected %s -> %s", source_image, output_path)
        return Path(output_path)

    def _align_fallback_reproject_then_astroalign(
        self,
        science_image: str,
        reference_image: str,
        output_dir,
    ) -> Dict:
        """Try reproject first; if it fails or is unavailable, fall back to AstroAlign."""
        # BUG 115: Backup reference_image before calling reproject - reproject
        # writes to output_dir/{base_ref}.{ext} which can be the same path as
        # reference_image.  Without backup, AstroAlign reads reproject's output.
        # The backups live in a subdirectory: reproject names its output after
        # the input filename, so a backup inside output_dir would be overwritten
        # by the aligned product and reference_aligned would dangle once the
        # backups are removed.
        _output_dir = (
            Path(output_dir) if output_dir is not None else Path(science_image).parent
        )
        _backup_dir = _output_dir / "._align_backup"
        _ref_backup = _backup_dir / f"._ref_backup_{Path(reference_image).name}"
        _sci_backup = _backup_dir / f"._sci_backup_{Path(science_image).name}"
        try:
            _backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(reference_image, str(_ref_backup))
            shutil.copy2(science_image, str(_sci_backup))
        except Exception:
            _ref_backup = None
            _sci_backup = None
        try:
            result = self.align_with_reproject(
                str(_sci_backup) if _sci_backup else science_image,
                str(_ref_backup) if _ref_backup else reference_image,
                output_dir=output_dir,
            )
        finally:
            # Restore originals so AstroAlign gets the original template
            if _ref_backup and os.path.exists(_ref_backup):
                try:
                    shutil.copy2(str(_ref_backup), reference_image)
                except Exception:
                    pass
            if _sci_backup and os.path.exists(_sci_backup):
                try:
                    shutil.copy2(str(_sci_backup), science_image)
                except Exception:
                    pass
        if (
            result is not None
            and not result.get("rejected")
            and result.get("reference_aligned")
        ):
            _res_ref = result.get("reference_aligned")
            # Move the aligned product onto the conventional in-place path so
            # the returned path is stable and backup cleanup cannot invalidate
            # it (reproject named it after the backup filename).
            try:
                if _res_ref and os.path.abspath(str(_res_ref)) != os.path.abspath(
                    str(reference_image)
                ):
                    shutil.copy2(str(_res_ref), str(reference_image))
                    invalidate_fits_cache(str(reference_image))
                    result["reference_aligned"] = str(reference_image)
            except Exception:
                pass
            for _tmp in [_ref_backup, _sci_backup, _res_ref]:
                try:
                    if (
                        _tmp
                        and os.path.exists(_tmp)
                        and os.path.abspath(str(_tmp))
                        != os.path.abspath(str(result.get("reference_aligned")))
                    ):
                        os.remove(_tmp)
                except OSError:
                    pass
            shutil.rmtree(str(_backup_dir), ignore_errors=True)
            # Reproject does not modify the science image; fix the returned
            # path to point at the original science_image, not the backup
            # (which has just been deleted).
            result["science_aligned"] = science_image
            return result
        self.logger.warning("Reproject failed. Falling back to AstroAlign.")
        # Use backups for AstroAlign so it reads the original template
        aa_result = self.align_with_astroalign(
            str(_sci_backup) if _sci_backup else science_image,
            str(_ref_backup) if _ref_backup else reference_image,
            output_dir,
        )
        if (
            aa_result is not None
            and not aa_result.get("rejected")
            and aa_result.get("science_aligned")
        ):
            # AstroAlign names its aligned product after the backup filename;
            # move it to the conventional in-place path before cleanup.
            _res_ref = aa_result.get("reference_aligned")
            try:
                if (
                    _res_ref
                    and os.path.isfile(_res_ref)
                    and os.path.abspath(str(_res_ref))
                    != os.path.abspath(str(reference_image))
                ):
                    shutil.copy2(str(_res_ref), str(reference_image))
                    invalidate_fits_cache(str(reference_image))
                aa_result["reference_aligned"] = str(reference_image)
            except Exception:
                pass
            for _tmp in [_ref_backup, _sci_backup, _res_ref]:
                try:
                    if (
                        _tmp
                        and os.path.exists(_tmp)
                        and os.path.abspath(str(_tmp))
                        != os.path.abspath(str(aa_result.get("reference_aligned")))
                    ):
                        os.remove(_tmp)
                except OSError:
                    pass
            shutil.rmtree(str(_backup_dir), ignore_errors=True)
            aa_result["science_aligned"] = science_image
            return aa_result
        for _tmp in [_ref_backup, _sci_backup]:
            try:
                if _tmp and os.path.exists(_tmp):
                    os.remove(_tmp)
            except OSError:
                pass
        shutil.rmtree(str(_backup_dir), ignore_errors=True)
        return None

    # ------------------------------ AstroAlign path ------------------------------

    def align_with_astroalign(
        self,
        science_image: str,
        reference_image: str,
        output_dir: Optional[str] = None,
    ) -> Dict:
        """
        Align the reference image onto the science image pixel grid using AstroAlign.
        Uses SExtractor catalogs and a 1<->1 filter to build control points, prioritizing extended sources.
        """
        try:
            output_dir = (
                Path(output_dir)
                if output_dir is not None
                else Path(science_image).parent
            )
            # Make aligned directories unique per science image to prevent crosstalk
            # when multiple images are processed in the same output directory
            science_base_name = Path(science_image).stem
            science_aligned_dir = output_dir / f"aligned_sci_{science_base_name}"
            reference_aligned_dir = output_dir / f"aligned_ref_{science_base_name}"

            if science_aligned_dir.exists():
                shutil.rmtree(science_aligned_dir)
            if reference_aligned_dir.exists():
                shutil.rmtree(reference_aligned_dir)

            science_aligned_dir.mkdir(parents=True, exist_ok=True)
            reference_aligned_dir.mkdir(parents=True, exist_ok=True)

            sci_image_copy = science_aligned_dir / "science_image.fits"
            ref_image_copy = reference_aligned_dir / "reference_image.fits"
            shutil.copy2(science_image, sci_image_copy)
            shutil.copy2(reference_image, ref_image_copy)
            sci_wcs, sci_pix_scale, sci_head = self._extract_wcs_and_scale(
                sci_image_copy
            )
            ref_wcs, ref_pix_scale, ref_head = self._extract_wcs_and_scale(
                ref_image_copy
            )

            def _clean_image_data(fits_path):
                with fits.open(fits_path, mode="update") as hdul:
                    data = hdul[0].data
                    if not isinstance(data, np.ndarray):
                        data = np.array(data)
                    # Preserve NaNs (chip gaps) instead of replacing with sentinel
                    data[~np.isfinite(data)] = np.nan
                    hdul[0].data = data
                    hdul.flush()

            iy = getattr(self, "input_yaml", None) or {}
            ts = iy.get("template_subtraction", {}) if isinstance(iy, dict) else {}
            templates_cfg = iy.get("templates", {}) if isinstance(iy, dict) else {}
            sextractor_crowded = ts.get(
                "sextractor_crowded", templates_cfg.get("crowded_field", False)
            )

            def _extract_sources(
                fits_path, output_dir, aperture_radius, weight_path=None
            ):
                return self.run_sextractor(
                    str(fits_path),
                    output_dir=str(output_dir),
                    aperture_radius=aperture_radius,
                    weight_path=weight_path,
                    crowded=sextractor_crowded,
                    for_alignment=True,
                )

            sci_aperture_radius = sci_head.get("APER", 7)
            ref_aperture_radius = ref_head.get("APER", 7)
            sci_w = self._guess_map_weight_path(str(science_image))
            ref_w = self._guess_map_weight_path(str(reference_image))
            if sci_w:
                self.logger.info(
                    "AstroAlign SExtractor: using science MAP_WEIGHT %s", sci_w
                )
            if ref_w:
                self.logger.info(
                    "AstroAlign SExtractor: using reference MAP_WEIGHT %s", ref_w
                )

            self.logger.info(
                f"Extracting sources from science/reference images "
                f"(sci aperture={sci_aperture_radius:.1f} px, ref aperture={ref_aperture_radius:.1f} px)"
            )

            with ThreadPoolExecutor(max_workers=2) as _pool:
                _sci_fut = _pool.submit(
                    _extract_sources,
                    sci_image_copy,
                    science_aligned_dir,
                    sci_aperture_radius,
                    sci_w,
                )
                _ref_fut = _pool.submit(
                    _extract_sources,
                    ref_image_copy,
                    reference_aligned_dir,
                    ref_aperture_radius,
                    ref_w,
                )
                sci_sex = _sci_fut.result()
                ref_sex = _ref_fut.result()
            fwhm_sci_pix = float(sci_sex.get("fwhm", 2.5))
            fwhm_ref_pix = float(ref_sex.get("fwhm", 2.5))
            fwhm_sci_arcsec = fwhm_sci_pix * sci_pix_scale
            fwhm_ref_arcsec = fwhm_ref_pix * ref_pix_scale
            crossid_radius = max(2.0 * max(fwhm_sci_arcsec, fwhm_ref_arcsec), 3.0)

            # ---- Filter science catalog to only sources with reference counterparts ----
            # Removes ghost/stacking artifacts from badly stacked science images
            # before AstroAlign control point matching.
            _aa_filter_radius = max(
                3.0 * max(fwhm_sci_arcsec, fwhm_ref_arcsec),
                10.0,
            )
            self._filter_sci_to_ref_counterparts(
                sci_cat_path=sci_sex["catalog_path"],
                ref_cat_path=ref_sex["catalog_path"],
                match_radius_arcsec=_aa_filter_radius,
            )

            def _load_matched_catalogs(sci_cat_path, ref_cat_path):
                with fits.open(sci_cat_path) as hs, fits.open(ref_cat_path) as hr:
                    sci_tab = Table(hs[2].data)
                    ref_tab = Table(hr[2].data)
                if (
                    len(sci_tab) == 0
                    or len(ref_tab) == 0
                    or len(sci_tab) != len(ref_tab)
                ):
                    raise ValueError(
                        "No 1:1 matched sources after filter_matched_sources"
                    )
                return sci_tab, ref_tab

            _num_matched, _ = self.filter_matched_sources(
                sci_cat_path=sci_sex["catalog_path"],
                ref_cat_path=ref_sex["catalog_path"],
                match_radius_arcsec=crossid_radius,
                sci_image_path=str(sci_image_copy),
                ref_image_path=str(ref_image_copy),
            )
            try:
                from ..core.plotting_utils import get_plot_ext

                self.plot_matched_sources_side_by_side(
                    sci_image_path=str(sci_image_copy),
                    ref_image_path=str(ref_image_copy),
                    sci_cat_path=sci_sex["catalog_path"],
                    ref_cat_path=ref_sex["catalog_path"],
                    output_plot_path=science_aligned_dir
                    / f"Matched_Sources_{Path(sci_image_copy).stem}{get_plot_ext(self.input_yaml)}",
                    label_fontsize=10,
                    circle_radius_sci=fwhm_sci_pix,
                    circle_radius_ref=fwhm_ref_pix,
                )
            except Exception as _plot_exc:
                self.logger.debug(
                    "Matched-sources plot failed (non-fatal): %s", _plot_exc
                )
            sci_tab, ref_tab = _load_matched_catalogs(
                sci_sex["catalog_path"], ref_sex["catalog_path"]
            )

            def _extract_xy_snr(tbl):
                xcol = "XWIN_IMAGE" if "XWIN_IMAGE" in tbl.colnames else "X_IMAGE"
                ycol = "YWIN_IMAGE" if "YWIN_IMAGE" in tbl.colnames else "Y_IMAGE"
                snrcol = "SNR_WIN" if "SNR_WIN" in tbl.colnames else None
                x = np.asarray(tbl[xcol], float) - 1.0
                y = np.asarray(tbl[ycol], float) - 1.0
                if snrcol:
                    snr = np.asarray(tbl[snrcol], float)
                else:
                    snr = np.asarray(
                        (
                            tbl["FLUX_WIN"]
                            if "FLUX_WIN" in tbl.colnames
                            else tbl["FLUX_AUTO"]
                        ),
                        float,
                    )
                return x, y, snr

            sx, sy, ssnr = _extract_xy_snr(sci_tab)
            rx, ry, rsnr = _extract_xy_snr(ref_tab)
            joint = np.minimum(ssnr, rsnr)
            order = np.argsort(joint)[::-1]
            # AstroAlign and aafitrans expect (x, y) control-point ordering.
            pts_sci = np.vstack([sx[order], sy[order]]).T
            pts_ref = np.vstack([rx[order], ry[order]]).T

            def _load_and_clean_image(fits_path):
                with fits.open(fits_path) as hdul:
                    img = np.asarray(hdul[0].data, dtype=np.float32)
                finite = np.isfinite(img)
                if not finite.any():
                    raise ValueError(f"No finite image pixels in {fits_path}")
                valid = finite.copy()
                if not finite.all():
                    img = img.copy()
                    img[~finite] = np.nanmedian(img[finite])
                return img, valid

            ref_img, ref_valid = _load_and_clean_image(ref_image_copy)
            sci_img, sci_valid = _load_and_clean_image(sci_image_copy)
            MAX_CONTROL_POINTS = 300
            # Undersampling threshold for interpolation-order decisions.  Must
            # be defined before the aafitrans branch: when aafitrans is missing
            # or fails, the astroalign fallback below still references it.
            _aa_us_thresh = (
                float(
                    (iy.get("photometry", {}) or {}).get(
                        "undersampled_fwhm_threshold", 2.5
                    )
                )
                if isinstance(iy, dict)
                else 2.5
            )
            use_aafitrans = False
            try:
                import aafitrans

                tform, (matched_src, matched_dst) = aafitrans.find_transform(
                    pts_ref,
                    pts_sci,
                    max_control_points=min(MAX_CONTROL_POINTS, len(pts_ref)),
                    ttype="affine",
                    pixel_tolerance=max(fwhm_sci_pix, fwhm_ref_pix),
                    min_matches=3,
                    num_nearest_neighbors=3,
                    kdtree_search_radius=0.05,
                    n_samples=1,
                    get_best_fit=True,
                    seed=None,
                )
                use_aafitrans = True
                self.logger.info("Using aafitrans for alignment")
            except Exception as e:
                self.logger.info(
                    f"aafitrans not available or failed ({e}), using astroalign"
                )
                tform, (matched_src, matched_dst) = aa.find_transform(
                    pts_ref,
                    pts_sci,
                    max_control_points=min(MAX_CONTROL_POINTS, len(pts_ref)),
                )
            # Triangle-invariant matchers are mirror-ambiguous: a reflected
            # solution on a roughly symmetric field yields small residuals and
            # passes the residual gate while producing a flipped template.
            # A det<0 transform is only WRONG when the two pixel grids share
            # the same handedness on the sky.  When the science and reference
            # WCS determinants have opposite signs, the frames genuinely
            # differ by a reflection (e.g. a template stored y-flipped
            # relative to the science) and every correct pixel->pixel
            # transform has det<0 -- the mirror guard then rejects the only
            # transform that can work.
            _parity_flip = None

            def _check_transform_det(tform):
                """Return a rejected result dict on a bad determinant, else None."""
                nonlocal _parity_flip
                try:
                    _tm = (
                        tform.params if hasattr(tform, "params") else tform._matrix
                    )
                    _t_det = float(np.linalg.det(_tm[:2, :2]))
                except Exception:
                    _t_det = 0.0
                # |det| floor: det ~ 0 is a collapsed transform (scale
                # ~0), neither a rotation nor a mirror - and a matrix we
                # could not read lands here as 0.0.  A real scale ratio
                # (e.g. 0.25"/px onto 2"/px) keeps |det| ~ 0.01-100.
                _min_det = 1e-6
                if np.isfinite(_t_det) and _t_det > _min_det:
                    self.logger.debug(
                        "AstroAlign transform determinant=%.3f (positive rotation confirmed).",
                        _t_det,
                    )
                    return None
                if not np.isfinite(_t_det) or abs(_t_det) <= _min_det:
                    self.logger.error(
                        "AstroAlign transform determinant=%.3e - "
                        "near-singular/collapsed solution. Rejecting "
                        "this alignment.",
                        _t_det,
                    )
                    return {
                        "rejected": True,
                        "alignment_method": "astroalign",
                        "reject_det": _t_det,
                    }
                if _parity_flip is None:
                    try:
                        _wcs_sci = WCS.WCS(
                            fits.getheader(science_image)
                        ).celestial
                        _wcs_ref = WCS.WCS(
                            fits.getheader(reference_image)
                        ).celestial
                        _det_sci = float(
                            np.linalg.det(_wcs_sci.pixel_scale_matrix)
                        )
                        _det_ref = float(
                            np.linalg.det(_wcs_ref.pixel_scale_matrix)
                        )
                        if (
                            np.isfinite(_det_sci)
                            and np.isfinite(_det_ref)
                            and _det_sci != 0
                            and _det_ref != 0
                        ):
                            _parity_flip = bool(
                                np.sign(_det_sci) != np.sign(_det_ref)
                            )
                    except Exception:
                        _parity_flip = None
                if _parity_flip is True:
                    self.logger.warning(
                        "AstroAlign transform determinant=%.3f: the two "
                        "frames have opposite WCS handedness, so a mirrored "
                        "transform is required -- accepting it.",
                        _t_det,
                    )
                    return None
                _why = (
                    "frames share WCS handedness"
                    if _parity_flip is False
                    else "WCS handedness could not be compared"
                )
                self.logger.error(
                    "AstroAlign transform has a non-positive determinant "
                    "(%.3f) - mirrored/reflected solution (%s). Rejecting "
                    "this alignment.",
                    _t_det,
                    _why,
                )
                # Return a rejected result instead of recursing into the
                # reproject->astroalign fallback: it calls this method again
                # on identical inputs, so the same transform and the same
                # verdict repeat until the fallback chain gives up.
                return {
                    "rejected": True,
                    "alignment_method": "astroalign",
                    "reject_det": _t_det,
                }

            _det_reject = _check_transform_det(tform)
            if _det_reject is not None:
                return _det_reject
            if use_aafitrans:
                try:
                    from scipy import ndimage

                    matrix = tform.params if hasattr(tform, "params") else tform._matrix
                    inv_matrix = np.linalg.inv(matrix)
                    # BUG 117: ndimage.affine_transform uses (row, col) = (y, x)
                    # convention, but skimage/aafitrans transforms use (x, y).
                    # Swap matrix rows/columns and offset components to convert.
                    _M = inv_matrix[:2, :2]
                    _nd_matrix = np.array([[_M[1, 1], _M[1, 0]], [_M[0, 1], _M[0, 0]]])
                    _nd_offset = np.array([inv_matrix[1, 2], inv_matrix[0, 2]])
                    # Use bilinear (order=1) for undersampled images to avoid
                    # ringing artifacts from cubic interpolation on sparse PSFs.
                    _aa_interp_order = (
                        1
                        if (
                            fwhm_sci_pix < _aa_us_thresh or fwhm_ref_pix < _aa_us_thresh
                        )
                        else 3
                    )
                    if _aa_interp_order == 1:
                        self.logger.info(
                            "AstroAlign (aafitrans): using bilinear interpolation "
                            "for undersampled image (sci FWHM=%.2f, ref FWHM=%.2f, "
                            "threshold=%.1f px).",
                            fwhm_sci_pix,
                            fwhm_ref_pix,
                            _aa_us_thresh,
                        )
                    aligned_ref_img = ndimage.affine_transform(
                        ref_img,
                        _nd_matrix,
                        offset=_nd_offset,
                        output_shape=sci_img.shape,
                        order=_aa_interp_order,
                        cval=np.nan,
                    )
                    # Warp the source-validity map the same way: the median
                    # fill above makes interior holes look like real data,
                    # so an interpolated pixel can contain fabricated flux.
                    # Pixels warped from >10% invalid input are not
                    # measurements - extend the footprint mask to them.
                    _aligned_valid = ndimage.affine_transform(
                        ref_valid.astype(np.float32),
                        _nd_matrix,
                        offset=_nd_offset,
                        output_shape=sci_img.shape,
                        order=1,
                        cval=0.0,
                    )
                    footprint = np.isfinite(aligned_ref_img) & (_aligned_valid > 0.9)
                    # BUG 117: If affine_transform produced all-NaN (convention
                    # issue or extreme transform), fall back to astroalign.
                    if not footprint.any():
                        self.logger.warning(
                            "aafitrans affine_transform produced all-NaN output; "
                            "falling back to astroalign apply_transform."
                        )
                        raise RuntimeError("all-NaN affine_transform output")
                except Exception as e:
                    self.logger.info(
                        f"aafitrans apply failed: {e}, falling back to astroalign"
                    )
                    use_aafitrans = False
                    tform, (matched_src, matched_dst) = aa.find_transform(
                        pts_ref,
                        pts_sci,
                        max_control_points=min(MAX_CONTROL_POINTS, len(pts_ref)),
                    )
                    # The re-fit is a new transform: run the same
                    # determinant/parity check before warping with it.
                    _det_reject = _check_transform_det(tform)
                    if _det_reject is not None:
                        return _det_reject
            if not use_aafitrans:
                if fwhm_sci_pix < _aa_us_thresh or fwhm_ref_pix < _aa_us_thresh:
                    self.logger.warning(
                        "AstroAlign (skimage fallback): using default cubic\n"
                        "    interpolation for undersampled image\n"
                        "    (sci FWHM=%.2f, ref FWHM=%.2f). Ringing\n"
                        "    artifacts may occur; aafitrans path with\n"
                        "    bilinear is preferred.",
                        fwhm_sci_pix,
                        fwhm_ref_pix,
                    )
                # propagate_mask warps the source NaN footprint along with
                # the data so interior chip-gap holes are excluded from the
                # footprint rather than filled with the flat median values
                # used above.  It derives the mask from NaN positions, so
                # restore them for this call; older astroalign lacks the
                # kwarg and falls back to the median-filled behaviour.
                try:
                    _ref_nan = np.where(ref_valid, ref_img, np.nan)
                    aligned_ref_img, footprint = aa.apply_transform(
                        tform, _ref_nan, sci_img, propagate_mask=True
                    )
                except TypeError:
                    aligned_ref_img, footprint = aa.apply_transform(
                        tform, ref_img, sci_img
                    )
            # Preserve NaNs (chip gaps) instead of replacing with sentinel
            aligned_ref_img = np.nan_to_num(
                aligned_ref_img, nan=np.nan, posinf=np.nan, neginf=np.nan
            )
            aligned_ref_img[~footprint.astype(bool)] = np.nan

            # Coverage check: if the aligned output is entirely NaN/Inf, the
            # transform mapped the entire reference outside the science grid
            # or NaN input pixels propagated through interpolation.  This is
            # a hard failure - return None so the caller falls through.
            _finite_frac = (
                float(np.isfinite(aligned_ref_img).sum()) / aligned_ref_img.size
            )
            if _finite_frac < 0.01:
                self.logger.warning(
                    "AstroAlign: aligned output is %.1f%% finite (< 1%%); "
                    "transform likely maps reference outside science grid. "
                    "ref_shape=%s sci_shape=%s, rejecting.",
                    _finite_frac * 100,
                    ref_img.shape,
                    sci_img.shape,
                )
                return {
                    "science_aligned": None,
                    "reference_aligned": None,
                    "alignment_method": "astroalign",
                    "rejected": True,
                    "reject_rms": float("inf"),
                    "reject_p95": float("inf"),
                    "reject_offset": float("inf"),
                    "reject_n_matched": 0,
                }
            self.logger.info(
                "AstroAlign: aligned output coverage=%.1f%%", _finite_frac * 100
            )

            def _save_aligned_image(data, header, output_path):
                from ..core.functions import safe_fits_write

                safe_fits_write(output_path, data, header)

            base_ref = os.path.splitext(os.path.basename(reference_image))[0]
            ext_ref = os.path.splitext(reference_image)[1]
            aligned_reference_fpath = os.path.join(output_dir, f"{base_ref}{ext_ref}")
            aligned_science_fpath = science_image
            out_hdr = ref_head.copy()
            out_hdr = remove_wcs_from_header(out_hdr)
            from ..core.functions import copy_wcs_from_header as _copy_wcs2

            _copy_wcs2(sci_head, out_hdr)
            _save_aligned_image(aligned_ref_img, out_hdr, aligned_reference_fpath)
            # The write may have overwritten the original template in place;
            # refresh any sibling weight map still on the old grid.
            refresh_sibling_weight_map(
                str(aligned_reference_fpath),
                logger=self.logger,
            )
            alignment_verified = False
            try:
                if use_aafitrans:
                    try:
                        src_w = tform(matched_src)  # skimage Transform.__call__ works
                    except TypeError:
                        # Fallback for transforms without __call__
                        src_w = tform.inverse(matched_src)
                else:
                    src_w = aa.matrix_transform(matched_src, tform.params)
                resid = np.sqrt(np.sum((src_w - matched_dst) ** 2, axis=1))
                rms_pix = float(np.sqrt(np.mean(resid**2))) if resid.size else np.nan
                _med_resid = float(np.median(resid)) if resid.size else np.nan
                _p95_resid = float(np.percentile(resid, 95)) if resid.size else np.nan
                _n_aa = int(len(matched_dst))
                self.logger.info(
                    f"AstroAlign: {_n_aa} matches, med={_med_resid:.3f} px, "
                    f"RMS={rms_pix:.3f} px, P95={_p95_resid:.3f} px"
                )

                _aa_max_off = float(ts.get("alignment_max_offset_px", 0.5))
                _aa_max_rms = float(ts.get("alignment_max_rms_px", 0.75))
                _aa_max_p95 = float(
                    ts.get(
                        "alignment_max_p95_px",
                        ts.get("alignment_max_p90_px", 1.5),
                    )
                )
                _aa_min_n = int(ts.get("alignment_min_sources_for_field_gate", 20))
                # FWHM-adaptive thresholds: use the measured image FWHM instead
                # of a generic config default.
                _aa_fwhm = max(fwhm_sci_pix, fwhm_ref_pix, 2.5)
                _aa_scale = max(0.5, min(3.0, _aa_fwhm / 3.0))
                _aa_max_off *= _aa_scale
                _aa_max_rms *= _aa_scale
                _aa_max_p95 *= _aa_scale
                # Sparse-field: accept 2 matches for AstroAlign
                _aa_min_matches = 2 if _n_aa < 8 else 3
                _max_resid = float(np.max(resid)) if resid.size else float("inf")
                _aa_reject = (
                    _n_aa >= _aa_min_matches
                    and np.isfinite(_med_resid)
                    and _med_resid > _aa_max_off
                )
                if _n_aa >= _aa_min_n:
                    _aa_reject = (
                        _aa_reject
                        or (np.isfinite(rms_pix) and rms_pix > _aa_max_rms)
                        or (np.isfinite(_p95_resid) and _p95_resid > _aa_max_p95)
                    )
                if _aa_reject:
                    _reasons = []
                    if np.isfinite(_med_resid) and _med_resid > _aa_max_off:
                        _reasons.append(
                            "med=%.2f px (> %.2f px)" % (_med_resid, _aa_max_off)
                        )
                    if _n_aa >= _aa_min_n:
                        if np.isfinite(rms_pix) and rms_pix > _aa_max_rms:
                            _reasons.append(
                                "RMS=%.2f px (> %.2f px)" % (rms_pix, _aa_max_rms)
                            )
                        if np.isfinite(_p95_resid) and _p95_resid > _aa_max_p95:
                            _reasons.append(
                                "P95=%.2f px (> %.2f px)" % (_p95_resid, _aa_max_p95)
                            )
                    self.logger.warning(
                        "AstroAlign alignment rejected: %s (%d matches). "
                        "No more alignment methods available.",
                        "; ".join(_reasons) if _reasons else "unknown",
                        _n_aa,
                    )
                    return {
                        "science_aligned": aligned_science_fpath,
                        "reference_aligned": aligned_reference_fpath,
                        "alignment_method": "astroalign",
                        "rejected": True,
                        "reject_rms": rms_pix if np.isfinite(rms_pix) else float("inf"),
                        "reject_p95": _p95_resid
                        if np.isfinite(_p95_resid)
                        else float("inf"),
                        "reject_offset": _med_resid
                        if np.isfinite(_med_resid)
                        else float("inf"),
                        "reject_max": _max_resid
                        if np.isfinite(_max_resid)
                        else float("inf"),
                        "reject_n_matched": _n_aa,
                    }
                else:
                    self.logger.info(
                        "AstroAlign alignment accepted: med=%.2f px, "
                        "RMS=%.2f px, P95=%.2f px (%d matches).",
                        _med_resid if np.isfinite(_med_resid) else float("nan"),
                        rms_pix if np.isfinite(rms_pix) else float("nan"),
                        _p95_resid if np.isfinite(_p95_resid) else float("nan"),
                        _n_aa,
                    )
                    alignment_verified = bool(
                        _n_aa >= 3
                        and np.isfinite(_med_resid)
                        and np.isfinite(rms_pix)
                        and np.isfinite(_p95_resid)
                    )
            except Exception as e:
                self.logger.warning("Could not compute alignment metrics: %s", e)

            if not alignment_verified:
                self.logger.warning(
                    "AstroAlign alignment could not be verified (insufficient sources); "
                    "accepting as best available fallback."
                )

            # Working dirs removed only after successful alignment
            if science_aligned_dir.exists():
                shutil.rmtree(science_aligned_dir, ignore_errors=True)
                self.logger.debug(
                    "Removed aligned working dir: %s", science_aligned_dir
                )
            if reference_aligned_dir.exists():
                shutil.rmtree(reference_aligned_dir, ignore_errors=True)
                self.logger.debug(
                    "Removed aligned working dir: %s", reference_aligned_dir
                )

            return {
                "science_aligned": aligned_science_fpath,
                "reference_aligned": aligned_reference_fpath,
                "alignment_method": "astroalign",
            }
        except Exception as e:
            import sys

            exc_type, _, exc_tb = sys.exc_info()
            fname = os.path.basename(exc_tb.tb_frame.f_code.co_filename)
            lineno = exc_tb.tb_lineno
            self.logger.error(
                f"Type: {exc_type.__name__} File: {fname} Line: {lineno} Message: {e}"
            )
            return {
                "science_aligned": None,
                "reference_aligned": None,
                "alignment_offset_arcsec": None,
            }

    # -------------------------------- SCAMP + SWarp --------------------------------
    def _get_scamp_matched_sources(
        self,
        head_path: str,
        ref_cat_path: str,
        sci_cat_path: str,
        match_radius_arcsec: float = 2.0,
    ) -> Optional[dict]:
        """Extract sources matched by SCAMP using the corrected WCS from .head file.

        Applies the SCAMP-corrected WCS to reference catalog pixel positions,
        cross-matches against science catalog world coordinates, and returns
        the pixel positions of matched sources in both images.

        Returns dict with keys:
            'sci_x', 'sci_y' -- 0-based pixel positions in science image
            'ref_x', 'ref_y' -- 0-based pixel positions in reference image
        or None on failure.
        """
        try:
            from astropy.wcs import WCS
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            from astropy.io import fits as _fits
            from astropy.table import Table

            if not Path(head_path).exists():
                self.logger.debug("SCAMP .head file not found: %s", head_path)
                return None

            head_hdr = _fits.Header.fromtextfile(head_path)
            wcs_corrected = WCS(head_hdr, fix=True, relax=True)
            if not getattr(wcs_corrected, "has_celestial", False):
                self.logger.debug("SCAMP .head WCS has no celestial component")
                return None
            wcs_corrected = wcs_corrected.celestial

            with _fits.open(ref_cat_path, memmap=False) as hdul:
                ref_cat = Table(hdul[2].data)
            with _fits.open(sci_cat_path, memmap=False) as hdul:
                sci_cat = Table(hdul[2].data)

            if len(ref_cat) == 0 or len(sci_cat) == 0:
                return None

            ref_x_pix = np.asarray(ref_cat["XWIN_IMAGE"], float) - 1.0
            ref_y_pix = np.asarray(ref_cat["YWIN_IMAGE"], float) - 1.0
            ref_world = wcs_corrected.pixel_to_world(ref_x_pix, ref_y_pix)

            sci_ra = np.asarray(sci_cat["XWIN_WORLD"], float)
            sci_dec = np.asarray(sci_cat["YWIN_WORLD"], float)
            finite_sci = np.isfinite(sci_ra) & np.isfinite(sci_dec)
            finite_ref = np.isfinite(ref_world.ra.deg) & np.isfinite(ref_world.dec.deg)

            if np.count_nonzero(finite_sci) < 3 or np.count_nonzero(finite_ref) < 3:
                self.logger.debug(
                    "Too few finite coordinates for SCAMP source matching"
                )
                return None

            ref_coords = SkyCoord(
                ra=ref_world.ra.deg[finite_ref],
                dec=ref_world.dec.deg[finite_ref],
                unit=u.deg,
            )
            sci_coords = SkyCoord(
                ra=sci_ra[finite_sci],
                dec=sci_dec[finite_sci],
                unit=u.deg,
            )

            idx, d2d, _ = sci_coords.match_to_catalog_sky(ref_coords)
            match_mask = d2d < match_radius_arcsec * u.arcsec

            sci_matched_idx = np.where(finite_sci)[0][match_mask]
            ref_matched_idx = np.where(finite_ref)[0][idx[match_mask]]

            sci_x = (np.asarray(sci_cat["XWIN_IMAGE"], float) - 1.0)[sci_matched_idx]
            sci_y = (np.asarray(sci_cat["YWIN_IMAGE"], float) - 1.0)[sci_matched_idx]
            ref_x = (np.asarray(ref_cat["XWIN_IMAGE"], float) - 1.0)[ref_matched_idx]
            ref_y = (np.asarray(ref_cat["YWIN_IMAGE"], float) - 1.0)[ref_matched_idx]

            n_matched = int(len(sci_x))
            self.logger.info(
                'SCAMP matched sources (from .head WCS): %d (radius=%.1f")',
                n_matched,
                match_radius_arcsec,
            )

            return {
                "sci_x": sci_x,
                "sci_y": sci_y,
                "ref_x": ref_x,
                "ref_y": ref_y,
                "n_matched": n_matched,
            }
        except Exception as e:
            self.logger.debug("Could not extract SCAMP matched sources: %s", e)
            return None

    def _parse_scamp_xml(self, xml_file: str) -> Optional[Dict]:
        """Extract WCS keys, astrometric residual, and matched star count from SCAMP XML.

        SCAMP outputs VOTable format with <TABLE>/<FIELD>/<TR>/<TD> structure,
        not simple named XML elements.
        """
        import xml.etree.ElementTree as ET

        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            # Strip XML namespaces for easier searching
            def _localname(tag):
                return tag.split("}")[-1] if "}" in tag else tag

            wcs = {}
            # WCS keywords are stored as PARAM elements with name=CD1_1 etc.
            for param in root.iter():
                ln = _localname(param.tag)
                if ln == "PARAM":
                    name = param.get("name", "")
                    if name in (
                        "CD1_1",
                        "CD1_2",
                        "CD2_1",
                        "CD2_2",
                        "CRVAL1",
                        "CRVAL2",
                        "CRPIX1",
                        "CRPIX2",
                    ):
                        try:
                            wcs[name] = float(param.get("value"))
                        except (ValueError, TypeError):
                            pass

            astrometric_rms = None
            n_matched_stars = None

            # Parse the Fields TABLE: FIELD definitions give column names,
            # DATA/TABLEDATA/TR/TD gives the values.
            for table in root.iter():
                if _localname(table.tag) != "TABLE":
                    continue
                table_id = table.get("ID", "")
                if table_id != "Fields":
                    continue

                field_names = []
                for field in table:
                    if _localname(field.tag) == "FIELD":
                        field_names.append(field.get("name", ""))

                for tr in table.iter():
                    if _localname(tr.tag) != "TR":
                        continue
                    tds = [td for td in tr if _localname(td.tag) == "TD"]
                    if len(tds) != len(field_names):
                        continue

                    col_map = dict(zip(field_names, [td.text or "" for td in tds]))

                    # AstromSigma_Reference: arraysize=2, values in arcsec
                    sigma_ref = col_map.get("AstromSigma_Reference", "")
                    if sigma_ref:
                        parts = sigma_ref.split()
                        if len(parts) >= 2:
                            try:
                                rms1 = float(parts[0])
                                rms2 = float(parts[1])
                                astrometric_rms = float(np.sqrt(rms1**2 + rms2**2))
                            except (ValueError, TypeError):
                                pass

                    # nstars from the external astrometric stats
                    nstars_str = col_map.get("AstromNDets_Reference", "")
                    if not nstars_str:
                        # Fallback: scan columns for a small integer after Chi2_Reference
                        chi2_idx = None
                        for i, fn in enumerate(field_names):
                            if fn == "Chi2_Reference":
                                chi2_idx = i
                                break
                        if chi2_idx is not None and chi2_idx + 1 < len(tds):
                            try:
                                n_matched_stars = int(float(tds[chi2_idx + 1].text))
                            except (ValueError, TypeError):
                                pass
                    else:
                        try:
                            n_matched_stars = int(float(nstars_str))
                        except (ValueError, TypeError):
                            pass

                    break  # Only one row in Fields table
                break  # Only one Fields table

            if astrometric_rms is not None:
                self.logger.info(
                    'SCAMP astrometric residual: %.4f" (%d matched stars)',
                    astrometric_rms,
                    n_matched_stars or -1,
                )

            return {
                "distortion_coeffs": {},
                "wcs_params": wcs,
                "astrometric_rms_arcsec": astrometric_rms,
                "n_matched_stars": n_matched_stars,
            }
        except Exception as e:
            self.logger.warning("Could not parse SCAMP XML: %s", e)
            return None

    def run_swarp(
        self,
        input_images: Union[str, List[str]],
        scamp_results: Optional[Dict] = None,
        output_dir: Optional[str] = None,
        config: Optional[Dict] = None,
        head_path: Optional[str] = None,
        no_weight_maps: bool = False,
    ) -> Dict:
        """
        Resample images using SWarp onto a common grid.

        For alignment of two images, place a SCAMP-generated .head file next to each
        input FITS with the same base name (e.g. ref.fits -> ref.head) so SWarp uses
        the refined WCS. Callers (e.g. align_and_resample_both_images) are responsible
        for copying the .head to the correct path before invoking this method.

        Config should set CENTER_TYPE/MANUAL, PIXEL_SCALE, IMAGE_SIZE to define the
        output grid; RESAMPLING_TYPE can be set per use (e.g. LANCZOS3, BILINEAR for
        undersampled). Returns resampled product paths and metadata.
        """
        output_dir = Path(output_dir) if output_dir else Path.cwd()
        output_dir.mkdir(parents=True, exist_ok=True)
        output_image = str(output_dir / "output.fits")
        output_weights = str(output_dir / "weights.fits")
        log_file = str(output_dir / "swarp.log")

        # --- Config setup ---
        final_config = self.DEFAULT_SWARP_CONFIG.copy()
        final_config.update(
            {
                "WEIGHTOUT_NAME": output_weights,
                "NTHREADS": self.default_threads,
            }
        )
        if config:
            final_config.update(config)

        # --- Check SWarp executable ---
        swarp_cmd = self._check_executable("swarp")

        # --- Write SWarp config file ---
        config_file = str(output_dir / "default.swarp")
        with open(config_file, "w") as f:
            for k, v in final_config.items():
                f.write(f"{k}\t{v}\n")

        # --- Prepare input_images ---
        if isinstance(input_images, str):
            input_images = [input_images]
        input_images = [str(p) for p in input_images]

        # ------------------------------------------------------------------
        # Preserve NaNs through SWarp resampling via weight maps.
        #
        # SWarp does not reliably propagate NaNs in resampling kernels; the
        # supported mechanism for "no data" is a weight map (0 = invalid).
        # We therefore generate a MAP_WEIGHT image for each input:
        #   weight = 1 where finite, 0 where NaN/Inf.
        # With BLANK_BADPIXELS=Y and FILL_VALUE=NAN, SWarp will blank regions
        # with zero weight in the resampled products as NaN instead of 0.
        # ------------------------------------------------------------------
        weight_images: List[str] = []
        if no_weight_maps:
            weight_images = []
        for img_path in [] if no_weight_maps else input_images:
            try:
                with fits.open(img_path, memmap=False) as hdul:
                    data = np.asarray(hdul[0].data, dtype=float)
                # Base weight: 1 for finite pixels, 0 for NaN/Inf
                w = np.isfinite(data).astype(np.float32)

                w_path = str(output_dir / (Path(img_path).stem + ".weight.fits"))
                fits.writeto(w_path, w.astype(np.float32), overwrite=True)
                weight_images.append(w_path)
            except Exception as e:
                # If weight generation fails, proceed without weights (legacy behaviour)
                log_warning_from_exception(
                    self.logger, f"Could not build SWarp weight map for {img_path}", e
                )
                weight_images = []
                break

        # --- Prepare output paths ---
        xml_file = str(output_dir / "swarp.xml")
        resample_dir = str(output_dir / "resampled")
        Path(resample_dir).mkdir(parents=True, exist_ok=True)

        # # --- Move .head files to head_path if specified ---
        # if head_path:
        #     head_path = Path(head_path)
        #     head_path.mkdir(parents=True, exist_ok=True)
        #     for img in input_images:
        #         head_file = Path(img).with_suffix('.head')
        #         if head_file.exists():
        #             try:
        #                 shutil.move(str(head_file), str(head_path / head_file.name))
        #             except Exception:
        #                 pass

        # --- Build SWarp command ---
        cmd = [
            swarp_cmd,
            *input_images,
            "-c",
            config_file,
            "-IMAGEOUT_NAME",
            output_image,
            "-RESAMPLE_DIR",
            resample_dir,
            "-XML_NAME",
            xml_file,
            "-NTHREADS",
            str(final_config["NTHREADS"]),
        ]

        # Enable weight-map propagation to preserve NaN/no-data regions.
        if weight_images:
            cmd.extend(
                [
                    "-WEIGHT_TYPE",
                    "MAP_WEIGHT",
                    "-WEIGHT_IMAGE",
                    ",".join(weight_images),
                ]
            )

        # # --- Add HEAD_PATH to SWarp command if specified ---
        # if head_path:
        #     cmd.extend(['-HEAD_PATH', str(head_path)])

        # --- Logging ---
        if self.verbose_level >= 2:
            import shlex

            self.logger.debug("Output image: %s", output_image)
            self.logger.debug("Running SWarp...\n%s", shlex.join(cmd))

        def _cleanup_swarp_outputs():
            """Remove SWarp output files on failure so the directory is clean for fallback/retry."""
            to_remove = [
                output_image,
                output_weights,
                config_file,
                xml_file,
            ]
            for p in to_remove:
                try:
                    if p and os.path.isfile(p):
                        os.remove(p)
                        self.logger.debug("Removed SWarp output: %s", p)
                except OSError as e:
                    self.logger.debug("Could not remove %s: %s", p, e)
            try:
                resample_path = Path(resample_dir)
                if resample_path.is_dir():
                    for f in resample_path.iterdir():
                        try:
                            f.unlink() if f.is_file() else shutil.rmtree(f)
                        except OSError as e:
                            self.logger.debug("Could not remove %s: %s", f, e)
            except Exception as e:
                self.logger.debug(
                    "Could not clean resample dir %s: %s", resample_dir, e
                )

        # --- Execute SWarp ---
        # Timeout scales with total input pixels: LANCZOS3 resampling of
        # large mosaics can exceed the base timeout on slow storage.
        # template_subtraction.swarp_timeout_sec overrides the base.
        _iy = getattr(self, "input_yaml", None) or {}
        _ts = _iy.get("template_subtraction", {}) if isinstance(_iy, dict) else {}
        try:
            _base_timeout = float(_ts.get("swarp_timeout_sec", 300) or 300)
        except (TypeError, ValueError):
            _base_timeout = 300.0
        _npix = 0
        for _img in input_images:
            try:
                _npix += int(fits.getval(_img, "NAXIS1", 0)) * int(
                    fits.getval(_img, "NAXIS2", 0)
                )
            except Exception:
                pass
        swarp_timeout = int(_base_timeout * max(1.0, _npix / 16.0e6))
        result = None
        try:
            with open(log_file, "w") as f:
                result = subprocess.run(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    timeout=swarp_timeout,
                )
            self.clean_log(log_file)
        except subprocess.TimeoutExpired:
            with open(log_file, "a") as f:
                f.write(
                    f"\nERROR: SWarp execution timed out after "
                    f"{swarp_timeout} seconds\n"
                )
            self.logger.warning(
                "SWarp timed out (%d s). See %s", swarp_timeout, log_file
            )
            _cleanup_swarp_outputs()
            return None
        except Exception as e:
            log_warning_from_exception(
                self.logger, f"SWarp execution failed (see {log_file})", e
            )
            _cleanup_swarp_outputs()
            return None

        # --- Handle single input case ---
        if len(input_images) == 1:
            resamp_files = list(Path(resample_dir).glob("*.resamp.fits"))
            if resamp_files:
                output_image = str(resamp_files[0])
                if self.verbose_level >= 2:
                    self.logger.info("Using resampled file: %s", output_image)

        # --- Check for errors ---
        if result.returncode != 0:
            try:
                with open(log_file, "r") as f:
                    log_content = f.read()
                tail = log_content.strip().splitlines()[-5:] if log_content else []
                self.logger.warning(
                    "SWarp failed (return code %s). Last lines of %s:\n%s",
                    result.returncode,
                    log_file,
                    "\n".join(tail),
                )
            except Exception:
                self.logger.warning(
                    "SWarp failed with return code %s. See %s",
                    result.returncode,
                    log_file,
                )
            _cleanup_swarp_outputs()
            return None

        # ------------------------------------------------------------------
        # Re-impose NaNs on uncovered regions using SWarp weights.
        #
        # Some SWarp builds still emit exact 0.0 in no-data regions even when
        # BLANK_BADPIXELS=Y and FILL_VALUE=NAN. The reliable indicator of coverage
        # is the corresponding weight map: weight <= 0 (or non-finite) means the
        # output pixel has no valid contributing input data.
        # ------------------------------------------------------------------
        def _apply_weight_nan_mask(resamp_fits: Path, weight_fits: Path) -> None:
            try:
                if not resamp_fits.is_file() or not weight_fits.is_file():
                    return
                with fits.open(resamp_fits, mode="update", memmap=False) as hdul_img:
                    img = np.asarray(hdul_img[0].data, dtype=float)
                    if img.ndim != 2:
                        return
                    with fits.open(
                        weight_fits, mode="readonly", memmap=False
                    ) as hdul_w:
                        w = np.asarray(hdul_w[0].data, dtype=float)
                    if w.shape != img.shape:
                        return
                    # Do not mask img == 0: with FILL_VALUE=NAN and
                    # BLANK_BADPIXELS=Y, padding is already non-finite or
                    # zero-weight, and a genuine zero sky pixel is a real
                    # measurement, not a sentinel.
                    bad = (~np.isfinite(w)) | (w <= 0)
                    if not np.any(bad):
                        return
                    n_before = int(np.count_nonzero(~np.isfinite(img)))
                    img[bad] = np.nan
                    hdul_img[0].data = img.astype(np.float32, copy=False)
                    hdul_img.flush()
                    n_after = int(np.count_nonzero(~np.isfinite(img)))
                    if self.verbose_level >= 2:
                        self.logger.debug(
                            "SWarp NaN re-mask: %s using %s (NaN/inf %d -> %d; bad=%d)",
                            str(resamp_fits),
                            str(weight_fits),
                            n_before,
                            n_after,
                            int(np.count_nonzero(bad)),
                        )
            except Exception as e:
                log_warning_from_exception(
                    self.logger,
                    f"Could not re-mask no-data pixels in {resamp_fits.name}",
                    e,
                )

        try:
            resamp_files = list(Path(resample_dir).glob("*.resamp.fits"))
            # Find per-resampled weight files if present; else fall back to SWarp WEIGHTOUT_NAME.
            fallback_weight = Path(output_weights)
            for rf in resamp_files:
                # Common SWarp naming conventions:
                #   image.resamp.fits -> image.resamp.weight.fits
                #   image.resamp.fits -> image.weight.fits
                candidates = [
                    rf.with_name(
                        rf.name.replace(".resamp.fits", ".resamp.weight.fits")
                    ),
                    rf.with_name(rf.name.replace(".resamp.fits", ".weight.fits")),
                ]
                # Also allow any weight file sharing the same stem prefix.
                try:
                    candidates += list(rf.parent.glob(rf.stem + "*.weight*.fits"))
                except Exception:
                    pass

                picked = None
                for c in candidates:
                    if c.is_file():
                        picked = c
                        break
                if picked is None and fallback_weight.is_file():
                    picked = fallback_weight
                if picked is not None:
                    _apply_weight_nan_mask(rf, picked)
        except Exception:
            pass

        return {
            "output_dir": str(output_dir),
            "corrected_image": output_image,
            "weight_image": output_weights,
            "resampled_dir": resample_dir,
            "log_file": log_file,
            "config": final_config,
        }

    def run_scamp(
        self,
        catalog_paths,
        reference_cat: Optional[str] = None,
        output_dir: Optional[str] = None,
        config: Optional[Dict] = None,
    ) -> Optional[Dict]:
        """Run SCAMP on one or more LDAC catalogs in a single call.

        Parameters
        ----------
        catalog_paths : str or list of str
            One or more LDAC catalog paths to pass to SCAMP. When multiple
            catalogs are supplied, SCAMP solves them together on the same
            astrometric grid and produces one .head file per catalog.
        reference_cat : str, optional
            Path to the astrometric reference catalog (ASTREF_CATALOG=FILE).
            When None, GAIA-DR3 is used.
        """
        if isinstance(catalog_paths, (str, Path)):
            catalog_paths = [str(catalog_paths)]
        else:
            catalog_paths = [str(p) for p in catalog_paths]

        output_path = Path(output_dir) if output_dir else None
        if output_path:
            output_path.mkdir(parents=True, exist_ok=True)

        stem = Path(catalog_paths[0]).stem

        # Read scamp_distort_degrees from wcs config for consistency with main pipeline
        iy = getattr(self, "input_yaml", None) or {}
        wcs_cfg = iy.get("wcs", {}) if isinstance(iy, dict) else {}
        distort_degrees = int(wcs_cfg.get("scamp_distort_degrees", 4))

        # ------------------------------------------------------------------
        # GAIA-DR3 catalog caching
        # ------------------------------------------------------------------
        gaia_cache_key: Optional[str] = None
        gaia_cache_hit = False
        gaia_temp_dir: Optional[Path] = None
        cached_gaia_path: Optional[Path] = None

        if reference_cat is None:
            gaia_cache_key = self._compute_gaia_cache_key(catalog_paths[0])
            cached_gaia_path = self._find_cached_gaia_catalog(gaia_cache_key)
            if cached_gaia_path is not None:
                gaia_cache_hit = True
                reference_cat = str(cached_gaia_path)
                self.logger.debug(
                    "GAIA cache hit: using cached catalog %s", cached_gaia_path
                )

        # Honour the documented scamp_* keys from the wcs config section
        # (same names as wcs.py).  These act as defaults only - explicit
        # per-call `config` entries still take precedence.
        _yaml_scamp = {
            "REF_TIMEOUT": int(wcs_cfg.get("scamp_ref_timeout", 60)),
            "REF_SERVER": (
                wcs_cfg.get("scamp_ref_server")
                or (iy.get("catalog", {}) or {}).get("vizier_server")
                or DEFAULT_VIZIER_SERVER
            ),
            "CROSSID_RADIUS": float(wcs_cfg.get("scamp_crossid_radius", 2.5)),
            "POSITION_MAXERR": float(wcs_cfg.get("scamp_position_maxerr", 1.0)),
            "FWHM_THRESHOLDS": str(wcs_cfg.get("scamp_fwhm_thresholds", "1.0,15.0")),
            "SN_THRESHOLDS": str(wcs_cfg.get("scamp_sn_thresholds", "3.0,100000.0")),
            "MOSAIC_TYPE": str(wcs_cfg.get("scamp_mosaic_type", "UNCHANGED")),
            "STABILITY_TYPE": str(wcs_cfg.get("scamp_stability_type", "EXPOSURE")),
            "PIXSCALE_MAXERR": float(wcs_cfg.get("scamp_pixscale_maxerr", 1.2)),
            "POSANGLE_MAXERR": float(wcs_cfg.get("scamp_posangle_maxerr", 5.0)),
            "MATCH_NMAX": int(wcs_cfg.get("scamp_match_nmax", 0)),
            "ASTREF_WEIGHT": int(wcs_cfg.get("scamp_astref_weight", 1)),
            "ASTREFMAG_KEY": str(wcs_cfg.get("scamp_astrefmag_key", "MAG_AUTO")),
            "ASTREFMAGERR_KEY": str(
                wcs_cfg.get("scamp_astrefmagerr_key", "MAGERR_AUTO")
            ),
            "ASTREFCENT_KEYS": str(
                wcs_cfg.get("scamp_astrefcent_keys", "XWIN_WORLD,YWIN_WORLD")
            ),
            "ASTREFERR_KEYS": str(
                wcs_cfg.get(
                    "scamp_astreferr_keys",
                    "ERRA_WORLD,ERRB_WORLD,ERRTHETA_WORLD",
                )
            ),
            "DISTORT_KEYS": str(
                wcs_cfg.get("scamp_distort_keys", "XWIN_IMAGE,YWIN_IMAGE")
            ),
        }
        final_config = {
            **self.DEFAULT_SCAMP_CONFIG,
            **_yaml_scamp,
            "DISTORT_DEGREES": distort_degrees,
            "ASTREF_CATALOG": (
                "FILE"
                if reference_cat
                else str(wcs_cfg.get("scamp_astref_catalog", "GAIA-DR3"))
            ),
            "ASTREFCAT_NAME": reference_cat,
            "NTHREADS": int(wcs_cfg.get("scamp_nthreads", self.default_threads)),
            **(config or {}),
        }
        # COMBINE is a SWarp keyword, not a SCAMP keyword. Do not pass it to SCAMP.
        final_config.pop("COMBINE", None)
        final_config = {k: v for k, v in final_config.items() if v is not None}

        # SCAMP accepts REF_SERVER as a comma-separated list and queries the
        # servers in sequence.  Keep any configured server first, then append
        # the public VizieR mirrors so a CDS outage does not end the solve.
        _ref_servers = scamp_vizier_servers(
            iy,
            scamp_ref_server=final_config.get("REF_SERVER"),
        )
        final_config["REF_SERVER"] = ",".join(_ref_servers)
        try:
            _raw_ref_timeout = final_config.get("REF_TIMEOUT", 60) or 60
            if isinstance(_raw_ref_timeout, str) and "," in _raw_ref_timeout:
                _raw_ref_timeout = _raw_ref_timeout.split(",", 1)[0].strip()
            _ref_timeout = int(_raw_ref_timeout)
        except (TypeError, ValueError):
            _ref_timeout = 60
        final_config["REF_TIMEOUT"] = ",".join(
            str(_ref_timeout) for _ in _ref_servers
        )

        # If downloading GAIA (cache miss), ask SCAMP to save it for next time.
        if reference_cat is None and gaia_cache_key is not None:
            gaia_temp_dir = Path(mkdtemp(prefix="scamp_gaia_"))
            final_config["SAVE_REFCATALOG"] = "Y"
            final_config["REFOUT_CATPATH"] = str(gaia_temp_dir)
            self.logger.debug(
                "GAIA cache miss: downloading and caching with key %s", gaia_cache_key
            )

        config_file = (
            str(output_path / f"{stem}_default.scamp")
            if output_path
            else f"{stem}_default.scamp"
        )
        with open(config_file, "w") as f:
            for k, v in final_config.items():
                f.write(f"{k}\t{v}\n")

        xml_file = (
            str(output_path / f"{stem}_scamp.xml")
            if output_path
            else f"{stem}_scamp.xml"
        )
        log_file = (
            str(output_path / f"{stem}_scamp.log")
            if output_path
            else f"{stem}_scamp.log"
        )

        cmd = [
            self._check_executable("scamp"),
            *catalog_paths,
            "-c",
            config_file,
            "-XML_NAME",
            xml_file,
            "-NTHREADS",
            str(final_config["NTHREADS"]),
        ]

        if self.verbose_level >= 2:
            import shlex

            self.logger.info("Running SCAMP: %s", shlex.join(cmd))

        def _clean_scamp_outputs():
            if output_path:
                # When preserve_scamp_logs is True, keep the log file for debugging
                to_remove = [config_file, xml_file]
                if not getattr(self, "preserve_scamp_logs", False):
                    to_remove.append(log_file)
                for p in to_remove + list(Path(output_path).glob("*.head")):
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError as e:
                        self.logger.debug("Could not remove SCAMP output %s: %s", p, e)
            if gaia_temp_dir and gaia_temp_dir.exists():
                try:
                    shutil.rmtree(gaia_temp_dir)
                except OSError as e:
                    self.logger.debug(
                        "Could not remove GAIA temp dir %s: %s", gaia_temp_dir, e
                    )

        # Timeout scales with catalog size: quad matching cost grows with
        # the number of detections, and a GAIA download adds network
        # latency.  wcs.scamp_timeout_sec overrides the 180 s base.
        try:
            _scamp_base_timeout = float(wcs_cfg.get("scamp_timeout_sec", 180) or 180)
        except (TypeError, ValueError):
            _scamp_base_timeout = 180.0
        _nrows = 0
        for _cat in catalog_paths:
            try:
                _nrows += int(fits.getval(_cat, "NAXIS2", 2))
            except Exception:
                try:
                    _nrows += int(fits.getval(_cat, "NAXIS2", 1))
                except Exception:
                    pass
        scamp_timeout = int(_scamp_base_timeout * max(1.0, _nrows / 50000.0))

        try:
            with open(log_file, "w") as log_f:
                result = subprocess.run(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    timeout=scamp_timeout,
                )
            self.clean_log(log_file)
        except subprocess.TimeoutExpired:
            self.logger.error(
                "SCAMP execution timed out after %d seconds", scamp_timeout
            )
            _clean_scamp_outputs()
            # Return None like every other failure path so callers using
            # ``if res is None`` behave consistently; the caller's retry
            # ladder can then decide whether to retry with a longer budget.
            return None

        if not os.path.isfile(log_file):
            self.logger.warning(
                f"SCAMP log file not created at {log_file}; catalog may be invalid"
            )
            _clean_scamp_outputs()
            return None

        with open(log_file) as log_f:
            log_content = log_f.read()

        self.logger.debug(
            f"SCAMP return code: {result.returncode}, log file: {log_file}"
        )
        if "Not enough matched detections" in log_content:
            self.logger.warning("SCAMP: Not enough matched detections in catalog")
        # Some Astromatic builds print FATAL ERROR / segfault on stderr yet
        # still exit 0; a `.head` glob then picks up whatever file exists, so
        # treat these as hard failures regardless of the exit code.
        _hard_fatal = any(
            tok in log_content
            for tok in (
                "FATAL ERROR",
                "not positive definite",
                "Segmentation fault",
                "Core dumped",
            )
        )
        if _hard_fatal:
            self.logger.error(
                "SCAMP reported a fatal condition in its log: %s",
                log_content[:500],
            )
            _clean_scamp_outputs()
            return None

        if result.returncode != 0 or "Not enough matched detections" in log_content:
            self.logger.warning(
                f"SCAMP failed (code {result.returncode}). See {log_file}"
            )
            return None

        # Successful run: cache the downloaded GAIA catalog for reuse
        if gaia_temp_dir is not None and gaia_cache_key is not None:
            saved_cats = list(gaia_temp_dir.glob("*.cat"))
            if saved_cats:
                self._save_gaia_catalog_to_cache(str(saved_cats[0]), gaia_cache_key)
            else:
                self.logger.debug(
                    "SCAMP did not save a reference catalog to %s", gaia_temp_dir
                )
            try:
                shutil.rmtree(gaia_temp_dir)
            except OSError as e:
                self.logger.debug(
                    "Could not remove GAIA temp dir %s: %s", gaia_temp_dir, e
                )
            gaia_temp_dir = None

        distortion = self._parse_scamp_xml(xml_file)

        # Fallback: parse SCAMP log for residual info if XML parsing failed
        if distortion is None or (
            distortion.get("astrometric_rms_arcsec") is None
            and distortion.get("n_matched_stars") is None
        ):
            try:
                import re

                _log_rms = None
                _log_nstars = None
                _in_external_stats = False
                for line in log_content.splitlines():
                    if "Astrometric stats (external)" in line:
                        _in_external_stats = True
                        continue
                    if _in_external_stats and line.strip().startswith("Group"):
                        # Parse: Group  1:  0.291" 0.00752"   0.12       8 ...
                        # Strip "Group" prefix and colon, then extract numbers
                        line_clean = line.replace("Group", "").replace(":", "")
                        parts = line_clean.split()
                        vals = []
                        for p in parts:
                            p_clean = p.rstrip('"').strip()
                            try:
                                vals.append(float(p_clean))
                            except ValueError:
                                pass
                        # Expect: [group_num, dAXIS1, dAXIS2, chi2, nstars, ...]
                        if len(vals) >= 5:
                            _log_rms = float(np.sqrt(vals[1] ** 2 + vals[2] ** 2))
                            _log_nstars = int(vals[4])
                        _in_external_stats = False
                if _log_rms is not None or _log_nstars is not None:
                    self.logger.info(
                        'SCAMP log fallback: residual RMS=%.4f", matched stars=%d',
                        _log_rms if _log_rms is not None else -1,
                        _log_nstars if _log_nstars is not None else -1,
                    )
                    if distortion is None:
                        distortion = {
                            "distortion_coeffs": {},
                            "wcs_params": {},
                            "astrometric_rms_arcsec": _log_rms,
                            "n_matched_stars": _log_nstars,
                        }
                    else:
                        if distortion.get("astrometric_rms_arcsec") is None:
                            distortion["astrometric_rms_arcsec"] = _log_rms
                        if distortion.get("n_matched_stars") is None:
                            distortion["n_matched_stars"] = _log_nstars
            except Exception:
                pass

        # Map each input catalog stem to its output .head file.
        # SCAMP names .head files after the catalog stem (same as the FITS stem).
        head_files_found = list(Path(output_path).glob("*.head")) if output_path else []
        head_files_by_stem = {p.stem: str(p) for p in head_files_found}

        # Legacy single-catalog callers expect a "head_file" key.
        head_file = str(head_files_found[0]) if head_files_found else None

        return {
            "output_dir": str(output_path) if output_path else None,
            "xml_file": xml_file,
            "log_file": log_file,
            "head_file": head_file,
            "head_files_by_stem": head_files_by_stem,
            "distortion": distortion,
            "config": final_config,
        }

    def run_scamp_swarp(
        self,
        cat_path,
        ref_cat_path,
        image_path,
        out_dir,
        is_undersampled,
        fwhm_pixels,
        image_type,
        scamp_config,
        swarp_config,
        target_ra=None,
        target_dec=None,
    ):
        """Run SCAMP then SWarp to align an image to a reference.

        Args:
            cat_path: Path to SExtractor catalog for the image to align.
            ref_cat_path: Path to reference catalog.
            image_path: Path to the FITS image.
            out_dir: Output directory for alignment products.
            is_undersampled: Whether the image is undersampled.
            fwhm_pixels: FWHM in pixels.
            image_type: Type of image (e.g., 'science', 'reference').
            scamp_config: SCAMP configuration dict.
            swarp_config: SWarp configuration dict.
            target_ra: Optional target RA (degrees).
            target_dec: Optional target Dec (degrees).
        """
        scamp_res = self.run_scamp(
            catalog_paths=cat_path,
            reference_cat=ref_cat_path,
            output_dir=str(out_dir),
            config=scamp_config,
        )
        if scamp_res is None:
            self.logger.warning("SCAMP failed. Check logs for details.")
            return None
        head_file = Path(scamp_res.get("head_file", ""))

        if not head_file.exists() or head_file.stat().st_size == 0:
            self.logger.info(
                "SCAMP did not produce a valid .head file at %s", head_file
            )
            return None

        self.logger.debug("SCAMP produced .head file: %s", head_file)

        # SWarp looks for <stem>.head next to the input FITS to pick up the SCAMP WCS.
        # Copy the .head file to sit next to image_path so SWarp finds it automatically.
        image_head_dst = Path(image_path).with_suffix(".head")
        try:
            if head_file.resolve() != image_head_dst.resolve():
                shutil.copy2(str(head_file), str(image_head_dst))
                self.logger.info(
                    "Copied SCAMP .head to %s for SWarp to use.", image_head_dst
                )
            _normalize_head_file(image_head_dst)
        except Exception as _he:
            log_warning_from_exception(
                self.logger, f"Could not copy SCAMP .head next to {image_path}", _he
            )

        self.logger.debug("Running SWarp on %s", image_path)
        swarp_res = self.run_swarp(
            [str(image_path)],
            scamp_results=scamp_res,
            output_dir=str(out_dir),
            config=swarp_config,
        )
        if swarp_res is None:
            self.logger.warning("SWarp failed. Check logs for details.")
            return None
        aligned_image = swarp_res["corrected_image"]
        self.clean_image(Path(aligned_image))
        return aligned_image

    def undistort_image(
        self,
        fits_path: str,
        output_dir: Optional[str] = None,
        resampling_type: Optional[str] = None,
    ) -> Optional[str]:
        """Remove optical distortion (e.g. telescope flexure) via SCAMP + SWarp.

        Detects sources with SExtractor, fits a TPV distortion solution
        against GAIA-DR3 with SCAMP, then resamples onto a distortion-free
        grid (same centre, pixel scale and dimensions) with SWarp.  SCAMP
        retries with descending DISTORT_DEGREES when a solve fails - a
        degenerate solve ("Not a positive definite matrix" + chealpix
        crash) usually means the polynomial is over-parameterized for the
        matched geometry.

        Parameters
        ----------
        fits_path : str
            Science image to correct. Must carry a usable WCS - SCAMP
            needs it as the GAIA match seed.
        output_dir : str, optional
            Directory for intermediate products and the corrected FITS.
        resampling_type : str, optional
            SWarp RESAMPLING_TYPE. Defaults to
            ``wcs.correct_distortion_resampling_type`` then "LANCZOS3".

        Returns
        -------
        str or None
            Path to the corrected FITS, or None when correction is not
            possible. The caller keeps the original image in that case.
        """
        fits_path = str(fits_path)
        wcs_cfg = (
            self.input_yaml.get("wcs", {}) if isinstance(self.input_yaml, dict) else {}
        )
        resampling_type = str(
            resampling_type
            or wcs_cfg.get("correct_distortion_resampling_type", "LANCZOS3")
        )

        for exe in ("scamp", "swarp"):
            if not self._is_executable_available(exe):
                self.logger.warning(
                    "Distortion correction requested but '%s' is not on PATH; "
                    "keeping the original image.",
                    exe,
                )
                return None

        try:
            wcs_obj, pixel_scale, sci_head = self._extract_wcs_and_scale(fits_path)
        except Exception as e:
            log_warning_from_exception(
                self.logger, f"Could not read WCS from {fits_path}", e
            )
            return None
        if wcs_obj is None or not getattr(wcs_obj, "has_celestial", False):
            self.logger.warning(
                "Distortion correction: no usable WCS in %s (SCAMP needs a "
                "WCS seed); keeping the original image.",
                fits_path,
            )
            return None
        ny, nx = int(sci_head["NAXIS2"]), int(sci_head["NAXIS1"])

        out_dir = Path(output_dir) if output_dir else Path(mkdtemp(prefix="undistort_"))
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- SExtractor detection (SCAMP consumes the LDAC catalog) ---
        sex_dir = out_dir / "sextractor"
        sex_dir.mkdir(parents=True, exist_ok=True)
        try:
            from .run_sex import nan_filled_copy_for_detection

            det_path = str(nan_filled_copy_for_detection(fits_path, sex_dir))
        except Exception:
            det_path = fits_path
        try:
            sex_res = self.run_sextractor(
                det_path, output_dir=str(sex_dir), for_alignment=True
            )
        except Exception as e:
            log_warning_from_exception(
                self.logger, "Distortion correction: SExtractor failed", e
            )
            return None
        catalog_path = (sex_res or {}).get("catalog_path")
        catalog = (sex_res or {}).get("catalog")
        n_src = len(catalog) if catalog is not None else 0
        if not catalog_path or not Path(catalog_path).exists() or n_src < 8:
            self.logger.warning(
                "Distortion correction: only %d usable sources in %s; "
                "need >= 8 for a GAIA cross-match - keeping original image.",
                n_src,
                fits_path,
            )
            return None

        # Match the feasible distortion degree to the source count. The
        # detection count is a proxy for the GAIA match yield (typically
        # 50-80%), so the thresholds are conservative.
        want_degree = int(wcs_cfg.get("scamp_distort_degrees", 3) or 3)
        min_sources = {1: 12, 2: 100, 3: 180, 4: 300}
        degree = 1
        for d in range(min(want_degree, 4), 0, -1):
            if n_src >= min_sources.get(d, 999):
                degree = d
                break
        if degree < want_degree:
            self.logger.warning(
                "Distortion correction: only %d sources - reducing "
                "DISTORT_DEGREES %d -> %d.",
                n_src,
                want_degree,
                degree,
            )

        # SCAMP writes .head next to the catalog; output_dir must match the
        # catalog directory for run_scamp's .head glob to find it.  Retry
        # with descending DISTORT_DEGREES on failure - a degenerate solve
        # ("Not a positive definite matrix" + chealpix crash) usually means
        # the polynomial is over-parameterized for the matched geometry.
        scamp_res = None
        head_src = None
        for attempt_degree in range(degree, 0, -1):
            if attempt_degree < degree:
                self.logger.info(
                    "Distortion correction: retrying SCAMP with DISTORT_DEGREES=%d",
                    attempt_degree,
                )
            for stale_head in sex_dir.glob("*.head"):
                try:
                    stale_head.unlink()
                except OSError:
                    pass
            scamp_res = self.run_scamp(
                catalog_paths=catalog_path,
                reference_cat=None,  # GAIA-DR3
                output_dir=str(sex_dir),
                config={
                    "DISTORT_DEGREES": attempt_degree,
                    "CROSSID_RADIUS": "5.0",
                },
            )
            if scamp_res is None:
                continue
            head_src = Path(scamp_res.get("head_file") or "")
            if head_src.exists() and head_src.stat().st_size > 0:
                degree = attempt_degree
                break
        if (
            scamp_res is None
            or head_src is None
            or not head_src.exists()
            or head_src.stat().st_size == 0
        ):
            self.logger.warning(
                "Distortion correction: SCAMP failed at all distortion "
                "degrees - keeping original image."
            )
            return None
        dist = scamp_res.get("distortion") or {}
        self.logger.info(
            "Distortion correction: SCAMP matched %s sources, astrometric "
            "RMS %s arcsec (DISTORT_DEGREES=%d)",
            dist.get("n_matched_stars"),
            dist.get("astrometric_rms_arcsec"),
            degree,
        )

        # SWarp picks up the SCAMP WCS from <stem>.head next to the input.
        head_dst = Path(fits_path).with_suffix(".head")
        try:
            shutil.copy2(str(head_src), str(head_dst))
            _normalize_head_file(head_dst)
        except Exception as e:
            log_warning_from_exception(
                self.logger,
                f"Could not copy SCAMP .head next to {fits_path}",
                e,
            )
            return None

        # Resample onto the same grid: identical centre, pixel scale and
        # dimensions, only the distortion removed.
        _cx = (nx + 1) / 2.0
        _cy = (ny + 1) / 2.0
        center_ra, center_dec = wcs_obj.all_pix2world([_cx], [_cy], 1)
        swarp_dir = out_dir / "swarp"
        swarp_dir.mkdir(parents=True, exist_ok=True)
        try:
            swarp_res = self.run_swarp(
                [fits_path],
                scamp_results=scamp_res,
                output_dir=str(swarp_dir),
                config={
                    "CENTER_TYPE": "MANUAL",
                    "CENTER": f"{float(center_ra[0]):.8f},{float(center_dec[0]):.8f}",
                    "PIXELSCALE_TYPE": "MANUAL",
                    "PIXEL_SCALE": pixel_scale,
                    "IMAGE_SIZE": f"{nx},{ny}",
                    "RESAMPLING_TYPE": resampling_type,
                    "COMBINE": "Y",
                    "COMBINE_TYPE": "MEDIAN",
                    "OVERSAMPLING": 0,
                },
            )
        finally:
            try:
                head_dst.unlink(missing_ok=True)
            except OSError:
                pass
        if swarp_res is None:
            self.logger.warning(
                "Distortion correction: SWarp failed - keeping original image."
            )
            return None
        corrected = Path(swarp_res.get("corrected_image") or "")
        if not corrected.exists():
            self.logger.warning(
                "Distortion correction: SWarp output missing - keeping original image."
            )
            return None
        self.clean_image(corrected)

        # Sanity-check the resampled product before the caller adopts it.
        try:
            with fits.open(corrected) as hdul:
                cdata = hdul[0].data
            if cdata is None or cdata.shape != (ny, nx):
                raise ValueError(f"bad shape {getattr(cdata, 'shape', None)}")
            if not np.isfinite(cdata).any():
                raise ValueError("no finite pixels")
        except Exception as e:
            log_warning_from_exception(
                self.logger,
                f"Distortion correction: invalid SWarp output {corrected}",
                e,
            )
            return None

        self.logger.info(
            "Distortion correction: resampled %s -> %s",
            fits_path,
            corrected,
        )
        return str(corrected)

    def clean_image(self, path: Path):
        """Replace non-finite values (NaN/inf) in a FITS image with NaN.

        Note: exact zeros are NOT replaced - zero is a valid pixel value on
        background-subtracted images and replacing it with NaN would create
        artificial holes in the data that corrupt downstream subtraction.
        """
        with fits.open(path, mode="update") as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            data[~np.isfinite(data)] = np.nan
            hdul[0].data = data
            hdul.flush()

    # ------------------------------ Lifecycle -------------------------------
    def cleanup(self) -> None:
        """Remove all temporary directories created by this instance."""
        for temp_dir in list(self._temp_dirs):
            try:
                p = Path(temp_dir)
                if p.exists():
                    import shutil as _shutil

                    _shutil.rmtree(p)
            except Exception as e:
                self.logger.info(
                    f"Failed to remove temporary directory {temp_dir}: {e}"
                )
            finally:
                self._temp_dirs.discard(temp_dir)

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    # ------------------------- Matched sources (1<->1) -------------------------
    def filter_well_defined_positions(
        self, catalog: Table, max_position_error_arcsec: float = 3
    ) -> Table:
        """
        Keep only sources whose world-coordinate positional error is below
        the arcsec cut; poorly measured centroids degrade the astrometric fit.

        Parameters:
        - catalog: SExtractor catalog (astropy Table).
        - max_position_error_arcsec: Maximum allowed positional error in arcseconds.

        Returns:
        - filtered_catalog: Table with only sources that have well-defined positions.
        """
        good = np.ones(len(catalog), dtype=bool)
        if "ERRA_WORLD" in catalog.colnames and "ERRB_WORLD" in catalog.colnames:
            positional_error = (
                np.sqrt(catalog["ERRA_WORLD"] ** 2 + catalog["ERRB_WORLD"] ** 2) * 3600
            )
            good &= positional_error <= max_position_error_arcsec
        return catalog[good]

    def plot_matched_sources_side_by_side(
        self,
        sci_image_path: str,
        ref_image_path: str,
        sci_cat_path: str,
        ref_cat_path: str,
        output_plot_path: str = "Matched_Sources_Side_By_Side.png",
        label_color: Optional[str] = None,
        label_fontsize: int = 8,
        figsize: Optional[tuple] = None,
        cmap: str = "gray",
        draw_lines: bool = True,
        line_color: str = "#D94F4F",
        line_alpha: float = 0.5,
        line_width: float = 0.5,
        circle_radius_sci: float = 5.0,
        circle_radius_ref: float = 5.0,
        matched_circle_color: Optional[str] = None,
        unmatched_circle_color: Optional[str] = None,
        circle_alpha: float = 0.7,
        circle_edge_color: str = "none",
        circle_color: str = "none",
        circle_edge_width: float = 0.5,
        max_sources: int = 100,
        selection_mode: str = "uniform",  # "uniform", "random", or "first"
        random_seed: Optional[int] = 42,  # Seed for reproducible random selection
        scamp_matched_sources: Optional[
            dict
        ] = None,  # dict with sci_x/sci_y/ref_x/ref_y
        **imshow_kwargs,
    ):
        try:
            import gc

            gc.collect()

            with (
                fits.open(sci_cat_path) as sci_hdul,
                fits.open(ref_cat_path) as ref_hdul,
            ):
                sci_cat = Table(sci_hdul[2].data)
                ref_cat = Table(ref_hdul[2].data)
            with (
                fits.open(sci_image_path) as sci_hdul,
                fits.open(ref_image_path) as ref_hdul,
            ):
                sci_data = sci_hdul[0].data.astype(np.float32)
                ref_data = ref_hdul[0].data.astype(np.float32)
                sci_header = sci_hdul[0].header.copy()
                ref_header = ref_hdul[0].header.copy()
            rebin_scale = 1.0
            if sci_data.size > 5e6:
                from astropy.nddata import block_reduce

                sci_data = block_reduce(sci_data, block_size=(4, 4), func=np.mean)
                ref_data = block_reduce(ref_data, block_size=(4, 4), func=np.mean)
                rebin_scale = 0.25  # Coordinates must be scaled by 1/4
                logging.info(
                    "Rebinned images by 4x for display, coordinates will be scaled by %s",
                    rebin_scale,
                )

            from ..core.plotting_utils import apply_autophot_mplstyle, get_plot_color, autophot_sci_axes

            apply_autophot_mplstyle()

            # Palette defaults keep matched/unmatched semantics consistent
            # with plot.py (blue kept, red excluded); explicit kwargs still
            # override for external callers.
            if label_color is None:
                label_color = get_plot_color("match_label")
            if matched_circle_color is None:
                matched_circle_color = get_plot_color("matched")
            if unmatched_circle_color is None:
                unmatched_circle_color = get_plot_color("unmatched")

            # Equal-aspect panels shrink inside cells that do not match the
            # data aspect, so size the figure from the image shapes and give
            # each column a width proportional to its panel aspect. The
            # appended colorbars (fraction + pad) steal ~9% of each cell's
            # width, which cbar_overhead adds back.
            img_h1, img_w1 = sci_data.shape
            img_h2, img_w2 = ref_data.shape
            aspect1 = img_w1 / img_h1
            aspect2 = img_w2 / img_h2
            ax_h = 3.4
            cbar_overhead = 1.10
            left, right, bottom, top = 0.05, 0.98, 0.10, 0.80
            wspace = 0.05
            if figsize is None:
                from ..core.functions import fit_to_pagewidth

                fig_w = (
                    (aspect1 + aspect2)
                    * ax_h
                    * cbar_overhead
                    * (1 + wspace / 2)
                    / (right - left)
                )
                fig_h = ax_h / (top - bottom)
                figsize = fit_to_pagewidth(fig_w, fig_h)
            fig, (ax1, ax2) = plt.subplots(
                1,
                2,
                figsize=figsize,
                gridspec_kw={
                    "width_ratios": [aspect1, aspect2],
                    "wspace": wspace,
                },
            )
            fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
            zscale_sci = ZScaleInterval()
            zscale_ref = ZScaleInterval()
            vmin_sci, vmax_sci = zscale_sci.get_limits(sci_data)
            vmin_ref, vmax_ref = zscale_ref.get_limits(ref_data)
            cmap_img = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
            try:
                cmap_img = cmap_img.copy()
            except Exception:
                pass
            try:
                cmap_img = cmap_img.with_extremes(bad="none")
            except Exception:
                pass
            im1 = ax1.imshow(
                sci_data,
                cmap=cmap_img,
                vmin=vmin_sci,
                vmax=vmax_sci,
                **imshow_kwargs,
                origin="lower",
            )
            from ..core.plotting_utils import autophot_colorbar, overlay_mask_hatch

            overlay_mask_hatch(ax1, ~np.isfinite(np.asarray(sci_data)))
            ax1.set_title("Science Image")
            cbar1 = autophot_colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
            cbar1.set_label("Science [ADU]", fontsize=7)
            cbar1.ax.tick_params(labelsize=6)
            ax1.set_xlabel("X [Pixel]")
            ax1.set_ylabel("Y [Pixel]")
            im2 = ax2.imshow(
                ref_data,
                cmap=cmap_img,
                vmin=vmin_ref,
                vmax=vmax_ref,
                **imshow_kwargs,
                origin="lower",
            )
            overlay_mask_hatch(ax2, ~np.isfinite(np.asarray(ref_data)))
            cbar2 = autophot_colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
            cbar2.set_label("Reference [ADU]", fontsize=7)
            cbar2.ax.tick_params(labelsize=6)
            ax2.set_xlabel("X [Pixel]")
            # Panels share the same field y extent; repeat labels add clutter.
            ax2.set_ylabel("")
            ax2.tick_params(axis="y", labelleft=False)

            try:
                from ..analysis.match_footprint import draw_wcs_footprints

                draw_wcs_footprints(
                    ax1,
                    ax2,
                    sci_data.shape,
                    ref_data.shape,
                    sci_header,
                    ref_header,
                    display_scale=rebin_scale,
                )
            except Exception as _fp_err:
                logging.warning(
                    "Overlap footprint overlay skipped: %s", _fp_err
                )

            def int_to_label(i):
                if i < 26:
                    return chr(65 + i)
                else:
                    return f"{chr(65 + (i // 26) - 1)}{chr(65 + (i % 26))}"

            def select_sources_spatially(
                catalog,
                max_sources,
                image_shape,
                selection_mode="uniform",
                random_seed=42,
            ):
                """Pick up to max_sources for the overlay; uniform mode keeps
                spatial coverage so crowded fields stay readable."""
                if len(catalog) <= max_sources:
                    return catalog

                # Local RNG: np.random.seed() would reset the global state
                # and perturb every other stochastic consumer in the process.
                _rng = (
                    np.random.RandomState(random_seed)
                    if random_seed is not None
                    else np.random
                )

                valid_sources = []
                for row in catalog:
                    if "XWIN_IMAGE" in row.colnames and "YWIN_IMAGE" in row.colnames:
                        x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                        if np.isfinite(x) and np.isfinite(y):
                            valid_sources.append(row)

                if len(valid_sources) <= max_sources:
                    return valid_sources

                if selection_mode == "first":
                    # Original behavior: take first N sources
                    return valid_sources[:max_sources]
                elif selection_mode == "random":
                    # Random selection across entire image
                    _rng.shuffle(valid_sources)
                    return valid_sources[:max_sources]
                elif selection_mode == "uniform":
                    # True uniform spatial grid sampling - ensure coverage across entire image
                    img_h, img_w = image_shape

                    n_grid = int(np.ceil(np.sqrt(max_sources)))
                    grid_spacing_x = img_w / n_grid
                    grid_spacing_y = img_h / n_grid

                    selected_sources = []
                    grid_cells = {}

                    # SExtractor uses 1-based pixel coordinates; convert to 0-based
                    for source in valid_sources:
                        x, y = source["XWIN_IMAGE"] - 1.0, source["YWIN_IMAGE"] - 1.0
                        grid_x = min(int(x / grid_spacing_x), n_grid - 1)
                        grid_y = min(int(y / grid_spacing_y), n_grid - 1)
                        cell_key = (grid_x, grid_y)

                        if cell_key not in grid_cells:
                            grid_cells[cell_key] = []
                        grid_cells[cell_key].append(source)

                    # Create all possible grid cells (even empty ones)
                    all_grid_cells = [
                        (gx, gy) for gx in range(n_grid) for gy in range(n_grid)
                    ]

                    # One source per populated cell first - spreads coverage evenly
                    selected_count = 0
                    for cell_key in all_grid_cells:
                        if selected_count >= max_sources:
                            break

                        if cell_key in grid_cells and len(grid_cells[cell_key]) > 0:
                            _rng.shuffle(grid_cells[cell_key])
                            selected_sources.append(grid_cells[cell_key][0])
                            selected_count += 1

                    # If we still need more sources, fill remaining slots from populated cells
                    if selected_count < max_sources:
                        remaining_needed = max_sources - selected_count

                        remaining_sources = []
                        for cell_key in all_grid_cells:
                            if cell_key in grid_cells:
                                cell_sources = grid_cells[cell_key]
                                if (
                                    len(cell_sources) > 1
                                ):  # Skip the one we already took
                                    remaining_sources.extend(cell_sources[1:])

                        if remaining_sources:
                            _rng.shuffle(remaining_sources)
                            additional_needed = min(
                                remaining_needed, len(remaining_sources)
                            )
                            selected_sources.extend(
                                remaining_sources[:additional_needed]
                            )
                            selected_count += additional_needed

                    # If still not enough (sparse catalog), add from any available sources
                    if selected_count < max_sources:
                        remaining_needed = max_sources - selected_count
                        used_sources = set(selected_sources)
                        available_sources = [
                            s for s in valid_sources if s not in used_sources
                        ]

                        if available_sources:
                            _rng.shuffle(available_sources)
                            additional_needed = min(
                                remaining_needed, len(available_sources)
                            )
                            selected_sources.extend(
                                available_sources[:additional_needed]
                            )

                    return selected_sources[:max_sources]
                else:
                    # Default to uniform if invalid mode
                    return select_sources_spatially(
                        catalog, max_sources, image_shape, "uniform", random_seed
                    )

            # Track which overlay styles are actually drawn so the figure
            # legend only lists markers that appear.
            drew_matched = False
            drew_unmatched = False

            sci_positions = []
            sci_h, sci_w = sci_data.shape

            logging.info(
                "Selecting %s science sources using '%s' mode",
                max_sources,
                selection_mode,
            )
            sci_selected = select_sources_spatially(
                sci_cat, max_sources, (sci_h, sci_w), selection_mode, random_seed
            )
            for i, row in enumerate(sci_selected):
                if "XWIN_IMAGE" in row.colnames and "YWIN_IMAGE" in row.colnames:
                    x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                    # Scale coordinates if image was rebinned, then convert to 0-based
                    x_scaled = x * rebin_scale
                    y_scaled = y * rebin_scale
                    x_0based, y_0based = x_scaled - 1, y_scaled - 1

                    if not (0 <= x_0based < sci_w and 0 <= y_0based < sci_h):
                        logging.debug(
                            "Science source %s out of bounds: (%.1f, %.1f) vs image (%s, %s)",
                            i,
                            x_0based,
                            y_0based,
                            sci_w,
                            sci_h,
                        )
                        continue

                    sci_positions.append((x_0based, y_0based))
                    color = (
                        matched_circle_color
                        if "MATCH_ID" in row.colnames
                        else unmatched_circle_color
                    )
                    circle = Circle(
                        (x_0based, y_0based),
                        circle_radius_sci * rebin_scale,  # Scale circle radius too
                        facecolor=circle_color,
                        alpha=circle_alpha,
                        edgecolor=color,
                        linewidth=circle_edge_width,
                    )
                    ax1.add_patch(circle)
                    if "MATCH_ID" in row.colnames:
                        drew_matched = True
                    else:
                        drew_unmatched = True
                    ax1.text(
                        x_0based,
                        y_0based - circle_radius_sci * rebin_scale - 2,
                        int_to_label(i),
                        color=label_color,
                        fontsize=label_fontsize,
                        ha="center",
                        va="top",
                        path_effects=[
                            mpatheffects.withStroke(linewidth=1.2, foreground="white")
                        ],
                    )

            ref_positions = []
            ref_h, ref_w = ref_data.shape

            logging.info(
                "Selecting %s reference sources using '%s' mode",
                max_sources,
                selection_mode,
            )
            ref_selected = select_sources_spatially(
                ref_cat, max_sources, (ref_h, ref_w), selection_mode, random_seed
            )
            for i, row in enumerate(ref_selected):
                if "XWIN_IMAGE" in row.colnames and "YWIN_IMAGE" in row.colnames:
                    x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                    # Scale coordinates if image was rebinned, then convert to 0-based
                    x_scaled = x * rebin_scale
                    y_scaled = y * rebin_scale
                    x_0based, y_0based = x_scaled - 1, y_scaled - 1

                    if not (0 <= x_0based < ref_w and 0 <= y_0based < ref_h):
                        logging.debug(
                            "Reference source %s out of bounds: (%.1f, %.1f) vs image (%s, %s)",
                            i,
                            x_0based,
                            y_0based,
                            ref_w,
                            ref_h,
                        )
                        continue

                    ref_positions.append((x_0based, y_0based))
                    color = (
                        matched_circle_color
                        if "MATCH_ID" in row.colnames
                        else unmatched_circle_color
                    )
                    circle = Circle(
                        (x_0based, y_0based),
                        circle_radius_ref * rebin_scale,  # Scale circle radius too
                        facecolor=circle_color,
                        alpha=circle_alpha,
                        edgecolor=color,
                        linewidth=circle_edge_width,
                    )
                    ax2.add_patch(circle)
                    if "MATCH_ID" in row.colnames:
                        drew_matched = True
                    else:
                        drew_unmatched = True
                    ax2.text(
                        x_0based,
                        y_0based - circle_radius_ref * rebin_scale - 2,
                        int_to_label(i),
                        color=label_color,
                        fontsize=label_fontsize,
                        ha="center",
                        va="top",
                        path_effects=[
                            mpatheffects.withStroke(linewidth=1.2, foreground="white")
                        ],
                    )

            def plot_remaining_sources(
                ax,
                catalog,
                image_shape,
                rebin_scale,
                max_sources,
                selected_count,
                catalog_type="sources",
            ):
                """Mark unselected sources as small crosses so full coverage
                stays visible behind the labelled subset."""

                all_valid_sources = []
                for row in catalog:
                    if "XWIN_IMAGE" in row.colnames and "YWIN_IMAGE" in row.colnames:
                        x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                        if np.isfinite(x) and np.isfinite(y):
                            all_valid_sources.append(row)

                remaining_sources = len(all_valid_sources) - selected_count

                if remaining_sources > 0:
                    ax.text(
                        0.98,
                        0.98,
                        f"+{remaining_sources} more {catalog_type}",
                        transform=ax.transAxes,
                        fontsize=8,
                        ha="right",
                        va="top",
                        bbox=dict(
                            boxstyle="round,pad=0.3", facecolor="#8C9B97", alpha=0.7
                        ),
                        zorder=20,
                    )

                    img_h, img_w = image_shape
                    cross_size = 3 * rebin_scale

                    from matplotlib.collections import LineCollection

                    _cross_segs = []
                    for row in all_valid_sources[max_sources:]:
                        x, y = row["XWIN_IMAGE"], row["YWIN_IMAGE"]
                        # Scale coordinates if image was rebinned, then convert to 0-based
                        x_scaled = x * rebin_scale
                        y_scaled = y * rebin_scale
                        x_0based, y_0based = x_scaled - 1, y_scaled - 1

                        if not (0 <= x_0based < img_w and 0 <= y_0based < img_h):
                            continue

                        _cross_segs.append(
                            (
                                (x_0based - cross_size, y_0based),
                                (x_0based + cross_size, y_0based),
                            )
                        )
                        _cross_segs.append(
                            (
                                (x_0based, y_0based - cross_size),
                                (x_0based, y_0based + cross_size),
                            )
                        )
                    if _cross_segs:
                        ax.add_collection(
                            LineCollection(
                                _cross_segs,
                                colors=get_plot_color("unmatched"),
                                linewidths=0.5,
                                alpha=0.6,
                                zorder=3,
                            )
                        )

                return remaining_sources

            # Overlay the sources SCAMP actually used (green squares) on both panels
            if scamp_matched_sources is not None:
                from matplotlib.collections import PatchCollection
                from matplotlib.patches import Rectangle as MplRect

                _scamp_color = get_plot_color("scamp_matched")
                _sq_size = max(circle_radius_sci, circle_radius_ref) * rebin_scale
                _sq_half = _sq_size / 2.0
                _sci_rects = [
                    MplRect(
                        (sx * rebin_scale - _sq_half, sy * rebin_scale - _sq_half),
                        _sq_size,
                        _sq_size,
                    )
                    for sx, sy in zip(
                        scamp_matched_sources.get("sci_x", []),
                        scamp_matched_sources.get("sci_y", []),
                    )
                    if np.isfinite(sx) and np.isfinite(sy)
                ]
                if _sci_rects:
                    ax1.add_collection(
                        PatchCollection(
                            _sci_rects,
                            edgecolor=_scamp_color,
                            facecolor="none",
                            linewidth=1.0,
                            linestyle="-",
                            zorder=6,
                        )
                    )
                _ref_rects = [
                    MplRect(
                        (rx * rebin_scale - _sq_half, ry * rebin_scale - _sq_half),
                        _sq_size,
                        _sq_size,
                    )
                    for rx, ry in zip(
                        scamp_matched_sources.get("ref_x", []),
                        scamp_matched_sources.get("ref_y", []),
                    )
                    if np.isfinite(rx) and np.isfinite(ry)
                ]
                if _ref_rects:
                    ax2.add_collection(
                        PatchCollection(
                            _ref_rects,
                            edgecolor=_scamp_color,
                            facecolor="none",
                            linewidth=1.0,
                            linestyle="-",
                            zorder=6,
                        )
                    )
                from matplotlib.lines import Line2D as _L2

                _scamp_handle = _L2(
                    [0],
                    [0],
                    marker="s",
                    color=_scamp_color,
                    markerfacecolor="none",
                    markersize=6,
                    linestyle="None",
                    label="SCAMP matched",
                )
                handles, labels = ax1.get_legend_handles_labels()
                handles.append(_scamp_handle)
                labels.append("SCAMP matched")
                _leg = ax1.legend(
                    handles,
                    labels,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.0),
                    frameon=True,
                    facecolor=get_plot_color("legend_facecolor"),
                    edgecolor=get_plot_color("legend_edgecolor"),
                    framealpha=0.9,
                    handlelength=1.5,
                    handletextpad=0.5,
                    ncol=3,
                )
                _leg.set_zorder(20)

            sci_remaining = plot_remaining_sources(
                ax1,
                sci_cat,
                (sci_h, sci_w),
                rebin_scale,
                max_sources,
                len(sci_selected),
                "science sources",
            )

            ref_remaining = plot_remaining_sources(
                ax2,
                ref_cat,
                (ref_h, ref_w),
                rebin_scale,
                max_sources,
                len(ref_selected),
                "reference sources",
            )

            total_sources_sci = len(
                [
                    row
                    for row in sci_cat
                    if "XWIN_IMAGE" in row.colnames
                    and "YWIN_IMAGE" in row.colnames
                    and np.isfinite(row["XWIN_IMAGE"])
                    and np.isfinite(row["YWIN_IMAGE"])
                ]
            )
            total_sources_ref = len(
                [
                    row
                    for row in ref_cat
                    if "XWIN_IMAGE" in row.colnames
                    and "YWIN_IMAGE" in row.colnames
                    and np.isfinite(row["XWIN_IMAGE"])
                    and np.isfinite(row["YWIN_IMAGE"])
                ]
            )

            logging.debug(
                "Science: %s plotted + %s crosses = %s total",
                len(sci_selected),
                sci_remaining,
                total_sources_sci,
            )
            logging.debug(
                "Reference: %s plotted + %s crosses = %s total",
                len(ref_selected),
                ref_remaining,
                total_sources_ref,
            )
            logging.debug(
                "Plotted %s science and %s reference sources within image bounds",
                len(sci_positions),
                len(ref_positions),
            )

            # Identify the overlay markers once at figure level; the
            # per-source letter labels already identify individual circles,
            # and SCAMP squares have their own panel legend above.
            from matplotlib.lines import Line2D

            handles = []
            if drew_matched:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        markersize=6,
                        color=matched_circle_color,
                        markerfacecolor="none",
                        markeredgecolor=matched_circle_color,
                        label="Matched source",
                    )
                )
            if drew_unmatched:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        markersize=6,
                        color=unmatched_circle_color,
                        markerfacecolor="none",
                        markeredgecolor=unmatched_circle_color,
                        label="Unmatched source",
                    )
                )
            if (sci_remaining or 0) > 0 or (ref_remaining or 0) > 0:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="+",
                        linestyle="None",
                        markersize=6,
                        color=get_plot_color("unmatched"),
                        label="Additional sources",
                    )
                )
            if handles:
                fig.legend(
                    handles=handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.0),
                    ncol=len(handles),
                    fontsize=8,
                    frameon=False,
                )

            autophot_sci_axes(fig)
            fig.savefig(
                output_plot_path,
                dpi=150,
                bbox_inches="tight",
                facecolor=get_plot_color("figure_facecolor"),
            )
            plt.close(fig)
            gc.collect()
        except Exception as e:
            import traceback

            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.basename(exc_tb.tb_frame.f_code.co_filename)
            lineno = exc_tb.tb_lineno
            logging.debug(
                "Issue creating side by side plot: %s:%d: %s\n%s",
                fname,
                lineno,
                e,
                traceback.format_exc(),
            )

    def _filter_sci_to_ref_counterparts(
        self,
        sci_cat_path: str,
        ref_cat_path: str,
        match_radius_arcsec: float = 5.0,
    ) -> int:
        """
        Filter the science catalog to only keep sources that have a counterpart
        in the reference catalog within *match_radius_arcsec*.

        This removes spurious/ghost sources from badly stacked science images
        that would otherwise corrupt SCAMP's astrometric solution.  The
        reference catalog is the trusted truth: if a science detection has no
        real counterpart in the reference, it is likely an artifact.

        Parameters
        ----------
        sci_cat_path : str
            Path to the science FITS-LDAC catalog (modified in-place).
        ref_cat_path : str
            Path to the reference FITS-LDAC catalog (read-only).
        match_radius_arcsec : float
            Maximum separation for a science source to be considered as having
            a reference counterpart.

        Returns
        -------
        int
            Number of science sources remaining after filtering.
        """
        try:
            with fits.open(sci_cat_path) as hs, fits.open(ref_cat_path) as hr:
                sci_tab = Table(hs[2].data)
                sci_hdr = hs[2].header
                ref_tab = Table(hr[2].data)

            if len(sci_tab) == 0 or len(ref_tab) == 0:
                return len(sci_tab)

            def _get_ra_dec(tbl):
                for ra_col, dec_col in [
                    ("XWIN_WORLD", "YWIN_WORLD"),
                    ("X_WORLD", "Y_WORLD"),
                    ("ALPHA_J2000", "DELTA_J2000"),
                ]:
                    if ra_col in tbl.colnames and dec_col in tbl.colnames:
                        return np.asarray(tbl[ra_col], float), np.asarray(
                            tbl[dec_col], float
                        )
                return None, None

            sci_ra, sci_dec = _get_ra_dec(sci_tab)
            ref_ra, ref_dec = _get_ra_dec(ref_tab)

            if sci_ra is None or ref_ra is None:
                self.logger.warning(
                    "[sci-to-ref filter] No WCS coordinates found in catalogs; skipping."
                )
                return len(sci_tab)

            sci_coords = SkyCoord(sci_ra * u.deg, sci_dec * u.deg)
            ref_coords = SkyCoord(ref_ra * u.deg, ref_dec * u.deg)

            idx_ref, d2d, _ = sci_coords.match_to_catalog_sky(ref_coords)
            sep_arcsec = d2d.to(u.arcsec).value

            has_counterpart = sep_arcsec <= match_radius_arcsec
            n_before = len(sci_tab)
            n_after = int(has_counterpart.sum())
            n_dropped = n_before - n_after

            if n_dropped > 0:
                if n_after == 0:
                    # Every science source lacks a counterpart within the
                    # radius - this indicates a large WCS offset or a
                    # degenerate catalog, not 100% ghosts.  Writing an empty
                    # table here would silently give SCAMP an empty
                    # astrometric reference, so leave the catalog untouched
                    # and report n_before (unchanged).
                    self.logger.warning(
                        "[sci-to-ref filter] All %d science sources lack a "
                        'reference counterpart within %.1f"; refusing to '
                        "empty the catalog (likely a large WCS offset).",
                        n_before,
                        match_radius_arcsec,
                    )
                    return n_before
                sci_filtered = sci_tab[has_counterpart]
                with fits.open(sci_cat_path, mode="update") as hdul:
                    hdul[2].data = sci_filtered.as_array()
                    hdul.flush()
                self.logger.info(
                    "[sci-to-ref filter] Dropped %d/%d science sources with no "
                    'reference counterpart within %.1f" (remaining: %d). '
                    "These are likely ghost/stacking artifacts.",
                    n_dropped,
                    n_before,
                    match_radius_arcsec,
                    n_after,
                )
            else:
                self.logger.debug(
                    "[sci-to-ref filter] All %d science sources have reference "
                    'counterparts within %.1f".',
                    n_before,
                    match_radius_arcsec,
                )

            return n_after

        except Exception as e:
            self.logger.warning(
                "[sci-to-ref filter] Failed (non-fatal): %s. "
                "Proceeding with full science catalog.",
                e,
            )
            return -1

    def filter_matched_sources(
        self,
        sci_cat_path: str,
        ref_cat_path: str,
        match_radius_arcsec: float = 5.0,
        nmax: int = 1e6,
        sci_image_path: str = None,
        ref_image_path: str = None,
    ) -> tuple[int, float]:
        """
        Cross-match the two catalogs into 1-to-1 tables sharing a MATCH_ID,
        adding MAG_APER/MAGERR_APER/SNR_APER columns.

        The SNR match cut adapts to field density (2.0, relaxed to 1.5 then
        1.0 for sparse fields) so SCAMP gets as many matches as possible.
        With >=50 matches, a slope-constrained RANSAC on the mag-mag
        relation rejects mismatched pairs; nmax triggers spatial
        downsampling for very large match counts.

        Returns the number of matched sources and the match radius used.
        """
        if not all([sci_cat_path, ref_cat_path, sci_image_path, ref_image_path]):
            raise ValueError(
                "All paths (sci_cat_path, ref_cat_path, sci_image_path, ref_image_path) are required."
            )
        nmax = int(nmax)
        if nmax <= 0:
            raise ValueError("nmax must be positive.")

        def read_ldac(path: str) -> tuple[Table, fits.Header]:
            """Return the catalog table and header from HDU 2 (FITS_LDAC layout)."""
            with fits.open(path) as hdul:
                return Table(hdul[2].data), hdul[2].header

        def write_ldac(path: str, table: Table, header: fits.Header) -> None:
            """Replace the HDU-2 catalog table in place (FITS_LDAC layout)."""
            with fits.open(path, mode="update") as hdul:
                hdul[2].data = table.as_array()
                hdul.flush()

        class ConstrainedSlopeRegressor(BaseEstimator, RegressorMixin):
            """Linear fit with a soft slope penalty.

            The sci/ref mag-mag relation should stay at slope 1 modulo the
            zeropoint offset; the penalty stops RANSAC fitting a spurious
            slope to a contaminated match set.
            """

            def __init__(
                self, slope_constraint: float = 1.0, slope_tolerance: float = 0.0
            ):
                self.slope_constraint = slope_constraint
                self.slope_tolerance = slope_tolerance

            def fit(self, X, y):
                X, y = check_X_y(X, y)

                def loss(params):
                    slope, intercept = params
                    pred = slope * X.flatten() + intercept
                    mse = np.mean((y - pred) ** 2)
                    penalty = 100 * max(
                        0, abs(slope - self.slope_constraint) - self.slope_tolerance
                    )
                    return mse + penalty

                init = [1.0, float(np.mean(y) - np.mean(X))]
                result = minimize(loss, init, method="L-BFGS-B")
                self.slope_, self.intercept_ = result.x
                return self

            def predict(self, X):
                check_is_fitted(self)
                X = check_array(X)
                return self.slope_ * X.flatten() + self.intercept_

        sci_cat, sci_header = read_ldac(sci_cat_path)
        ref_cat, ref_header = read_ldac(ref_cat_path)

        # Initialize intercept before conditional blocks to prevent NameError
        intercept = None

        def add_mag_snr_aper(tbl: Table, use_magauto: bool = True) -> Table:
            """
            Add magnitude, magnitude error, and SNR columns.
            Optionally use MAG_AUTO, MAGERR_AUTO, and SNR_WIN if use_magauto is True.
            """
            if use_magauto and "MAG_AUTO" in tbl.colnames:
                mag = np.array(tbl["MAG_AUTO"], float)
                magerr = (
                    np.array(tbl["MAGERR_AUTO"], float)
                    if "MAGERR_AUTO" in tbl.colnames
                    else 0.02
                )
                if "SNR_WIN" in tbl.colnames:
                    snr = np.array(tbl["SNR_WIN"], float)
                elif "FLUX_AUTO" in tbl.colnames and "FLUXERR_AUTO" in tbl.colnames:
                    _flux = np.abs(np.array(tbl["FLUX_AUTO"], float))
                    _flux_err = np.array(tbl["FLUXERR_AUTO"], float)
                    snr = np.where(_flux_err > 0, _flux / _flux_err, 0.0)
                else:
                    # Missing SNR must not silently discard every source.
                    self.logger.warning(
                        "SNR_WIN missing from a SExtractor MAG_AUTO catalog; "
                        "no SNR-derived filtering possible for this table."
                    )
                    snr = 1.0
                tbl["MAG_APER"], tbl["MAGERR_APER"], tbl["SNR_APER"] = mag, magerr, snr
            elif "FLUX_APER" in tbl.colnames:
                flux = np.array(tbl["FLUX_APER"], float)
                flux_err = (
                    np.array(tbl["FLUXERR_APER"], float)
                    if "FLUXERR_APER" in tbl.colnames
                    else np.sqrt(np.abs(flux))
                )
                mag = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)
                magerr = np.where(
                    (flux > 0) & (flux_err > 0),
                    2.5 / np.log(10) * (flux_err / flux),
                    np.nan,
                )
                snr = np.where(flux_err > 0, np.abs(flux) / flux_err, 0.0)
                tbl["MAG_APER"], tbl["MAGERR_APER"], tbl["SNR_APER"] = mag, magerr, snr
            else:
                tbl["MAG_APER"], tbl["MAGERR_APER"], tbl["SNR_APER"] = (
                    np.nan,
                    np.nan,
                    0.0,
                )
            return tbl

        sci_cat = add_mag_snr_aper(sci_cat)
        ref_cat = add_mag_snr_aper(ref_cat)
        # SNR cut for matching: use 2.0 for alignment (lower than photometry's 3.0)
        # to retain fainter sources in sparse fields. If very few sources pass,
        # fall back to 1.5 to maximize match count for SCAMP.  For extremely
        # sparse fields (< 3 sources at SNR 1.5), lower to 1.0 to use every
        # available detection - SCAMP's own outlier rejection discards
        # spurious low-SNR matches better than a hard pre-filter.
        _snr_match_thresh = 2.0
        sci_mask = sci_cat["SNR_APER"] >= _snr_match_thresh
        ref_mask = ref_cat["SNR_APER"] >= _snr_match_thresh
        sci_cat_filtered = sci_cat[sci_mask]
        ref_cat_filtered = ref_cat[ref_mask]
        if len(sci_cat_filtered) < 10 or len(ref_cat_filtered) < 10:
            _snr_match_thresh = 1.5
            sci_mask = sci_cat["SNR_APER"] >= _snr_match_thresh
            ref_mask = ref_cat["SNR_APER"] >= _snr_match_thresh
            sci_cat_filtered = sci_cat[sci_mask]
            ref_cat_filtered = ref_cat[ref_mask]
            self.logger.info(
                "Sparse field: lowered SNR match threshold to %.1f "
                "(%d sci / %d ref sources).",
                _snr_match_thresh,
                len(sci_cat_filtered),
                len(ref_cat_filtered),
            )
        if (
            len(sci_cat_filtered) < 3 or len(ref_cat_filtered) < 3
        ) and _snr_match_thresh > 1.0:
            _snr_match_thresh = 1.0
            sci_mask = sci_cat["SNR_APER"] >= _snr_match_thresh
            ref_mask = ref_cat["SNR_APER"] >= _snr_match_thresh
            sci_cat_filtered = sci_cat[sci_mask]
            ref_cat_filtered = ref_cat[ref_mask]
            self.logger.info(
                "Extreme sparse field: lowered SNR match threshold to %.1f "
                "(%d sci / %d ref sources).",
                _snr_match_thresh,
                len(sci_cat_filtered),
                len(ref_cat_filtered),
            )
        if len(sci_cat_filtered) == 0 or len(ref_cat_filtered) == 0:
            sci_cat_filtered["MATCH_ID"] = np.arange(len(sci_cat_filtered), dtype=int)
            ref_cat_filtered["MATCH_ID"] = np.arange(len(ref_cat_filtered), dtype=int)
            write_ldac(sci_cat_path, sci_cat_filtered, sci_header)
            write_ldac(ref_cat_path, ref_cat_filtered, ref_header)
            return 0, match_radius_arcsec

        def get_xy(
            tbl: Table,
            prefer_win: bool = True,
            input_origin: int = 1,
            output_origin: int = 1,
        ) -> tuple[np.ndarray, np.ndarray, str]:
            """Return (x, y) arrays, preferring XWIN/YWIN windowed centroids
            (more accurate than isophotal X/Y_IMAGE); handles the 1-based
            FITS vs 0-based numpy origin conversion."""
            if (
                prefer_win
                and "XWIN_IMAGE" in tbl.colnames
                and "YWIN_IMAGE" in tbl.colnames
            ):
                x, y = tbl["XWIN_IMAGE"], tbl["YWIN_IMAGE"]
                coord_type = "WIN"
            elif "X_IMAGE" in tbl.colnames and "Y_IMAGE" in tbl.colnames:
                x, y = tbl["X_IMAGE"], tbl["Y_IMAGE"]
                coord_type = "ISO"
            else:
                raise ValueError(
                    "Neither XWIN_IMAGE/YWIN_IMAGE nor X_IMAGE/Y_IMAGE found in catalog."
                )
            if input_origin != output_origin:
                offset = input_origin - output_origin
                x = x - offset
                y = y - offset
            return x, y, coord_type

        sci_x, sci_y, sci_coord_type = get_xy(
            sci_cat_filtered, prefer_win=True, input_origin=1, output_origin=1
        )
        ref_x, ref_y, ref_coord_type = get_xy(
            ref_cat_filtered, prefer_win=True, input_origin=1, output_origin=1
        )

        def get_ra_dec(tbl: Table) -> tuple:
            if "XWIN_WORLD" in tbl.colnames and "YWIN_WORLD" in tbl.colnames:
                return tbl["XWIN_WORLD"], tbl["YWIN_WORLD"]
            if "X_WORLD" in tbl.colnames and "Y_WORLD" in tbl.colnames:
                return tbl["X_WORLD"], tbl["Y_WORLD"]
            raise ValueError(
                "Neither XWIN_WORLD/YWIN_WORLD nor X_WORLD/Y_WORLD found in catalog."
            )

        sci_ra, sci_dec = get_ra_dec(sci_cat_filtered)
        ref_ra, ref_dec = get_ra_dec(ref_cat_filtered)
        sci_coords = SkyCoord(sci_ra * u.deg, sci_dec * u.deg)
        ref_coords = SkyCoord(ref_ra * u.deg, ref_dec * u.deg)
        idx_sci, idx_ref, _, _ = search_around_sky(
            sci_coords, ref_coords, match_radius_arcsec * u.arcsec
        )
        best_pairs, used_ref = {}, set()
        for si, ri in zip(idx_sci, idx_ref):
            dist = sci_coords[si].separation(ref_coords[ri]).arcsec
            if si not in best_pairs or dist < best_pairs[si][1]:
                best_pairs[si] = (ri, dist)
        final_pairs = []
        for si, (ri, dist) in best_pairs.items():
            if ri not in used_ref and dist <= match_radius_arcsec:
                final_pairs.append((si, ri))
                used_ref.add(ri)
        if final_pairs:
            sci_idx, ref_idx = map(np.array, zip(*final_pairs))
            sci_cat_matched = sci_cat_filtered[sci_idx]
            ref_cat_matched = ref_cat_filtered[ref_idx]
            match_id = np.arange(len(sci_cat_matched), dtype=int)
            sci_cat_matched["MATCH_ID"] = match_id
            ref_cat_matched["MATCH_ID"] = match_id
        else:
            sci_cat_matched = sci_cat_filtered[:0]
            ref_cat_matched = ref_cat_filtered[:0]
            sci_cat_matched["MATCH_ID"] = np.array([], dtype=int)
            ref_cat_matched["MATCH_ID"] = np.array([], dtype=int)
        # RANSAC mag filter needs >= 50 matches; below that it over-filters
        if len(sci_cat_matched) >= 50:
            sci_mag = np.array(sci_cat_matched["MAG_APER"], dtype=float)
            ref_mag = np.array(ref_cat_matched["MAG_APER"], dtype=float)
            valid = np.isfinite(sci_mag) & np.isfinite(ref_mag)
            if np.sum(valid) >= 10:
                sci_mag_clean = sci_mag[valid]
                ref_mag_clean = ref_mag[valid]
                intercept = None
                try:
                    # residual_threshold=2.0 mag tolerates differing zero points
                    ransac = RANSACRegressor(
                        estimator=ConstrainedSlopeRegressor(
                            slope_constraint=1.0, slope_tolerance=0.0
                        ),
                        residual_threshold=2.0,
                        max_trials=500,
                        min_samples=2,
                    )
                    ransac.fit(ref_mag_clean.reshape(-1, 1), sci_mag_clean)
                    intercept = ransac.estimator_.intercept_
                    inlier_mask_clean = ransac.inlier_mask_

                    if inlier_mask_clean.any():
                        inliers = np.zeros(len(sci_cat_matched), dtype=bool)
                        inliers[valid] = inlier_mask_clean
                        sci_cat_matched = sci_cat_matched[inliers]
                        ref_cat_matched = ref_cat_matched[inliers]
                        match_id = np.arange(len(sci_cat_matched), dtype=int)
                        sci_cat_matched["MATCH_ID"] = match_id
                        ref_cat_matched["MATCH_ID"] = match_id
                        self.logger.info(
                            f"RANSAC mag filter kept {len(sci_cat_matched)} sources, zp={intercept:.3f} mag"
                        )
                except Exception as exc:
                    self.logger.warning("RANSAC regression failed: %s", exc)
                    # Median fallback when RANSAC fails
                    median_diff = np.median(sci_mag_clean - ref_mag_clean)
                    intercept = median_diff
                    inlier_mask_clean = (
                        np.abs((sci_mag_clean - ref_mag_clean) - median_diff) < 1.0
                    )
                    if inlier_mask_clean.any():
                        inliers = np.zeros(len(sci_cat_matched), dtype=bool)
                        inliers[valid] = inlier_mask_clean
                        sci_cat_matched = sci_cat_matched[inliers]
                        ref_cat_matched = ref_cat_matched[inliers]
                        match_id = np.arange(len(sci_cat_matched), dtype=int)
                        sci_cat_matched["MATCH_ID"] = match_id
                        ref_cat_matched["MATCH_ID"] = match_id
                        self.logger.info(
                            f"Median fallback kept {len(sci_cat_matched)} sources"
                        )
        else:
            self.logger.info(
                f"Skipping RANSAC mag filter (only {len(sci_cat_matched)} initial matches < 50 threshold)"
            )
            sci_mag = np.array(sci_cat_matched["MAG_APER"], dtype=float)
            ref_mag = np.array(ref_cat_matched["MAG_APER"], dtype=float)
            valid = np.isfinite(sci_mag) & np.isfinite(ref_mag)
            if np.sum(valid) >= 2:
                intercept = np.median(sci_mag[valid] - ref_mag[valid])
            else:
                intercept = None
        if len(sci_cat_matched) >= 5 and intercept is not None:
            from ..core.functions import set_size
            from ..core.plotting_utils import (
                apply_autophot_mplstyle,
                get_ransac_color,
                get_marker_size,
                get_alpha,
                get_line_width,
                ransac_grid,
                ransac_savefig,
                ransac_legend_top_outside,
                set_mag_axes_inverted_xy,
                get_plot_ext,
            )

            apply_autophot_mplstyle()
            fig, ax = plt.subplots(figsize=set_size(540, 1))
            sci_mag = np.array(sci_cat_matched["MAG_APER"], dtype=float)
            ref_mag = np.array(ref_cat_matched["MAG_APER"], dtype=float)
            ax.errorbar(
                ref_mag,
                sci_mag,
                xerr=np.array(ref_cat_matched["MAGERR_APER"], dtype=float),
                yerr=np.array(sci_cat_matched["MAGERR_APER"], dtype=float),
                fmt="o",
                markersize=get_marker_size("medium"),
                color=get_ransac_color("alignment"),
                ecolor="#8C9B97",
                elinewidth=0.5,
                capsize=get_marker_size("medium") / 4,
                alpha=get_alpha("dark"),
                label=f"Matched [{len(sci_cat_matched)}]",
            )
            x_fit = np.linspace(np.nanmin(ref_mag), np.nanmax(ref_mag), 100)
            y_fit = x_fit + intercept
            residuals = sci_mag - (ref_mag + intercept)
            intercept_error = np.std(residuals) / np.sqrt(len(sci_mag))
            ax.fill_between(
                x_fit,
                y_fit - intercept_error,
                y_fit + intercept_error,
                color=get_ransac_color("error_band"),
                alpha=get_alpha("very_light"),
            )
            ax.plot(
                x_fit,
                y_fit,
                color=get_ransac_color("fit"),
                linestyle="--",
                lw=get_line_width("medium"),
                label=f"Fit: slope=1, intercept={intercept:.3f}",
            )
            ax.set_xlabel(r"Reference Instrumental Magnitude [mag]")
            ax.set_ylabel(r"Science Instrumental Magnitude [mag]")
            ransac_legend_top_outside(ax, ncol=2)
            ransac_grid(ax)
            set_mag_axes_inverted_xy(ax)
            _ext = get_plot_ext(self.input_yaml)
            ransac_savefig(
                fig,
                str(
                    Path(sci_cat_path).parent
                    / f"Mag_Fit_{Path(sci_cat_path).stem}{_ext}"
                ),
            )
            plt.close(fig)

        # --- Spatial distribution diagnostic ---
        # Previously, this section spatially thinned matched sources to prevent
        # clustered regions from dominating SCAMP's polynomial fit.  However,
        # SCAMP receives the FULL (pre-filtering) catalogs via the backup paths
        # (sci_catalog_scamp_backup / ref_catalog_scamp_backup), so the thinning
        # had no effect on SCAMP.  It only reduced the catalog written to disk,
        # which is used by AstroAlign control points - where MORE sources is
        # better (aafitrans/AstroAlign have their own RANSAC matcher that
        # handles clustered inputs).
        #
        # We now keep ALL matched sources in the written catalog and only log
        # the spatial distribution as a diagnostic.  The nmax downsampling below
        # (which is itself spatially uniform) handles the case of extremely
        # large match counts.
        _n_pre_spatial = len(sci_cat_matched)
        if _n_pre_spatial >= 10:
            _uni_x, _uni_y, _ = get_xy(
                sci_cat_matched, prefer_win=True, input_origin=1, output_origin=1
            )
            _n_bins = max(2, min(5, int(np.sqrt(_n_pre_spatial / 2.5))))
            _cells = _n_bins * _n_bins
            _avg_per_cell = _n_pre_spatial / _cells
            _x_edges = np.linspace(np.min(_uni_x), np.max(_uni_x), _n_bins + 1)
            _y_edges = np.linspace(np.min(_uni_y), np.max(_uni_y), _n_bins + 1)
            _cell_counts = []
            for _i in range(_n_bins):
                for _j in range(_n_bins):
                    _m = (
                        (_uni_x >= _x_edges[_i])
                        & (_uni_x < _x_edges[_i + 1])
                        & (_uni_y >= _y_edges[_j])
                        & (_uni_y < _y_edges[_j + 1])
                    )
                    _cell_counts.append(int(_m.sum()))
            _max_cell = max(_cell_counts) if _cell_counts else 0
            _min_cell = min(_cell_counts) if _cell_counts else 0
            if _max_cell > _avg_per_cell * 3:
                self.logger.info(
                    "Spatial distribution: %dx%d grid, avg=%.1f/cell, "
                    "range=%d-%d/cell (some clustering present, "
                    "keeping all %d sources for maximum alignment coverage)",
                    _n_bins,
                    _n_bins,
                    _avg_per_cell,
                    _min_cell,
                    _max_cell,
                    _n_pre_spatial,
                )

        if len(sci_cat_matched) > nmax:
            n_bins = int(np.sqrt(nmax))
            spp = max(1, nmax // (n_bins**2))
            sci_x_bin, sci_y_bin, _ = get_xy(
                sci_cat_matched, prefer_win=True, input_origin=1, output_origin=1
            )
            x_bins = np.linspace(np.min(sci_x_bin), np.max(sci_x_bin), n_bins + 1)
            y_bins = np.linspace(np.min(sci_y_bin), np.max(sci_y_bin), n_bins + 1)
            sel = []
            for i in range(n_bins):
                for j in range(n_bins):
                    m = (
                        (sci_x_bin >= x_bins[i])
                        & (sci_x_bin < x_bins[i + 1])
                        & (sci_y_bin >= y_bins[j])
                        & (sci_y_bin < y_bins[j + 1])
                    )
                    idx = np.where(m)[0]
                    if idx.size:
                        snr_vals = sci_cat_matched["SNR_APER"][idx]
                        idx_sorted = idx[np.argsort(snr_vals)[::-1]]
                        sel.extend(idx_sorted[:spp])
            sel = np.array(sorted(set(sel)), dtype=int)[:nmax]
            sci_cat_matched = sci_cat_matched[sel]
            ref_cat_matched = ref_cat_matched[sel]
            match_id = np.arange(len(sci_cat_matched), dtype=int)
            sci_cat_matched["MATCH_ID"] = match_id
            ref_cat_matched["MATCH_ID"] = match_id
        write_ldac(sci_cat_path, sci_cat_matched, sci_header)
        write_ldac(ref_cat_path, ref_cat_matched, ref_header)
        self.logger.info(
            f"Final matched sources: {len(sci_cat_matched)} "
            f"(pre-spatial-diagnostic: {_n_pre_spatial}), "
            f"match radius={match_radius_arcsec:.1f} arcsec"
        )
        # Return the full matched count so the alignment gate sees the true
        # number of matched sources.  All matched sources are retained in the
        # written catalog (no spatial thinning) to maximize alignment coverage
        # for AstroAlign and any downstream consumer.
        return _n_pre_spatial, match_radius_arcsec

    def _estimate_wcs_offset_from_headers(
        self,
        sci_image_path: str,
        ref_image_path: str,
    ) -> tuple[float, float]:
        """
        Estimate the global WCS offset between two images by comparing their
        WCS solutions at the same pixel coordinates. If both images were
        independently plate-solved, their WCS may disagree by a constant
        offset even though they cover the same sky region.

        Returns:
            tuple of (dRA_arcsec, dDec_arcsec) representing the median offset
            between the science and reference WCS at the same pixel positions.
        """
        from ..pipeline.wcs import get_wcs as _get_wcs_for_offset

        with fits.open(sci_image_path) as hdul:
            sci_wcs = _get_wcs_for_offset(hdul[0].header)
            if sci_wcs is None:
                return np.nan, np.nan
            sci_shape = hdul[0].data.shape

        with fits.open(ref_image_path) as hdul:
            ref_wcs = _get_wcs_for_offset(hdul[0].header)
            if ref_wcs is None:
                return np.nan, np.nan

        # Sample corners plus centre: a single position can hide
        # rotation-dependent WCS disagreement.
        margin = 50
        positions = [
            (margin, margin),
            (sci_shape[1] - margin, margin),
            (margin, sci_shape[0] - margin),
            (sci_shape[1] - margin, sci_shape[0] - margin),
            ((sci_shape[1] - 1) / 2, (sci_shape[0] - 1) / 2),
        ]

        dras, ddecs = [], []
        for px, py in positions:
            sky_sci = sci_wcs.pixel_to_world(px, py)
            sky_ref = ref_wcs.pixel_to_world(px, py)
            dra = (
                (sky_sci.ra.deg - sky_ref.ra.deg)
                * 3600.0
                * np.cos(np.radians(sky_sci.dec.deg))
            )
            ddec = (sky_sci.dec.deg - sky_ref.dec.deg) * 3600.0
            dras.append(dra)
            ddecs.append(ddec)

        median_dra = float(np.median(dras))
        median_ddec = float(np.median(ddecs))
        offset_mag = float(np.sqrt(median_dra**2 + median_ddec**2))

        dra_std = float(np.std(dras))
        ddec_std = float(np.std(ddecs))

        self.logger.info(
            'WCS header offset: dRA=%.1f" dDec=%.1f" (magnitude=%.1f", '
            'scatter: dRA_std=%.1f" dDec_std=%.1f")',
            median_dra,
            median_ddec,
            offset_mag,
            dra_std,
            ddec_std,
        )

        return median_dra, median_ddec

    def _estimate_wcs_offset(
        self,
        sci_cat_path: str,
        ref_cat_path: str,
    ) -> tuple[float, float, int]:
        """
        Estimate the global RA/Dec offset between two SExtractor catalogs
        when normal cross-matching fails due to large WCS discrepancies.

        For each science source, finds the nearest reference source and computes
        the separation vector (dRA, dDec). The true global offset produces a
        cluster of similar separation vectors, while random mismatches produce
        scattered vectors. Uses sigma-clipping on the offset distribution to
        find the consensus offset.

        Returns:
            tuple of (dRA_arcsec, dDec_arcsec, n_consistent) where n_consistent
            is the number of science sources whose nearest-neighbor offset is
            consistent with the consensus (within 2 sigma).
        """
        from astropy.io import fits as _fits
        from astropy.table import Table as _Table
        from astropy.coordinates import SkyCoord as _SkyCoord
        from astropy.coordinates import match_coordinates_sky as _match_sky
        import astropy.units as _u
        from astropy.stats import sigma_clip as _sigma_clip

        def _read_ldac(path):
            with _fits.open(path) as hdul:
                return _Table(hdul[2].data)

        sci_cat = _read_ldac(sci_cat_path)
        ref_cat = _read_ldac(ref_cat_path)

        if len(sci_cat) == 0 or len(ref_cat) == 0:
            return 0.0, 0.0, 0

        if "XWIN_WORLD" in sci_cat.colnames:
            sci_ra = np.array(sci_cat["XWIN_WORLD"], float)
            sci_dec = np.array(sci_cat["YWIN_WORLD"], float)
        else:
            sci_ra = np.array(sci_cat["X_WORLD"], float)
            sci_dec = np.array(sci_cat["Y_WORLD"], float)

        if "XWIN_WORLD" in ref_cat.colnames:
            ref_ra = np.array(ref_cat["XWIN_WORLD"], float)
            ref_dec = np.array(ref_cat["YWIN_WORLD"], float)
        else:
            ref_ra = np.array(ref_cat["X_WORLD"], float)
            ref_dec = np.array(ref_cat["Y_WORLD"], float)

        sci_coords = _SkyCoord(sci_ra * _u.deg, sci_dec * _u.deg)
        ref_coords = _SkyCoord(ref_ra * _u.deg, ref_dec * _u.deg)

        idx, sep, _ = _match_sky(sci_coords, ref_coords)
        sep_arcsec = sep.arcsec

        # Offset vectors (sci - ref) in arcsec
        matched_ref = ref_coords[idx]
        dra = (
            (sci_ra - np.array(matched_ref.ra.deg))
            * 3600.0
            * np.cos(np.radians(sci_dec))
        )
        ddec = (sci_dec - np.array(matched_ref.dec.deg)) * 3600.0

        dra_clipped = _sigma_clip(dra, sigma=2.5, maxiters=3)
        ddec_clipped = _sigma_clip(ddec, sigma=2.5, maxiters=3)

        # Need both to be unmasked for a consistent pair
        both_ok = ~dra_clipped.mask & ~ddec_clipped.mask

        if np.sum(both_ok) < 3:
            # Not enough consistent pairs; use median of all
            median_dra = float(np.median(dra))
            median_ddec = float(np.median(ddec))
            n_consistent = int(np.sum(both_ok))
        else:
            median_dra = float(np.median(dra[both_ok]))
            median_ddec = float(np.median(ddec[both_ok]))
            n_consistent = int(np.sum(both_ok))

        # Also compute the median separation after applying the offset
        # to verify the offset is real
        shifted_sci = _SkyCoord(
            (sci_ra - median_dra / 3600.0 / np.cos(np.radians(sci_dec))) * _u.deg,
            (sci_dec - median_ddec / 3600.0) * _u.deg,
        )
        idx2, sep2, _ = _match_sky(shifted_sci, ref_coords)
        residual_sep = float(np.median(sep2.arcsec))

        self.logger.info(
            'WCS offset estimate: dRA=%.1f" dDec=%.1f" (n_consistent=%d/%d, residual=%.1f")',
            median_dra,
            median_ddec,
            n_consistent,
            len(sci_cat),
            residual_sep,
        )

        return median_dra, median_ddec, n_consistent
