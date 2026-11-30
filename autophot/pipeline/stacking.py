"""Science-image stacking stage.

Groups the science file list by (band, telescope, instrument) and a
time window, co-adds each group, and hands the products back to the
driver so each stack is processed like a normal science frame.

Backends
--------
``swarp``       - SWarp co-add on the frames' existing WCS.
``scamp_swarp`` - SExtractor catalogs -> joint SCAMP astrometry -> SWarp.
``lutra``       - super-resolution coadd (Schlanger & Zackay 2026,
                  arXiv:2607.18054).  EXPERIMENTAL.  Frames must share the
                  anchor's grid up to translation; off-grid members are
                  skipped.

Products are written under ``<outdir_root>/stacks/`` with a header
annotation pass so the stacked FITS carries the keywords the pipeline
expects (TELESCOP/INSTRUME/FILTER, summed EXPTIME, mean MJD).
"""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits
from astropy.time import Time

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

_FITS_SUFFIXES = {".fits", ".fts", ".fit"}

_MJD_KEYS = ("MJD-OBS", "MJD_OBS", "MJD", "MJDOBS", "MJD_MID")
_DATE_KEYS = ("DATE-OBS", "DATE_OBS", "UTC-OBS")
_EXPTIME_KEYS = ("EXPTIME", "EXPOSURE", "EXP_TIME", "ONTIME")


def _hdr_first(hdr: fits.Header, keys) -> Optional[str]:
    for k in keys:
        v = hdr.get(k)
        if v not in (None, ""):
            return v
    return None


def _obs_mjd(hdr: fits.Header) -> Optional[float]:
    """Observation MJD from header keys; DATE-OBS via astropy Time."""
    v = _hdr_first(hdr, _MJD_KEYS)
    if v is not None:
        try:
            mjd = float(v)
            if np.isfinite(mjd):
                return mjd
        except (TypeError, ValueError):
            pass
    v = _hdr_first(hdr, _DATE_KEYS)
    if v is not None:
        try:
            return float(Time(str(v)).mjd)
        except Exception:
            pass
    return None


def _exptime(hdr: fits.Header) -> float:
    v = _hdr_first(hdr, _EXPTIME_KEYS)
    try:
        et = float(v)
        return et if np.isfinite(et) and et > 0 else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _group_key(hdr: fits.Header, band: Optional[str]) -> Tuple[str, str, str]:
    tel = str(hdr.get("TELESCOP") or "unknown").strip()
    inst = str(hdr.get("INSTRUME") or "unknown").strip()
    return (str(band or "unknown"), tel, inst)


def group_stackable(
    file_list: List[str],
    file_filter_map: Dict[str, str],
    cfg: Dict,
) -> List[Dict]:
    """Partition *file_list* into stackable groups.

    Group key = (band, TELESCOP, INSTRUME).  Within a key, members are
    sorted by MJD and split when the span from the group's first member
    exceeds ``time_window_hours`` (fixed-width windows, not chain
    merging: a dense week's cadence must not merge into one stack).

    Members without a parseable MJD are collected into a single
    per-key group marked ``mjd_unknown=True`` - they still stack when
    ``min_members`` is met, with a warning.

    Returns a list of dicts: {files, band, key, mjd_start, mjd_end,
    mjd_unknown}.
    """
    window_h = float(cfg.get("time_window_hours", 12) or 12)
    min_members = max(1, int(cfg.get("min_members", 2) or 2))
    window_d = window_h / 24.0

    keyed: Dict[Tuple[str, str, str], List[Tuple[Optional[float], str, fits.Header]]] = {}
    for fp in file_list:
        try:
            hdr = fits.getheader(fp)
        except Exception as exc:
            logger.warning("Stacking: skipping %s (header unreadable: %s)", fp, exc)
            continue
        band = None
        try:
            band = file_filter_map.get(os.path.abspath(fp))
        except Exception:
            band = None
        if band is None:
            band = hdr.get("FILTER") or hdr.get("FILTER1") or hdr.get("BAND")
        key = _group_key(hdr, band)
        keyed.setdefault(key, []).append((_obs_mjd(hdr), str(fp), hdr))

    groups: List[Dict] = []
    for key, members in keyed.items():
        known = sorted(
            (m for m in members if m[0] is not None),
            key=lambda m: m[0],
        )
        unknown = [m for m in members if m[0] is None]

        cur: List[Tuple[Optional[float], str, fits.Header]] = []
        cur_start: Optional[float] = None
        for m in known:
            if cur_start is None:
                cur_start = m[0]
            if (m[0] - cur_start) > window_d:
                groups.append(_mk_group(key, cur))
                cur = []
                cur_start = m[0]
            cur.append(m)
        if cur:
            groups.append(_mk_group(key, cur))
        if unknown:
            groups.append(_mk_group(key, unknown, mjd_unknown=True))

    groups = [g for g in groups if len(g["files"]) >= min_members]
    skipped = sum(len(v) for v in keyed.values()) - sum(
        len(g["files"]) for g in groups
    )
    if skipped > 0:
        logger.info(
            "Stacking: %d frame(s) did not reach min_members=%d and stay "
            "unstacked.",
            skipped, min_members,
        )
    return groups


def _mk_group(key, members, mjd_unknown=False):
    mjds = [m[0] for m in members if m[0] is not None]
    return {
        "key": key,
        "band": key[0],
        "files": [m[1] for m in members],
        "headers": [m[2] for m in members],
        "mjd_start": min(mjds) if mjds else None,
        "mjd_end": max(mjds) if mjds else None,
        "mjd_unknown": mjd_unknown,
    }


# ---------------------------------------------------------------------------
# Header annotation for stacked products
# ---------------------------------------------------------------------------


def _annotate_stack_header(stack_path: str, group: Dict, method: str) -> None:
    """Copy the keywords the pipeline needs into the stacked FITS.

    SWarp writes a fresh header; LUTRA's writer already carries the
    anchor's.  In both cases the observation keywords are normalised
    here: EXPTIME = member sum, MJD-OBS = member mean, plus NSTACK and
    the group identity.
    """
    try:
        with fits.open(stack_path, mode="update", memmap=False) as hdul:
            hdr = hdul[0].header
            first = group["headers"][0]
            for key in ("TELESCOP", "INSTRUME", "FILTER", "BAND", "OBJECT",
                        "GAIN", "RDNOISE", "SATURATE", "AIRMASS"):
                if key in first and key not in hdr:
                    try:
                        hdr[key] = first[key]
                    except Exception:
                        pass
            exptimes = [_exptime(h) for h in group["headers"]]
            finite_exp = [e for e in exptimes if np.isfinite(e)]
            if finite_exp:
                hdr["EXPTIME"] = (
                    float(np.sum(finite_exp)),
                    "Sum over stacked members",
                )
            if group["mjd_start"] is not None:
                mjds = [
                    _obs_mjd(h) for h in group["headers"] if _obs_mjd(h) is not None
                ]
                if mjds:
                    hdr["MJD-OBS"] = (
                        float(np.mean(mjds)),
                        "Mean MJD of stacked members",
                    )
            hdr["NSTACK"] = (len(group["files"]), "Frames in this stack")
            hdr["STACKMTH"] = (method, "autophot stacking method")
            hdr["HISTORY"] = "autophot stacking: %d frames, method=%s" % (
                len(group["files"]), method,
            )
    except Exception as exc:
        logger.warning(
            "Stacking: could not annotate header of %s: %s", stack_path, exc
        )


# ---------------------------------------------------------------------------
# SWarp backend
# ---------------------------------------------------------------------------


def _stack_name(group: Dict, out_dir: Path, method: str) -> Path:
    band, tel, inst = group["key"]
    if group["mjd_start"] is not None:
        t0 = Time(group["mjd_start"], format="mjd").isot[:10].replace("-", "")
        tag = "mjd%s" % t0
    else:
        tag = "nomjd"
    safe = lambda s: "".join(
        c if c.isalnum() or c in "-_." else "_" for c in str(s)
    )
    return Path(out_dir) / (
        "stack_%s_%s_%s_%s_%s.fits"
        % (safe(band), safe(tel), safe(inst), tag, method)
    )


def _stack_swarp(
    group: Dict, cfg: Dict, input_yaml, out_dir: Path, use_scamp: bool
) -> Optional[str]:
    """SWarp co-add of a group; optionally after a joint SCAMP solve."""
    from ..subtraction.run_IDC import ImageDistortionCorrector, _normalize_head_file
    from ..subtraction.run_sex import get_sextractor_executable

    idc = ImageDistortionCorrector(input_yaml=input_yaml)

    if not idc._is_executable_available("swarp"):
        logger.warning("Stacking: 'swarp' not on PATH; group skipped.")
        return None

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning("Stacking: cannot create %s: %s", out_dir, exc)
        return None
    work_dir = Path(
        tempfile.mkdtemp(
            prefix="stack_%s_" % ("scamp_swarp" if use_scamp else "swarp"),
            dir=str(out_dir),
        )
    )

    files = list(group["files"])
    if use_scamp:
        if get_sextractor_executable() is None:
            logger.warning(
                "Stacking: scamp_swarp requested but SExtractor is not "
                "installed; group skipped."
            )
            return None
        cat_paths = []
        for fp in files:
            cat = _build_ldac_catalog(fp, work_dir, input_yaml, idc)
            if cat is None:
                logger.warning(
                    "Stacking: LDAC catalog failed for %s; group skipped.", fp
                )
                return None
            cat_paths.append(cat)
        if not idc._is_executable_available("scamp"):
            logger.warning("Stacking: 'scamp' not on PATH; group skipped.")
            return None
        scamp_res = idc.run_scamp(
            catalog_paths=cat_paths,
            output_dir=str(work_dir),
        )
        if scamp_res is None:
            logger.warning("Stacking: SCAMP failed; group skipped.")
            return None
        # SCAMP writes one <cat>.head per catalog; SWarp picks up
        # <image_stem>.head next to each input FITS.  Inputs stay
        # read-only, so stage copies of image+head in work_dir.
        by_stem = scamp_res.get("head_files_by_stem") or {}
        staged = []
        for fp in files:
            stem = Path(fp).stem
            hf = by_stem.get(stem) or by_stem.get(f"{stem}.ldac")
            if not hf or not Path(hf).exists():
                logger.warning(
                    "Stacking: no SCAMP .head for %s; group skipped.", fp
                )
                return None
            dst = work_dir / Path(fp).name
            try:
                import shutil as _sh

                _sh.copy2(fp, dst)
                head_dst = dst.with_suffix(".head")
                _sh.copy2(hf, head_dst)
                _normalize_head_file(head_dst)
            except Exception as exc:
                logger.warning(
                    "Stacking: staging %s failed: %s", fp, exc
                )
                return None
            staged.append(str(dst))
        files = staged

    combine_type = str(cfg.get("combine_type", "MEDIAN") or "MEDIAN").upper()
    swarp_cfg = {
        "COMBINE": "Y",
        "COMBINE_TYPE": combine_type,
        "CENTER_TYPE": "ALL",
        "IMAGE_SIZE": "0",
        "RESAMPLING_TYPE": str(cfg.get("resampling_type", "LANCZOS3")),
        "SUBTRACT_BACK": "N",
        "BLANK_BADPIXELS": "Y",
        "WRITE_FILEINFO": "Y",
    }
    # Keep the stack on the first frame's pixel scale.  MANUAL +
    # PIXEL_SCALE works on every SWarp build; PIXELSCALE_TYPE=FIT
    # requires an explicit IMAGE_SIZE on older builds.
    try:
        from astropy.wcs import WCS as _WCS
        from astropy.wcs.utils import proj_plane_pixel_scales as _pps

        _w0 = _WCS(group["headers"][0])
        _sc = _pps(_w0)
        if np.all(np.isfinite(_sc)) and np.all(np.asarray(_sc) > 0):
            swarp_cfg["PIXELSCALE_TYPE"] = "MANUAL"
            swarp_cfg["PIXEL_SCALE"] = float(np.mean(_sc) * 3600.0)
    except Exception:
        pass
    res = idc.run_swarp(
        files,
        output_dir=str(work_dir),
        config=swarp_cfg,
    )
    if res is None:
        return None
    produced = res.get("corrected_image")
    if not produced or not Path(produced).is_file():
        return None

    out_path = _stack_name(group, out_dir, "scamp_swarp" if use_scamp else "swarp")
    try:
        import shutil as _sh

        _sh.copy2(produced, out_path)
    except Exception as exc:
        logger.warning("Stacking: could not move product to %s: %s", out_path, exc)
        return None
    _annotate_stack_header(str(out_path), group, "scamp_swarp" if use_scamp else "swarp")
    logger.info(
        "Stacking (%s): %d frames -> %s",
        "scamp_swarp" if use_scamp else "swarp",
        len(group["files"]), out_path.name,
    )
    return str(out_path)


def _build_ldac_catalog(fits_path, work_dir: Path, input_yaml, idc) -> Optional[str]:
    """Minimal SExtractor -> FITS_LDAC catalog for SCAMP consumption.

    Mirrors the parameter list the WCS solver uses for SCAMP catalogs;
    the catalog just needs positions, errors, fluxes and shape columns.
    """
    from .wcs import create_conv_file
    from ..subtraction.run_sex import get_sextractor_executable

    sex_exe = get_sextractor_executable()
    if sex_exe is None:
        return None

    params = [
        "XWIN_IMAGE", "YWIN_IMAGE",
        "ERRAWIN_IMAGE", "ERRBWIN_IMAGE", "ERRTHETAWIN_IMAGE",
        "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
        "FLUX_RADIUS", "FWHM_IMAGE", "ELLIPTICITY", "BACKGROUND",
        "THRESHOLD", "FLAGS", "SNR_WIN",
        "XPEAK_IMAGE", "YPEAK_IMAGE",
        "XWIN_WORLD", "YWIN_WORLD", "X_WORLD", "Y_WORLD",
        "ERRA_WORLD", "ERRB_WORLD", "ERRTHETA_WORLD",
        "ALPHA_J2000", "DELTA_J2000",
    ]
    stem = Path(fits_path).stem
    param_file = work_dir / f"{stem}.param"
    param_file.write_text("\n".join(params))

    conv_path = work_dir / f"{stem}.conv"
    try:
        create_conv_file(str(conv_path), fwhm_pixels=3.0)
    except Exception:
        conv_path = None

    cfg = {
        "CATALOG_TYPE": "FITS_LDAC",
        "PARAMETERS_NAME": str(param_file),
        "DETECT_TYPE": "CCD",
        "DETECT_MINAREA": 5,
        "DETECT_THRESH": 1.5,
        "ANALYSIS_THRESH": 1.2,
        "DEBLEND_NTHRESH": 32,
        "DEBLEND_MINCONT": 0.005,
        "BACK_TYPE": "AUTO",
        "BACK_SIZE": 64,
        "BACK_FILTERSIZE": 3,
        "PHOT_AUTOPARAMS": "2.5,3.5",
        "VERBOSE_TYPE": "QUIET",
        "CLEAN": "Y",
        "CLEAN_PARAM": 1.0,
    }
    if conv_path is not None:
        cfg["FILTER"] = "Y"
        cfg["FILTER_NAME"] = str(conv_path)

    config_file = work_dir / f"{stem}.sex"
    with open(config_file, "w") as f:
        for k, v in cfg.items():
            f.write(f"{k}\t{v}\n")

    cat_path = work_dir / f"{stem}.ldac"
    cmd = [
        sex_exe, os.path.abspath(str(fits_path)),
        "-c", str(config_file),
        "-CATALOG_NAME", str(cat_path),
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=300, cwd=str(work_dir),
        )
        if proc.returncode != 0 or not cat_path.is_file():
            logger.warning(
                "Stacking: SExtractor failed for %s:\n%s",
                fits_path, (proc.stdout or "")[-500:],
            )
            return None
    except Exception as exc:
        logger.warning("Stacking: SExtractor failed for %s: %s", fits_path, exc)
        return None
    return str(cat_path)


# ---------------------------------------------------------------------------
# LUTRA backend
# ---------------------------------------------------------------------------


def _stack_lutra(group: Dict, cfg: Dict, input_yaml, out_dir: Path) -> Optional[str]:
    """LUTRA super-resolution coadd of a group (same-grid members only)."""
    from ..subtraction.run_lutra import LutraError, run_lutra_coadd

    logger.warning(
        "Stacking (lutra): experimental integration - only meaningful when "
        "all group members are natively dithered frames on a common pixel "
        "lattice; otherwise the coadd is degraded. swarp/scamp_swarp are "
        "recommended for general use."
    )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning("Stacking: cannot create %s: %s", out_dir, exc)
        return None
    out_path = _stack_name(group, out_dir, "lutra")
    lutra_cfg = dict(cfg)
    # Reuse the template_subtraction.lutra_* knobs as defaults; stacking-
    # level keys override them.
    ts_cfg = (input_yaml or {}).get("template_subtraction", {}) or {}
    for k in ("lutra_downsample", "lutra_padding", "lutra_shift_method",
              "lutra_grid_scale_tol", "lutra_grid_cd_tol", "lutra_psf",
              "lutra_max_shift_px", "lutra_rng_seed"):
        lutra_cfg.setdefault(k, ts_cfg.get(k))
    try:
        res = run_lutra_coadd(
            frame_paths=list(group["files"]),
            cfg=lutra_cfg,
            input_yaml=input_yaml,
            out_fpath=str(out_path),
        )
    except LutraError as exc:
        logger.warning("Stacking (lutra): %s", exc)
        return None
    except Exception:
        logger.exception("Stacking (lutra): unexpected failure")
        return None
    _annotate_stack_header(res["stack_path"], group, "lutra")
    return res["stack_path"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def stacking_output_root(input_yaml) -> Path:
    """``<fits_dir>_<outdir_name>/stacks`` - mirrors the templates staging."""
    fits_root = Path(str((input_yaml or {}).get("fits_dir") or ".")).resolve()
    outdir_name = str((input_yaml or {}).get("outdir_name") or "REDUCED")
    root = fits_root.parent / f"{fits_root.name}_{outdir_name}" / "stacks"
    return root


def run_stacking(
    file_list: List[str],
    file_filter_map: Dict[str, str],
    input_yaml,
) -> Tuple[List[str], List[Dict]]:
    """Group and stack the science file list.

    Returns ``(new_file_list, products)``.  ``new_file_list`` appends the
    stacked products; when ``stacking.replace_inputs`` is true (default)
    member frames of successful stacks are removed first so the stack -
    not the members - is photometered.  ``products`` records one dict
    per produced stack for ``file_filter_map`` registration.
    """
    cfg = ((input_yaml or {}).get("stacking") or {})
    method = str(cfg.get("method", "swarp") or "swarp").strip().lower()
    if method not in ("swarp", "scamp_swarp", "lutra"):
        logger.warning(
            "Stacking: unknown method %r (swarp|scamp_swarp|lutra); "
            "stacking disabled.", method,
        )
        return list(file_list), []

    groups = group_stackable(list(file_list), file_filter_map or {}, cfg)
    if not groups:
        logger.info("Stacking: no stackable groups found.")
        return list(file_list), []

    out_dir = stacking_output_root(input_yaml)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning(
            "Stacking: cannot create %s: %s; stacking disabled.", out_dir, exc
        )
        return list(file_list), []

    products: List[Dict] = []
    consumed: set = set()
    for g in groups:
        if g.get("mjd_unknown"):
            logger.warning(
                "Stacking: %d %s/%s frames have no MJD; stacking them "
                "together anyway (time window could not be applied).",
                len(g["files"]), g["key"][1], g["key"][2],
            )
        if method == "lutra":
            out = _stack_lutra(g, cfg, input_yaml, out_dir)
        else:
            out = _stack_swarp(g, cfg, input_yaml, out_dir, use_scamp=(method == "scamp_swarp"))
        if out is None:
            continue
        products.append(
            {
                "stack_path": out,
                "band": g["band"],
                "members": list(g["files"]),
                "method": method,
            }
        )
        consumed.update(os.path.abspath(f) for f in g["files"])

    if not products:
        return list(file_list), []

    replace = bool(cfg.get("replace_inputs", True))
    new_list = list(file_list)
    if replace:
        new_list = [
            f for f in new_list if os.path.abspath(f) not in consumed
        ]
    new_list.extend(p["stack_path"] for p in products)
    logger.info(
        "Stacking: produced %d stack(s) from %d frames (%s in file list).",
        len(products), len(consumed),
        "members replaced" if replace else "appended alongside members",
    )
    return new_list, products
