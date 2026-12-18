#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared utility functions for the AutoPhOT pipeline.

This module provides:

* Logging formatters (``PlainFormatter``, ``ColoredLevelFormatter``) and
  helpers (``log_step``, ``border_msg``, ``configure_console_logging``).
* FITS I/O helpers (``get_header``, ``get_image``, ``get_image_and_header``,
  ``save_to_fits``).
* Photometric utilities (``beta_aperture``, ``beta_psf``, ``snr``,
  ``snr_err``, ``mag``).
* WCS header helpers (``remove_wcs_from_header``, ``copy_wcs_from_header``,
  ``update_header_from_wcs``).
* Filter-name normalisation (``normalize_photometric_filter_name``,
  ``sanitize_photometric_filters``).
* YAML configuration loader (``AutophotYaml``).
* Miscellaneous helpers (``set_size``, ``pix_dist``, ``gauss_1d``,
  ``moffat_2d``, ``quadrature_add``).
"""

import numpy as np

import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Optional
import pandas as pd
import yaml
import logging
import matplotlib.pyplot as plt
import traceback
import textwrap
import inspect
import unicodedata

import copy
from contextlib import contextmanager
from astropy.io import fits
from astropy.time import Time
from astropy.convolution import Gaussian2DKernel, convolve, interpolate_replace_nans
from astropy.stats import sigma_clipped_stats, biweight_scale
from astropy.cosmology import FlatLambdaCDM
from astropy.wcs import WCS
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
import astropy.units as u

from scipy.ndimage import distance_transform_edt
from scipy.special import erf, erfinv

from skimage.measure import moments

from photutils.background import Background2D, MedianBackground
from photutils.centroids import centroid_2dg, centroid_com, centroid_sources
from photutils.segmentation import detect_sources, SourceCatalog, make_2dgaussian_kernel

from .log_format import scrub_secrets

logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

# Sentinel floor for SATURATE placeholders: real detectors saturate below
# ~1e6 ADU, while "no limit" markers are written as 1e10-1e30 by this
# pipeline and some upstream tools.  Readers use this to recognise a stored
# sentinel instead of treating it as a physical ceiling.
SATURATE_SENTINEL_MIN = 1e8

# --- FITS I/O cache ---------------------------------------------------------
# mtime+size keyed cache so repeated get_header / get_image_and_header calls
# on the same (unmodified) file avoid re-opening and re-parsing the FITS file.
# Entries are invalidated when the file changes on disk (mtime/size mismatch)
# or explicitly via invalidate_fits_cache().
import threading as _threading

_FITS_CACHE_LOCK = _threading.Lock()
_FITS_HEADER_CACHE = {}  # key -> header
_FITS_IMAGE_CACHE = {}  # key -> (image, header)
_FITS_CACHE_MAX = 64  # max entries per cache
# Byte cap on the image cache: a count cap alone lets ~64 large frames
# pile up (e.g. 64 x 64 MB = 4 GB for 4k x 4k float32).  512 MB keeps
# small-frame caching intact while bounding retention on big frames.
_FITS_CACHE_MAX_BYTES = 512 * 1024 * 1024
_FITS_IMAGE_CACHE_BYTES = 0

# photutils 3.1 exposes n_threads on its compiled paths (aperture sums,
# annulus stats, source catalogs, deblend groups, Background2D tiles).
# Those kernels release the GIL, so threads parallelise on stock
# CPython - but the pipeline stays serial unless configured, matching
# the sextractor_nthreads/aperture_n_jobs convention.
_PHOTUTILS_THREADS_CAP = 16


def data_path(name: str) -> str:
    """Absolute path to a bundled resource under ``autophot/data/``.

    Replaces the old ``<repo>/databases/`` lookups so config files resolve
    identically from a source checkout or an installed package.
    """
    from importlib import resources

    return str(resources.files("autophot.data").joinpath(name))


def photutils_n_threads(cfg=None, default=1):
    """Resolve ``photometry.photutils_n_threads`` to a usable thread count.

    ``cfg`` may be the full ``input_yaml`` dict or its ``photometry``
    section; both shapes occur at call sites.  The result is capped by
    the CPUs actually available to this process (``sched_getaffinity``
    reflects cgroup/Slurm limits) and by ``_PHOTUTILS_THREADS_CAP``.
    """
    if not isinstance(cfg, dict):
        cfg = {}
    phot_cfg = cfg.get("photometry", cfg)
    if not isinstance(phot_cfg, dict):
        phot_cfg = {}
    try:
        requested = int(phot_cfg.get("photutils_n_threads", default) or default)
    except (TypeError, ValueError):
        requested = int(default)
    if requested < 1:
        return 1
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpu = os.cpu_count() or 1
    return max(1, min(requested, n_cpu, _PHOTUTILS_THREADS_CAP))


def which_exe(name: str) -> Optional[str]:
    """Resolve an executable on PATH, then next to the interpreter.

    Running from an unactivated conda env leaves env tools (sex, scamp,
    swarp, solve-field, hotpants) off PATH even though they live next to
    the python being used - probe that bin dir too before giving up.
    """
    return shutil.which(name) or shutil.which(
        name, path=os.path.dirname(sys.executable)
    )


def _python_free_threaded():
    """True on CPython free-threaded builds where the GIL is disabled."""
    is_gil = getattr(sys, "_is_gil_enabled", None)
    return callable(is_gil) and not is_gil()


def psf_photometry_threads(cfg=None, default=1):
    """``n_threads`` for PSFPhotometry-style entry points.

    photutils only gains from threads in the fit loop on free-threaded
    CPython; on regular builds it emits a warning and runs serially, so
    the request is dropped there rather than producing noise.
    """
    if not _python_free_threaded():
        return 1
    return photutils_n_threads(cfg, default=default)


def patch_simbad_session_timeout(timeout: float = 30.0) -> None:
    """Give every SIMBAD HTTP request a socket-level timeout.

    astroquery >= 0.4.8 routes Simbad through a pyvo TAP service whose
    requests session has no default timeout, so a down or hung server
    blocks ``query_region`` - and even ``add_votable_fields``, which
    fetches column metadata over TAP - until the TCP layer gives up.
    The public ``Simbad.timeout`` attribute only sets the server-side
    execution duration for async jobs, and its setter performs a
    capabilities fetch of its own, so it cannot bound the wait.

    Wrapping the shared session's ``request`` injects a connect+read
    timeout into every call path, including the metadata and
    capabilities probes pyvo issues behind the scenes.  Idempotent;
    safe to call before each Simbad use.
    """
    try:
        from astroquery.simbad import Simbad
    except Exception:
        return
    session = getattr(Simbad, "_session", None)
    if session is None:
        return
    marker = "_autophot_simbad_timeout_s"
    if getattr(session, marker, None) is not None:
        return
    try:
        orig_request = session.request

        def _request_with_timeout(method, url, *args, **kwargs):
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = timeout
            return orig_request(method, url, *args, **kwargs)

        session.request = _request_with_timeout
        setattr(session, marker, timeout)
    except Exception:
        return

    _select_simbad_mirror()


# VizieR mirror list (https://vizier.cds.unistra.fr/doc/asu-summary.htx).
# The IDIA mirror (South Africa) leads: the CDS primary has recurring
# outages.  The query itself is the health check: only exceptions trigger
# failover, an empty TableList is a valid answer on any host.  The first
# winner is cached on the class so later calls in the process skip dead
# mirrors.
VIZIER_MIRRORS = (
    "vizier.idia.ac.za",
    "vizier.cds.unistra.fr",
    "vizier.cfa.harvard.edu",
    "vizier.hia.nrc.ca",
    "vizier.nao.ac.jp",
    "vizier.ast.cam.ac.uk",
    "vizier.iucaa.in",
    "data.bao.ac.cn",
)

# Fallback host for code paths that take a single server (e.g. SCAMP
# REF_SERVER) when neither that key nor catalog.vizier_server is set.
DEFAULT_VIZIER_SERVER = VIZIER_MIRRORS[0]


def configured_vizier_server(input_yaml):
    """``catalog.vizier_server`` as a single host string, or None.

    The key accepts a host or an ordered host list; single-server callers
    take the first entry.
    """
    cat = (input_yaml or {}).get("catalog") or {}
    srv = cat.get("vizier_server")
    if isinstance(srv, (list, tuple)):
        srv = next((h for h in srv if h), None)
    srv = str(srv).strip() if srv else ""
    return srv or None


def ordered_vizier_servers(servers=None):
    """Return configured VizieR hosts followed by the public mirrors.

    ``servers`` may be a host, a comma-separated host string, or an ordered
    host list.  Configured hosts keep their order and are tried first;
    remaining public mirrors are appended once as outage fallbacks.
    """
    if servers is None:
        raw = []
    elif isinstance(servers, str):
        raw = servers.split(",")
    elif isinstance(servers, (list, tuple)):
        raw = []
        for item in servers:
            raw.extend(str(item).split(","))
    else:
        raw = [str(servers)]

    hosts = []
    for host in raw:
        host = str(host).strip()
        if host and host not in hosts:
            hosts.append(host)
    for host in VIZIER_MIRRORS:
        if host not in hosts:
            hosts.append(host)
    return hosts


def scamp_vizier_servers(input_yaml=None, scamp_ref_server=None):
    """Ordered VizieR hosts for SCAMP's multi-server ``REF_SERVER`` key."""
    configured = scamp_ref_server
    if configured is None or str(configured).strip() == "":
        configured = ((input_yaml or {}).get("catalog") or {}).get("vizier_server")
    return ordered_vizier_servers(configured or DEFAULT_VIZIER_SERVER)


def vizier_query_region(*args, servers=None, row_limit=-1, **kwargs):
    """Vizier.query_region with failover across the public mirrors.

    CDS outages return 404s on /viz-bin/*, which astroquery turns into
    HTTPError - retry the same query on the next mirror instead of
    failing the whole image.  ``servers`` (a host or ordered host list,
    e.g. catalog.vizier_server) leads the order; the host that answered
    last follows, then the remaining public mirrors.  ``row_limit``
    defaults to unlimited - each query runs on a configured Vizier
    instance, so neither the row cap nor the mirror choice leaks onto
    the shared singleton's later in-process uses.
    """
    from astroquery.vizier import Vizier

    if servers:
        if isinstance(servers, str):
            raw_preferred = servers.split(",")
        elif isinstance(servers, (list, tuple)):
            raw_preferred = []
            for item in servers:
                raw_preferred.extend(str(item).split(","))
        else:
            raw_preferred = [servers]
        preferred = [str(h).strip() for h in raw_preferred if str(h).strip()]
    else:
        preferred = []

    hosts = ordered_vizier_servers(preferred)

    # Only a host that previously completed a query is evidence of a
    # working mirror.  Vizier.VIZIER_SERVER itself is just astroquery's
    # unproven CDS default and must not jump ahead of the curated order.
    current = getattr(Vizier, "_autophot_vizier_host", None)
    if current and current not in preferred:
        if current in hosts:
            hosts.remove(current)
        hosts.insert(len(preferred), current)

    # A mirror that failed earlier in this process is demoted behind the
    # untried hosts.  It remains at the end rather than being dropped so a
    # transient outage can still recover on a later query.
    failed_hosts = set(getattr(Vizier, "_autophot_vizier_failed_hosts", ()))
    if failed_hosts:
        hosts = (
            [h for h in hosts if h not in failed_hosts]
            + [h for h in hosts if h in failed_hosts]
        )

    # VIZIER_SERVER and ROW_LIMIT live on the shared Vizier singleton;
    # save and restore them so the mirror and row cap used here cannot
    # leak into later in-process VizieR calls.
    _old_server = Vizier.VIZIER_SERVER
    _old_row_limit = getattr(Vizier, "ROW_LIMIT", None)
    last_exc = None
    try:
        for host in hosts:
            Vizier.VIZIER_SERVER = host
            Vizier.ROW_LIMIT = row_limit
            try:
                result = Vizier.query_region(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                failed_hosts.add(host)
                Vizier._autophot_vizier_failed_hosts = failed_hosts
                logger.warning(
                    "VizieR query via %s failed (%s); trying next mirror",
                    host,
                    exc,
                )
                continue
            failed_hosts.discard(host)
            Vizier._autophot_vizier_failed_hosts = failed_hosts
            Vizier._autophot_vizier_host = host
            return result
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No VizieR mirrors configured")
    finally:
        Vizier.VIZIER_SERVER = _old_server
        if _old_row_limit is not None:
            Vizier.ROW_LIMIT = _old_row_limit


def _select_simbad_mirror() -> None:
    """Move SIMBAD to the Harvard mirror when the CDS endpoint is down.

    CDS outages (vizier, simbad, sesame share cds.unistra.fr) make the
    default server fail inside pyvo's capabilities probe, so variable-
    source masking silently loses every field source.  astroquery only
    accepts the two registered server names, and Simbad.server is a
    validated property, so probe the primary once per process and
    switch before the first TAP call builds against it.
    """
    try:
        from astroquery.simbad import Simbad
        import requests
    except Exception:
        return
    if getattr(Simbad, "_autophot_mirror_checked", False):
        return
    Simbad._autophot_mirror_checked = True
    server = getattr(Simbad, "server", None)
    if not server or server != "simbad.cds.unistra.fr":
        return
    try:
        ok = (
            requests.get(
                f"https://{server}/simbad/sim-tap/capabilities",
                timeout=8,
            ).status_code
            < 400
        )
    except Exception:
        ok = False
    if ok:
        return
    try:
        Simbad.server = "simbad.harvard.edu"
        logger.warning(
            "SIMBAD primary endpoint unreachable; using simbad.harvard.edu mirror"
        )
    except Exception:
        pass


def simbad_query_with_mirror_fallback(query_func, *args, **kwargs):
    """Run a SIMBAD query, retrying once on the other public mirror.

    ``patch_simbad_session_timeout`` probes the primary endpoint before the
    first query, but a capabilities probe can succeed while the later TAP
    query fails.  In that case switch between the CDS and Harvard servers
    and retry once instead of dropping the metadata/enrichment step.
    """
    patch_simbad_session_timeout()
    try:
        return query_func(*args, **kwargs)
    except Exception as first_exc:
        try:
            from astroquery.simbad import Simbad
        except Exception:
            raise first_exc

        current = getattr(Simbad, "server", "")
        mirrors = ("simbad.cds.unistra.fr", "simbad.harvard.edu")
        alternates = [host for host in mirrors if host != current]
        if not alternates:
            raise first_exc
        alternate = alternates[0]
        try:
            Simbad.server = alternate
        except Exception:
            raise first_exc
        logger.warning(
            "SIMBAD query via %s failed (%s); retrying on %s",
            current or "the default server",
            first_exc,
            alternate,
        )
        try:
            return query_func(*args, **kwargs)
        except Exception as second_exc:
            raise second_exc from first_exc


def _fits_cache_key(fpath):
    """Return a cache key tuple (path, mtime, size) or None if stat fails."""
    try:
        st = os.stat(fpath)
        return (os.path.abspath(fpath), st.st_mtime, st.st_size)
    except OSError:
        return None


def invalidate_fits_cache(fpath=None):
    """Invalidate cached FITS data for *fpath* (or the entire cache if None).

    Call this after an external tool (SWarp, SFFT, SCAMP, ...) modifies a
    FITS file on disk so the next read picks up the new content.
    """
    global _FITS_IMAGE_CACHE_BYTES
    with _FITS_CACHE_LOCK:
        if fpath is None:
            _FITS_HEADER_CACHE.clear()
            _FITS_IMAGE_CACHE.clear()
            _FITS_IMAGE_CACHE_BYTES = 0
            return
        abspath = os.path.abspath(fpath)
        # Drop all keys for this path (any mtime/size variant)
        for cache in (_FITS_HEADER_CACHE, _FITS_IMAGE_CACHE):
            stale = [k for k in cache if k[0] == abspath]
            for k in stale:
                if cache is _FITS_IMAGE_CACHE:
                    _FITS_IMAGE_CACHE_BYTES -= getattr(
                        cache[k][0], "nbytes", 0
                    )
                del cache[k]


def _cache_evict(cache):
    """Evict oldest entries if cache exceeds the max size (FIFO)."""
    global _FITS_IMAGE_CACHE_BYTES
    if cache is _FITS_IMAGE_CACHE:
        while (
            len(cache) > _FITS_CACHE_MAX
            or _FITS_IMAGE_CACHE_BYTES > _FITS_CACHE_MAX_BYTES
        ):
            _img, _ = cache.pop(next(iter(cache)))
            _FITS_IMAGE_CACHE_BYTES -= getattr(_img, "nbytes", 0)
        return
    while len(cache) > _FITS_CACHE_MAX:
        cache.pop(next(iter(cache)))


def _message_kind(msg: str) -> str:
    """Classify a normalized log message for console spacing rules.

    ``banner`` - framed section header: rule / title / rule (3 lines, or 4
                 with a metadata line inside the frame).  Following content
                 hugs the closing rule.
    ``block``  - any other rule-led block (tables, cards, framed kv lists):
                 terminal content, gets a blank line on both sides.
    ``step``   - bracketed one-line marker (``[X]``)
    ``msg``    - everything else
    """
    lines = [ln for ln in str(msg).strip().split("\n") if ln.strip()]
    first = lines[0] if lines else ""
    if first[:1] in ("-", "+", "="):
        ch = first[:1]
        is_banner = (
            len(lines) in (3, 4)
            and all(set(ln.strip()) <= {ch} for ln in (lines[0], lines[-1]))
            and all(set(ln.strip()) - {ch} for ln in lines[1:-1])
        )
        return "banner" if is_banner else "block"
    if (
        first.startswith("[")
        and first.rstrip().endswith("]")
        and "\n" not in msg.strip()
    ):
        return "step"
    return "msg"


# Log lines are not wrapped by default: hard wraps break long diagnostics
# (paths, file names, metric atoms) mid-token.  Set AUTOPHOT_LOG_WIDTH to a
# positive integer to restore a fixed rendered limit when one is wanted.
LOG_WRAP_UNLIMITED = 10**9


def _resolve_log_width(default: int) -> int:
    """Rendered line budget: AUTOPHOT_LOG_WIDTH when set, else *default*."""
    raw = os.environ.get("AUTOPHOT_LOG_WIDTH", "").strip().lower()
    if raw in ("", "0", "off", "none", "unlimited"):
        return int(default)
    try:
        return max(40, int(raw))
    except ValueError:
        return int(default)


class PlainFormatter(logging.Formatter):
    """
    Plain text formatter for log files - strips ANSI escape codes.

    Ensures log files contain clean, readable text without terminal
    formatting codes (bold, color, etc.) that are added by border_msg
    and other formatting functions.  Multi-line messages (e.g. border
    banners) are indented so continuation lines align with the first
    line's prefix.
    """

    ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

    def __init__(self, *args, max_width: int = LOG_WRAP_UNLIMITED, **kwargs):
        super().__init__(*args, **kwargs)
        self._max_width = _resolve_log_width(max_width)
        self._last_kind = None  # last emitted message kind ("banner" | "step" | "msg")

    def format(self, record: logging.LogRecord) -> str:
        # A leading newline in the message is spacing, not content: move it
        # in front of the record so the level prefix labels the first real
        # line instead of dangling on a blank one.
        raw = scrub_secrets(record.getMessage())
        kind = _message_kind(raw)
        # A leading run of blank lines (even "  \n" whitespace-first) is
        # spacing, not content: detach it so the level prefix never
        # dangles on an empty first line.
        leading_blank = bool(re.match(r"[ \t]*\n", str(raw)))
        # Columns the level prefix ("INFO - ", timestamps) will occupy on
        # line 1: reserve them from the wrap budget and reuse them to hang
        # continuation lines under the message body.
        dummy = copy.copy(record)
        dummy.msg, dummy.args = "", ()
        prefix_len = len(super().format(dummy))
        old_msg, old_args = record.msg, record.args
        record.msg, record.args = (
            normalize_log_message(
                re.sub(r"^(?:[ \t]*\n)+", "", str(raw))
                if leading_blank
                else str(raw),
                width=max(40, self._max_width - prefix_len),
            ),
            (),
        )
        try:
            msg = super().format(record)
        finally:
            record.msg, record.args = old_msg, old_args
        # Rendered output is scrubbed again so exc_text tracebacks, which
        # getMessage() never sees, cannot leak credential values either.
        msg = scrub_secrets(self.ANSI_ESCAPE.sub("", msg))
        first_ever = self._last_kind is None
        if first_ever:
            # No blank line at the top of the log file either.
            msg = msg.lstrip("\n")
            leading_blank = False
        # Stage-result lines close a section: blank line before them unless
        # a ruled header just opened it or the message carries its own.
        result_lead = (
            kind != "banner"
            and getattr(record, "result", False)
            and self._last_kind not in (None, "banner", "step", "block")
            and not msg.startswith("\n")
        )
        # Framed blocks are terminal content: one blank line after them.
        block_gap = (
            self._last_kind == "block"
            and kind not in ("banner", "block")
            and not msg.startswith("\n")
        )
        self._last_kind = kind
        # Indent continuation lines so border banners and other multi-line
        # output align under the first line's timestamp/level prefix.
        if "\n" in msg:
            lines = msg.split("\n")
            lines = [lines[0]] + [" " * prefix_len + ln for ln in lines[1:]]
            msg = "\n".join(lines)
        if result_lead or leading_blank or block_gap:
            msg = "\n" + msg
        return msg


class ColoredLevelFormatter(logging.Formatter):
    """
    Logging formatter with consistent, minimal color coding for terminal output.

    Principle: Only warnings and errors get color. Routine output (INFO, DEBUG)
    remains plain black for clean, professional appearance.

    Layout:
        - No timestamp column: wall-clock time is logged once as a "Started:"
          line at the top of each run and again at the end with the elapsed
          seconds, so per-line timestamps only add noise.
        - A bordered banner opens a section; a blank line precedes each banner
          and each ``[Step]`` sub-section marker. Routine messages print flush
          left so lines stay short.
        - Non-INFO messages carry a ``[LEVEL]`` tag; wrapped continuation
          lines align under the message text.
        - Lines are not wrapped by default; ``max_width`` or the
          ``AUTOPHOT_LOG_WIDTH`` env var restores a rendered limit,
          including the ``[LEVEL]`` tag where present.

    Color scheme:
        - INFO/DEBUG:     Plain black (no color)
        - WARNING:        Yellow (attention needed, not critical)
        - ERROR:          Red (action required)
        - CRITICAL:       Bold red (urgent failure)
    """

    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[31m"
    YELLOW = "\033[33m"

    def __init__(
        self,
        *args,
        use_color: bool = True,
        compact: bool = True,
        max_width: int = LOG_WRAP_UNLIMITED,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._use_color = use_color
        self._compact = compact
        self._max_width = _resolve_log_width(max_width)
        self._msg_count = 0
        self._in_section = False  # a banner has opened a pipeline section
        self._last_kind = None  # "banner" | "step" | "msg"

    @staticmethod
    def _align_continuation(msg: str, col: int) -> str:
        """Indent continuation lines of a multi-line message to column *col*."""
        if "\n" not in msg:
            return msg
        head, *tail = msg.split("\n")
        pad = " " * col
        return "\n".join([head] + [(pad + ln) if ln.strip() else ln for ln in tail])

    def _format_info(self, record: logging.LogRecord, msg_clean: str) -> str:
        self._msg_count += 1
        first_ever = self._msg_count == 1
        if first_ever:
            # No blank line at the very top of a run.
            msg_clean = msg_clean.lstrip("\n")
        kind = _message_kind(msg_clean)
        # Helpers (border_msg, ascii_table, ...) carry their own leading
        # blank; adding another would leave two blank lines in a row.
        wants_blank = (
            kind in ("banner", "block")
            # Framed blocks (tables, cards) are terminal content: the next
            # record gets a blank line no matter what it is.
            or self._last_kind == "block"
            # Sub-step markers get a blank line unless a banner just opened.
            or (kind == "step" and self._last_kind != "banner")
            # Stage-result lines get a blank line unless a ruled header
            # just opened the section (content hugs its header).
            or (
                getattr(record, "result", False)
                and self._last_kind not in ("banner", "step", "block")
            )
        )
        lead = (
            "\n"
            if wants_blank and not first_ever and not msg_clean.startswith("\n")
            else ""
        )

        if kind == "banner":
            self._in_section = True
        self._last_kind = kind
        return f"{lead}{msg_clean}"

    def _format_leveled(self, record: logging.LogRecord, msg_clean: str) -> str:
        label = f"[{record.levelname}]"
        # A leading blank belongs before the level tag, not after it.
        msg_clean = self._align_continuation(msg_clean.lstrip("\n"), len(label) + 1)
        base = f"{label} {msg_clean}"
        self._msg_count += 1
        # Warnings and errors get a leading blank line so they stand out from
        # the surrounding routine output; DEBUG lines stay dense.
        if self._msg_count > 1 and record.levelno >= logging.WARNING:
            base = f"\n{base}"
        self._last_kind = "msg"
        return base

    def format(self, record: logging.LogRecord) -> str:
        msg_raw = scrub_secrets(record.getMessage())
        # Reserve room for the "[LEVEL] " tag _format_leveled prepends so
        # tagged lines stay within max_width as well.
        tag_len = 0
        if not self._compact or record.levelno >= logging.WARNING:
            tag_len = len(record.levelname) + 3
        msg_clean = normalize_log_message(
            msg_raw, width=max(40, self._max_width - tag_len)
        )
        old_msg, old_args = record.msg, record.args
        if msg_clean != msg_raw:
            record.msg = msg_clean
            record.args = ()

        # STATUS lines (stage banners, key measurements) render like INFO:
        # no level tag, banner/step spacing rules apply.
        if self._compact and record.levelno < logging.WARNING:
            base = self._format_info(record, msg_clean)
        else:
            base = self._format_leveled(record, msg_clean)

        record.msg, record.args = old_msg, old_args
        base = scrub_secrets(base)

        if not self._use_color:
            return base

        # Console handlers write to stderr (StreamHandler default), so the
        # tty check must target stderr - checking stdout misses redirects
        # like `autophot 2>err.log`, leaking ANSI codes into the file.
        try:
            use_color = (
                sys.stderr.isatty()
                and "NO_COLOR" not in os.environ
                and os.environ.get("TERM") != "dumb"
            )
        except Exception:
            use_color = False
        if not use_color:
            return base

        # Only warnings and errors get color - everything else is plain
        if record.levelno >= logging.CRITICAL:
            return f"{self.BOLD}{self.RED}{base}{self.RESET}"
        if record.levelno >= logging.ERROR:
            return f"{self.RED}{base}{self.RESET}"
        if record.levelno >= logging.WARNING:
            return f"{self.YELLOW}{base}{self.RESET}"

        return base


# Common non-ASCII symbols mapped to plain-ASCII equivalents so log output
# stays readable in any terminal and grep-friendly in log files.
_ASCII_TRANSLATE = {
    ord("\u00b1"): "+/-",  # plus-minus
    ord("\u00d7"): "x",  # multiplication sign
    ord("\u00b0"): "deg",  # degree sign
    ord("\u00b5"): "u",  # micro sign
    ord("\u03bc"): "u",  # greek mu
    ord("\u03c3"): "sigma",
    ord("\u0394"): "Delta",
    ord("\u03b4"): "delta",
    ord("\u03b1"): "alpha",
    ord("\u03b2"): "beta",
    ord("\u03b3"): "gamma",
    ord("\u03bb"): "lambda",
    ord("\u03bd"): "nu",
    ord("\u03b8"): "theta",
    ord("\u03c6"): "phi",
    ord("\u03c7"): "chi",
    ord("\u03c0"): "pi",
    ord("\u03a3"): "Sigma",
    ord("\u2192"): "->",  # rightwards arrow
    ord("\u2190"): "<-",  # leftwards arrow
    ord("\u2194"): "<->",  # left right arrow
    ord("\u2212"): "-",  # minus sign
    ord("\u2265"): ">=",
    ord("\u2264"): "<=",
    ord("\u2260"): "!=",
    ord("\u2248"): "~=",
    ord("\u221e"): "inf",
    ord("\u221a"): "sqrt",
    ord("\u2013"): "-",  # en dash
    ord("\u2014"): "-",  # em dash
    ord("\u2026"): "...",  # ellipsis
    ord("\u2018"): "'",
    ord("\u2019"): "'",
    ord("\u201c"): '"',
    ord("\u201d"): '"',
    ord("\u2022"): "-",  # bullet
    ord("\u00b7"): ".",  # middle dot
}


def _to_ascii(text: str) -> str:
    """Replace known symbols with ASCII and drop anything else non-ASCII."""
    text = text.translate(_ASCII_TRANSLATE)
    # NFKD folds accented letters (e.g. e-acute -> e) before the strip.
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def _is_metric_dense(line: str) -> bool:
    """Heuristic for stat-dump lines (key=value lists, pipe-separated
    segments) that read badly when wrapped at arbitrary word gaps."""
    return line.count("=") >= 3 or line.count("|") >= 2


_METRIC_KEY = re.compile(r"^[(\[]?[A-Za-z_][\w.\[\]()]{0,40}=")

# Leading "Label: " or "[tag] " prefix on a message line.  Wrapped
# continuation lines hang under the first character of the message body,
# i.e. just past this prefix, and the offset is computed from the match -
# never a hand-typed indent.
_LINE_PREFIX = re.compile(r"^(\[[A-Za-z]+\]\s+|[^\s][^:\n]{0,50}?:\s+)")


def _continuation_col(ln: str, indent: str, hang: int) -> int:
    """Column where a wrapped continuation of *ln* should start."""
    m = _LINE_PREFIX.match(ln.strip())
    return len(indent) + hang + (len(m.group(0)) if m else 0)


def _metric_atoms(s: str):
    """Split a metric-dense line into atoms, each starting at a logical
    boundary: a '|' separator, a 'key=' token, or the token after a
    comma.  Parenthesised groups (e.g. '(dx=1, dy=2)') stay together.
    Original whitespace is preserved inside atoms."""
    toks = re.split(r"(?<=\s)(?=\S)", s)
    atoms, cur, depth = [], [], 0
    for tok in toks:
        t = tok.strip()
        opens = t.count("(") + t.count("[") - t.count(")") - t.count("]")
        boundary = depth <= 0 and (t == "|" or bool(_METRIC_KEY.match(t)))
        if boundary and cur:
            atoms.append("".join(cur))
            cur = []
        cur.append(tok)
        depth += opens
        if depth <= 0 and t.endswith(",") and cur:
            atoms.append("".join(cur))
            cur = []
    if cur:
        atoms.append("".join(cur))
    return atoms


def _wrap_metric_line(
    ln: str, width: int, indent: str, hang: int = 0
) -> list[str] | None:
    """Wrap a stat-dump line at metric boundaries, packing whole atoms
    per line.  Continuation lines hang under the first body character
    (after any 'Label:'/'[tag]' prefix and the *hang* columns a rendered
    level tag adds).  Returns None when the line has too few atoms to
    benefit (caller falls back to plain textwrap)."""
    atoms = _metric_atoms(ln.strip())
    if len(atoms) < 2:
        return None
    cont_col = _continuation_col(ln, indent, hang)
    if not (0 < cont_col <= width // 2):
        cont_col = len(indent) + hang
    cont = " " * cont_col

    # cur is either pure indentation or ends with a separator space, so
    # atoms can always be appended directly.
    out, cur = [], indent
    for a in atoms:
        piece = a.strip()
        if not piece:
            continue
        if len(cur + piece) <= width:
            cur += piece + " "
            continue
        out.append(cur.rstrip())
        if len(piece) > width - cont_col:
            # Single atom wider than the budget: hard-wrap it.
            out.extend(
                textwrap.wrap(
                    piece,
                    width=width,
                    initial_indent=cont,
                    subsequent_indent=cont,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
            cur = cont
        else:
            cur = cont + piece + " "
    if cur.strip():
        out.append(cur.rstrip())
    return out


def normalize_log_message(
    message: str, width: int = LOG_WRAP_UNLIMITED, hang: int = 0
) -> str:
    """
    Normalize log message formatting for readability and consistency.

    - Transliterates non-ASCII symbols to plain ASCII.
    - Converts tabs to spaces.
    - Trims trailing whitespace.
    - Collapses repeated blank lines.
    - Soft-wraps long lines to a fixed width with indentation preserved.

    ``hang`` is the number of columns that will be prepended to the first
    line at render time without reaching the continuation lines (a level
    tag such as ``"WARNING - "`` or ``"[WARNING] "``).  Wrapped
    continuation lines indent by ``hang`` so they start under the first
    body character; a ``Label: `` or ``[tag] `` prefix extends the offset
    to just past the prefix, computed from its length in code.
    """
    text = _to_ascii(str(message)).replace("\t", "    ")
    lines = [ln.rstrip() for ln in text.splitlines()]
    if text.endswith("\n"):
        # Preserve intentional trailing spacer lines from banner-style messages.
        lines.append("")

    compact: list[str] = []
    blank_seen = False
    for ln in lines:
        if ln.strip() == "":
            if not blank_seen:
                compact.append("")
            blank_seen = True
            continue
        blank_seen = False
        compact.append(ln)

    wrapped: list[str] = []
    for ln in compact:
        if not ln:
            wrapped.append("")
            continue
        if len(ln) <= width:
            wrapped.append(ln)
            continue
        indent_len = len(ln) - len(ln.lstrip(" "))
        indent = " " * indent_len
        if _is_metric_dense(ln):
            dense = _wrap_metric_line(ln, width, indent, hang=hang)
            if dense is not None:
                wrapped.extend(dense)
                continue
        wrapped_ln = textwrap.fill(
            ln.strip(),
            width=width,
            initial_indent=indent,
            subsequent_indent=" " * _continuation_col(ln, indent, hang),
            break_long_words=True,
            break_on_hyphens=False,
        )
        wrapped.extend(wrapped_ln.splitlines())

    # Keep intentional leading/trailing spacing (e.g. border banners),
    # but collapse internal blank-line runs via the logic above.
    return "\n".join(wrapped)


# Lines that subprocesses print on every run but carry no actionable
# information for this pipeline: ATLAS threading notices from external
# binaries (single-threaded execution is enforced by the subprocess
# environment anyway) and arviz/matplotlib backend-detection chatter that
# every main.py worker emits at import time.
_SUBPROCESS_LOG_NOISE = (
    "compiled using a version of the ATLAS library without support for multithreading",
    "as default backend",
    "exposing its functions as part of the `arviz`",
)


def is_subprocess_noise(line: str) -> bool:
    """True when a subprocess output line is known-benign chatter."""
    return any(noise in line for noise in _SUBPROCESS_LOG_NOISE)


def strip_subprocess_noise(text: str) -> str:
    """Remove known-benign noise lines from captured subprocess output."""
    kept = [
        ln
        for ln in str(text).splitlines()
        if ln.strip() and not is_subprocess_noise(ln)
    ]
    return "\n".join(kept)


def clean_subprocess_log(path) -> None:
    """Drop known-benign noise lines from a captured subprocess log file."""
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return
    kept = [
        ln for ln in lines if not any(noise in ln for noise in _SUBPROCESS_LOG_NOISE)
    ]
    if len(kept) != len(lines):
        with open(path, "w") as f:
            f.write("\n".join(kept) + "\n")


class SecretScrubFilter(logging.Filter):
    """Mask credential-looking values before a record is emitted.

    Formatter-independent backstop for handlers whose formatter is not
    one of the in-house wrapping formatters (which already scrub).
    The rendered message is rebuilt from ``record.getMessage()`` so the
    %-args cannot re-inject a masked value downstream.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = scrub_secrets(record.getMessage())
        record.args = ()
        return True


class LogMessageNormalizeFilter(logging.Filter):
    """Filter that normalizes message text before emission.

    ``width`` is the rendered line budget.  When the handler's formatter
    prepends a per-record prefix, ``prefix_fmt`` reserves space for it so
    the emitted line still fits ``width``:

    - ``"{levelname} - "`` for plain ``%(levelname)s - %(message)s``
      handlers (prefix on every level -> ``prefix_min_level=0``).
    - ``"[{levelname}] "`` for the compact ColoredLevelFormatter
      convention (tag only at WARNING+).

    ``extra_reserve`` covers additional fixed-width columns such as
    ``%(asctime)s`` timestamps.
    """

    def __init__(
        self,
        width: int = LOG_WRAP_UNLIMITED,
        prefix_fmt: str | None = None,
        prefix_min_level: int = logging.WARNING,
        extra_reserve: int = 0,
    ):
        super().__init__()
        self.width = _resolve_log_width(width)
        self.prefix_fmt = prefix_fmt
        self.prefix_min_level = int(prefix_min_level)
        self.extra_reserve = int(extra_reserve)

    def _line_budget(self, record: logging.LogRecord) -> int:
        budget = self.width - self.extra_reserve
        if self.prefix_fmt and record.levelno >= self.prefix_min_level:
            budget -= len(self.prefix_fmt.format(levelname=record.levelname))
        return max(40, budget)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            # The stock formatter's "LEVEL - " prefix sits only on line 1;
            # pass its width as `hang` so wrapped continuations start
            # under the message body, not at column 0.
            hang = 0
            if self.prefix_fmt and record.levelno >= self.prefix_min_level:
                hang = len(self.prefix_fmt.format(levelname=record.levelname))
            normalized = normalize_log_message(
                record.getMessage(),
                width=self._line_budget(record),
                hang=hang,
            )
            record.msg = normalized
            record.args = ()
        except Exception:
            pass
        return True


def cap_console_lines(
    handlers,
    width: int = LOG_WRAP_UNLIMITED,
    prefix_fmt: str | None = "{levelname} - ",
    extra_reserve: int = 0,
) -> None:
    """Attach a normalize filter to plain-format console handlers.

    For handlers using ``logging.Formatter`` directly (basicConfig fallback
    setups), where neither ColoredLevelFormatter nor PlainFormatter performs
    the wrapping.  ``prefix_fmt`` should mirror the handler's level prefix
    and ``extra_reserve`` any fixed columns such as ``%(asctime)s``.
    """
    for h in handlers:
        h.addFilter(
            LogMessageNormalizeFilter(
                width=width,
                prefix_fmt=prefix_fmt,
                prefix_min_level=0,
                extra_reserve=extra_reserve,
            )
        )


def silence_noisy_loggers(level: int = logging.WARNING) -> None:
    """
    Clamp third-party loggers whose DEBUG/INFO output floods the log file.

    With the root logger at DEBUG (so the per-image log file keeps the
    complete diagnostic record), library internals propagate to the
    handlers.  matplotlib alone emits ~50k findfont/locator lines per
    image; none of it is diagnostically useful.  reproject/dask add a
    handful of dask-array progress lines per alignment that duplicate
    what the pipeline already reports around the call.
    """
    for name in (
        "matplotlib",
        "PIL",
        "urllib3",
        "requests",
        "filelock",
        "charset_normalizer",
        "reproject",
        "dask",
        "zarr",
        "arviz",
    ):
        logging.getLogger(name).setLevel(level)


def configure_console_logging(
    *,
    level: int = logging.INFO,
    use_color: bool = True,
    formatter: logging.Formatter | None = None,
) -> logging.Handler:
    """
    Create a StreamHandler for stderr with optional ANSI color formatting.
    Caller is responsible for attaching the handler to the root logger.
    """

    handler = logging.StreamHandler()
    handler.setLevel(level)
    if formatter is None:
        # ColoredLevelFormatter normalizes lines itself.
        formatter = ColoredLevelFormatter(use_color=use_color)
    elif not isinstance(formatter, (ColoredLevelFormatter, PlainFormatter)):
        # Stock/plain formatters do not wrap; reserve the "LEVEL - " prefix.
        # The two custom formatters normalize internally - running the
        # filter on top would double-indent wrapped continuations.
        # The in-house formatters already scrub secrets; stock ones need
        # the filter for the same protection.
        handler.addFilter(SecretScrubFilter())
        handler.addFilter(
            LogMessageNormalizeFilter(
                prefix_fmt="{levelname} - ", prefix_min_level=0
            )
        )
    handler.setFormatter(formatter)
    return handler


# Verbosity names accepted by ``global_verbose_level`` (YAML) and the
# ``--verbose-level`` CLI option.  Numeric values pass straight through.
#
# Tiers: quiet(0) -> WARNING+, normal(1) -> STATUS+, verbose(2) -> INFO+,
# debug(3) -> DEBUG.  The per-image log FILE always records DEBUG+
# regardless of the console tier, so nothing is ever lost from the log.
VERBOSE_LEVELS = {
    "quiet": 0,
    "warning": 0,
    "error": 0,
    "normal": 1,
    "verbose": 2,
    "info": 2,
    "debug": 3,
}

# Custom level between INFO and WARNING: user-facing progress and key
# scientific results.  Shows on the console in "normal" mode while the
# bulk of INFO diagnostics stays in the log file / verbose console.
STATUS = 25
logging.addLevelName(STATUS, "STATUS")


def log_status(msg: str, *args, ui: bool = False, **kwargs) -> None:
    """Log a user-facing progress/result message at STATUS level.

    ``ui=True`` marks the record so the console UI filter passes it even
    at quiet level (reserved for the final result card).
    """
    extra = kwargs.pop("extra", None) or {}
    if ui:
        extra = {**extra, "ui": True}
    logging.getLogger(__name__.rsplit(".", 1)[-1]).log(
        STATUS, msg, *args, extra=extra, **kwargs
    )


def log_result(msg: str, *args, **kwargs) -> None:
    """Log a stage-conclusion line at STATUS level.

    Marks the record ``result=True`` so the console and log-file formatters
    emit a blank line before it, matching the stage layout::

        ================================================================================
        Stage
        ================================================================================
        stats ...

        Conclusion.

    The blank is suppressed when the previous line was a section banner or
    step marker, so single-line stages stay tight under their header.
    """
    extra = kwargs.pop("extra", None) or {}
    kwargs["extra"] = {**extra, "result": True}
    log_status(msg, *args, **kwargs)


class ConsoleLevelFilter(logging.Filter):
    """
    Pass records at or above the console level, plus any record carrying
    ``ui=True`` (final results always reach the console, even in quiet).
    """

    def __init__(self, min_level: int):
        super().__init__()
        self.min_level = min_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.min_level or bool(getattr(record, "ui", False))


def resolve_verbose_level(value) -> int:
    """
    Normalize a verbosity setting to the 0/1/2 integer convention.

    Accepts ints (clamped to 0-3) or names: ``quiet``/``warning``/``error``
    -> 0, ``normal`` -> 1, ``verbose``/``info`` -> 2, ``debug`` -> 3.
    Unrecognised values fall back to 1 (normal).
    """
    if isinstance(value, str):
        named = VERBOSE_LEVELS.get(value.strip().lower())
        if named is not None:
            return named
        try:
            value = int(value)
        except ValueError:
            return 1
    try:
        v = int(value)
    except (TypeError, ValueError):
        return 1
    return 0 if v <= 0 else (3 if v >= 3 else v)


def verbose_to_log_level(value) -> int:
    """
    Map a verbosity value (0/1/2/3 or name) to a ``logging`` level.

    Kept for backward compatibility -- prefer verbose_to_console_level for
    the console handler; the log file should always use DEBUG.
    """
    return verbose_to_console_level(value)


def verbose_to_console_level(value) -> int:
    """Map a verbosity tier to the console handler threshold."""
    return {
        0: logging.WARNING,
        1: STATUS,
        2: logging.INFO,
        3: logging.DEBUG,
    }[resolve_verbose_level(value)]


def set_verbose_level(value) -> int:
    """
    Apply a verbosity setting to the root logger and console handlers.

    Console handlers keep their ConsoleLevelFilter threshold; FileHandlers
    are set to DEBUG only on an explicit debug run (tier 3) so the default
    log file stays at INFO+.  Returns the normalized 0-3 verbosity tier.
    """
    level = verbose_to_console_level(value)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in root.handlers:
        if isinstance(handler, logging.FileHandler):
            # The log file follows the verbosity tier too: per-item DEBUG
            # detail is kept only on an explicit debug run so the default
            # file stays readable end to end.
            handler.setLevel(
                logging.DEBUG if resolve_verbose_level(value) >= 3 else logging.INFO
            )
            continue
        # Console handlers stay at DEBUG; ConsoleLevelFilter owns the
        # effective threshold so ui-tagged records always pass.
        handler.setLevel(logging.DEBUG)
        for flt in handler.filters:
            if isinstance(flt, ConsoleLevelFilter):
                flt.min_level = level
    return resolve_verbose_level(value)


@contextmanager
def quiet_root_logger(level: int = logging.WARNING):
    """
    Temporarily raise the root logger's level.

    Third-party helpers that emit per-step chatter straight through the
    root logger (e.g. spalipy's "Processing source entry 0") can be wrapped
    in this context so only warnings and errors reach the console.  The
    level is left untouched on DEBUG runs (so verbose output is preserved)
    and when it is already at or above *level*.
    """
    root = logging.getLogger()
    prev = root.level
    if prev <= logging.DEBUG or prev >= level:
        yield
        return
    root.setLevel(level)
    try:
        yield
    finally:
        root.setLevel(prev)


SUPPORTED_FILTER_GROUPS = {
    "UBVRI": tuple("UBVRI"),
    "ugriz": tuple("ugriz"),
    "JHK": tuple("JHK"),
    "extended": tuple("Yw"),  # Extended filters (Y-band, w-band)
}

SUPPORTED_PHOTOMETRIC_FILTERS = tuple(
    band for group in SUPPORTED_FILTER_GROUPS.values() for band in group
)

NON_PHOTOMETRIC_FILTER_KEYS = {
    "RA",
    "DEC",
    "name",
    "objname",
    "name_prefix",
    "RA_err",
    "DEC_err",
}

# FITS header keywords that can carry the photometric band, in priority
# order.  Includes ESO HIERARCH names (astropy strips the 'HIERARCH' prefix)
# and NOT/ALFOSC filter-wheel names.  Single source of truth so inspect-telescope,
# prepare.py, main.py and autophot.py do not diverge on which keywords count.
FILTER_HEADER_CANDIDATES = (
    "FILTER",
    "FILTER1",
    "FILTER2",
    "FILTERS",
    "FLTRNAM",
    "FILNAM1",
    "FILTNAM1",
    "FILTERID",
    "INSFILTE",
    "INSFIL1",
    "INSFLNAM",
    "ESO INS FILT1 NAME",
    "ESO INS FILT2 NAME",
    "ALFLTNM",
    "FAFLTNM",
    "FBFLTNM",
)

# Header values meaning "no science filter in the beam" - never a band.
# 'free' is what ESO writes for an empty filter-wheel slot.
NON_FILTER_VALUES = frozenset(
    {"clear", "open", "free", "blocked", "none", "n/a", "na", ""}
)

# 'filt'-containing keywords that describe wheel state, not the band name
# (e.g. ALFLTID=1005 is an ID, 'ESO INS FILT1 POS' a position).
_FILTER_META_KEY_SUFFIXES = frozenset(
    {"ID", "POS", "STP", "STEP", "ORI", "ALG", "STAT", "NO", "NDX", "TYPE", "MODE"}
)


def filter_value_usable(value) -> bool:
    """True when a header value can carry a photometric band."""
    v = str(value).strip().lower().replace(" ", "")
    return bool(v) and v not in NON_FILTER_VALUES


def find_filter_header_key(header, extra_keys=()):
    """Return the header keyword holding the filter value, or None.

    Tries ``extra_keys`` first (e.g. telescope.yml ``filter_key_*`` entries),
    then FILTER_HEADER_CANDIDATES (case-insensitive), then any key containing
    'filt' that is not a wheel-state keyword - name-like keys ('*NAME',
    '*NM') first.  Only keys passing ``filter_value_usable`` are considered.
    """
    if not header:
        return None
    keys = [str(k) for k in header.keys()]

    def _present(name):
        for k in keys:
            if k.upper() == name.upper():
                return k
        return None

    for cand in list(extra_keys) + list(FILTER_HEADER_CANDIDATES):
        k = _present(cand)
        if k is not None and filter_value_usable(header[k]):
            return k

    filt_keys = []
    for k in keys:
        ku = k.upper()
        if (
            "filt" in k.lower()
            and not ku.endswith(tuple(_FILTER_META_KEY_SUFFIXES))
            and filter_value_usable(header[k])
        ):
            filt_keys.append(k)
    filt_keys.sort(key=lambda k: ("name" not in k.lower() and "nm" not in k.lower(), k))
    return filt_keys[0] if filt_keys else None


def get_supported_filter_groups() -> dict:
    """Return accepted filter-group keys for per-filter mapping."""
    return dict(SUPPORTED_FILTER_GROUPS)


def get_supported_photometric_filters() -> tuple:
    """Return all accepted photometric band names."""
    return tuple(SUPPORTED_PHOTOMETRIC_FILTERS)


# Composite YAML keys (optical + near-IR) that are not one single family letter-set.
# Kept for backward compat: the same strings also parse via the generic
# per-character path below, but the lowercased lookup additionally accepts
# case variants such as "GRIZJHK" or "grizjhk".
_COMPOSITE_FILTER_GROUP_KEYS = {
    "grizjhk": tuple(
        "grizJHK"
    ),  # g,r,i,z,J,H,K (matches common refcat / Pan-STARRS+2MASS style maps)
    "ugrizjhk": tuple("ugrizJHK"),  # u,g,r,i,z,J,H,K
    "grizjhkYw": tuple("grizJHKYw"),  # g,r,i,z,J,H,K,Y,w (extended filter set)
    "ugrizjhkYw": tuple("ugrizJHKYw"),  # u,g,r,i,z,J,H,K,Y,w (extended filter set)
}

# Band letters are unique across families (u vs U are different bands), so a
# mixed key like "uRI" parses unambiguously one char at a time.
_ALL_BAND_CHARS = frozenset(SUPPORTED_PHOTOMETRIC_FILTERS)

_GROUP_KEY_SEPARATORS = re.compile(r"[,;|+\-/\s]+")


def _parse_band_token(token):
    """Parse one separator-free token into bands, or None if any char is unknown.

    Case is significant: 'r' is ugriz r and 'R' is UBVRI R, so band
    letters are always used exactly as written. The only case fallback
    fires when NO character is a valid band ("jhk" -> JHK, "bv" -> BV);
    uppercasing can then only turn non-band letters into bands, never
    swap one band for another. A token mixing real band letters with
    unknown ones fails ("bvri", "uXQ") rather than guessing at case.
    """
    if not token:
        return None
    if all(ch in _ALL_BAND_CHARS for ch in token):
        return tuple(dict.fromkeys(token))
    if not any(ch in _ALL_BAND_CHARS for ch in token):
        upper = token.upper()
        if all(ch in _ALL_BAND_CHARS for ch in upper):
            return tuple(dict.fromkeys(upper))
    return None


def parse_supported_filter_group_key(group_key):
    """
    Parse a mapping-group key into explicit supported bands.

    Accepted examples:
      - Full groups: "UBVRI", "ugriz", "JHK", "extended"
      - Any mix of band letters, families may mix: "griz", "u", "BV",
        "uRI", "rJ", "gBVw"
      - Separators as token boundaries: "u, RI", "u|JHK"
      - Lowercase words with no valid band letters get an uppercase
        rescue: "jhk" -> JHK, "bv" -> BV. Case is otherwise exact:
        "bvri" fails because r and i are real band letters - the rescue
        never swaps one band for another (no r->R or u->U guessing).
      - Composite keys: "grizJHK", "ugrizJHK" (optical + JHK for
        catalog.use_catalog maps), incl. case variants via the composite
        table ("GRIZJHK", "grizjhk")
    Rejected:
      - Keys containing unknown band letters: "xyz", "uXQ"
    """
    if group_key is None:
        return None
    key = str(group_key).strip()
    if key == "":
        return None

    # Canonical full-group keys take the fast path.
    if key in SUPPORTED_FILTER_GROUPS:
        return tuple(SUPPORTED_FILTER_GROUPS[key])

    comp = _COMPOSITE_FILTER_GROUP_KEYS.get(key.lower())
    if comp is not None:
        return comp

    bands = []
    for token in _GROUP_KEY_SEPARATORS.split(key):
        if not token:
            continue
        parsed = _parse_band_token(token)
        if parsed is None:
            # Reject the whole key: a partially valid key silently mapping
            # fewer bands than the user wrote is worse than no match.
            return None
        for b in parsed:
            if b not in bands:
                bands.append(b)
    return tuple(bands) if bands else None


def invalid_use_catalog_keys(use_catalog):
    """
    Return ``use_catalog`` mapping keys that can never match a filter band.

    A key is usable if it normalizes to a single supported band (the
    exact-match path) or parses to a supported band group. Keys containing
    unknown band letters (e.g. "uXQ") satisfy neither, so images for
    those bands silently fall back to the "default" entry.
    """
    bad = []
    if not isinstance(use_catalog, dict):
        return bad
    for key, value in use_catalog.items():
        if value is None:
            continue
        key_s = str(key).strip()
        if key_s.lower() in {"default", "*", "all"}:
            continue
        if (
            normalize_photometric_filter_name(key_s) is None
            and parse_supported_filter_group_key(key_s) is None
        ):
            bad.append(key_s)
    return bad


def normalize_photometric_filter_name(filter_name, available_filters=None):
    """
    Normalize a filter token to a supported photometric band.

    This function is now dynamic and accepts any filter name that is either:
    1. A standard photometric filter (UBVRI, ugriz, JHK families)
    2. Present in the available_filters list (from custom catalogs)
    3. A common alias of standard filters

    Non-photometric fields (RA/DEC/name and *_err columns) return None.

    Parameters
    ----------
    filter_name : str
        The filter name to normalize
    available_filters : list or tuple, optional
        List of available filters from catalogs. If provided, allows any filter
        name present in this list, enabling completely dynamic filter support.

    Returns
    -------
    str or None
        Normalized filter name or None for non-photometric fields
    """
    if filter_name is None:
        return None

    token = str(filter_name).strip()
    if token == "":
        return None

    if token in NON_PHOTOMETRIC_FILTER_KEYS or token.lower().endswith("_err"):
        return None

    # If available_filters is provided, accept any filter present there
    if available_filters is not None:
        available_set = set(str(f).strip() for f in available_filters)
        if token in available_set:
            return token
        # Case-insensitive match returns the catalog's own casing, but
        # never for a standard band letter: case encodes the photometric
        # system, so 'I' (Johnson-Cousins) must not collapse onto 'i'
        # (Sloan) and vice versa.
        if token not in _ALL_BAND_CHARS and token.lower() in {
            f.lower() for f in available_set
        }:
            for f in available_set:
                if f.lower() == token.lower():
                    return f

    if token in SUPPORTED_PHOTOMETRIC_FILTERS:
        return token

    token_l = token.lower()
    aliases = {
        "up": "u",
        "gp": "g",
        "rp": "r",
        "ip": "i",
        "zp": "z",
        "b": "B",
        "v": "V",
        "ks": "K",
        "j": "J",
        "h": "H",
        "k": "K",
        # Non-photometric header values map to None.
        "clear": None,
        "open": None,
        "luminance": None,
        "white": None,
    }

    result = aliases.get(token_l)
    if result is not None:
        return result

    # available_filters also enables fuzzy matching, then a final exact
    # check - the exact check is what lets custom catalogs use arbitrary
    # filter names.
    if available_filters is not None:
        import difflib

        close_matches = difflib.get_close_matches(
            token, list(available_set), n=1, cutoff=0.8
        )
        if close_matches:
            return close_matches[0]

        if token in available_set:
            return token

    return None


def sanitize_photometric_filters(filters, available_filters=None):
    """
    Keep only supported photometric filters while preserving order.

    Parameters
    ----------
    filters : list
        List of filter names to sanitize
    available_filters : list, optional
        List of available filters from catalogs. If provided, allows
        arbitrary filter names present in this list.

    Returns
    -------
    (cleaned, dropped)
        cleaned : list[str]
            Deduplicated list of supported filters.
        dropped : list[str]
            Raw filter tokens that were rejected.
    """
    cleaned = []
    seen = set()
    dropped = []
    for raw in filters or []:
        norm = normalize_photometric_filter_name(
            raw, available_filters=available_filters
        )
        if norm is None:
            dropped.append(str(raw))
            continue
        if norm in seen:
            continue
        cleaned.append(norm)
        seen.add(norm)
    return cleaned, dropped


def odd(n: int) -> int:
    """Return n if odd, else n+1."""
    n = int(n)
    return n + (n % 2 == 0)


def normalize_target_name(name):
    """Strip transient-name prefixes (SN, AT, TDE) so catalog cache keys are stable.

    Both autophot.py (pre-fetch) and main.py (per-image) must use the same
    normalized name, otherwise the cached CSV is saved under one directory
    (e.g. ``sn2026yos/``) but looked up under another (``2026yos/``),
    causing redundant Gaia archive downloads.
    """
    if name and isinstance(name, str):
        return name.replace("TDE", "").replace("SN", "").replace("AT", "")
    return name


def canonical_target_name(input_yaml):
    """Resolve the target-name label used for catalog cache paths.

    Applies the same fallback everywhere (driver pre-fetch, per-image
    main.py, catalog downloads): the configured name with transient
    prefixes stripped, ``"Transient"`` when only coordinates exist, or
    ``"Center of Field"`` when neither is set.  Blank names count as
    unset, matching the check_tns conflict guard.
    """
    name = input_yaml.get("target_name")
    if name is not None and str(name).strip() != "":
        return normalize_target_name(str(name).strip())
    if (
        input_yaml.get("target_ra") is not None
        and input_yaml.get("target_dec") is not None
    ):
        return "Transient"
    return "Center of Field"


def display_target_name(input_yaml):
    """Return the most complete target name for user-facing output.

    Prefers the TNS-resolved ``name_prefix`` + ``objname`` pair (e.g.
    ``SN 2024pba``) over the configured ``target_name``, which may be a
    bare IAU name like ``2024pba``.  A user-supplied prefix is also
    normalised to ``SN 2024pba`` style (prefix, space, name).  Falls back
    to :func:`canonical_target_name` when no name is available.
    """
    objname = str(input_yaml.get("objname") or "").strip()
    prefix = str(input_yaml.get("name_prefix") or "").strip()
    if objname:
        return f"{prefix} {objname}" if prefix else objname

    name = input_yaml.get("target_name")
    if name is not None and str(name).strip() != "":
        name = str(name).strip()
        m = re.match(r"^(SN|AT|TDE)\s*(\S.*)$", name, flags=re.IGNORECASE)
        if m:
            return f"{m.group(1).upper()} {m.group(2).strip()}"
        return name
    return canonical_target_name(input_yaml)


def format_exception_origin(exc: BaseException) -> str:
    """
    Return ``path:lineno`` for the stack frame where *exc* was raised.

    Used in warning logs when the active ``sys.exc_info()`` stack may not apply.
    """
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return "<no traceback>"
    while tb.tb_next:
        tb = tb.tb_next
    try:
        co = tb.tb_frame.f_code
        return f"{co.co_filename}:{tb.tb_lineno}"
    except Exception:
        return "<unknown>"


def log_warning_from_exception(
    logger: logging.Logger,
    message: str,
    exc: BaseException,
    *,
    exc_info: bool = False,
) -> None:
    """
    Log a WARNING for *exc* with explicit file:line for the raise site and log site.

    Prefer this over ``logger.warning("...%%s", e)`` inside ``except`` blocks so
    debugging information is consistent. Set ``exc_info=True`` to append a full
    traceback to the log record.
    """
    exc_origin = format_exception_origin(exc)
    frame = inspect.currentframe()
    try:
        caller = frame.f_back if frame is not None else None
        if caller is not None:
            co = caller.f_code
            log_origin = f"{co.co_filename}:{caller.f_lineno}"
        else:
            log_origin = "?"
    finally:
        del frame

    einfo = False
    if exc_info:
        einfo = (type(exc), exc, exc.__traceback__)

    logger.warning(
        "%s: %s: %s (exc at %s; logged at %s)",
        message,
        type(exc).__name__,
        exc,
        exc_origin,
        log_origin,
        exc_info=einfo,
    )


def log_exception(e: Exception, msg: str = None):
    """
    Logs detailed exception information.

    Parameters
    ----------
    e : Exception
        The exception instance to log.
    msg : str, optional
        An optional message to display at the top of the log.
    """
    logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

    exc_type, exc_obj, exc_tb = sys.exc_info()
    fname = exc_tb.tb_frame.f_code.co_filename if exc_tb else "unknown"
    lineno = exc_tb.tb_lineno if exc_tb else -1

    log_message = ""
    if msg:
        log_message += f"{msg}\n\n"

    log_message += (
        f"Type     : {exc_type.__name__ if exc_type else type(e).__name__}\n"
        f"File     : {fname}\n"
        f"Line     : {lineno}\n"
        f"Message  : {str(e)}\n"
        f"\n" + traceback.format_exc()
    )

    logger.error(log_message)


def pad_ones(mask, padding):
    """
    Expands regions of 1s in a 2D mask to their nearest neighbors by a given amount.

    Parameters:
    mask (np.ndarray): A 2D binary array where 1s represent masked pixels.
    padding (int): The number of pixels to expand the regions by.

    Returns:
    np.ndarray: A new 2D mask with expanded regions.
    """
    if padding <= 0:
        return mask

    # Distance is measured from the zero regions, so masked pixels within
    # `padding` px of an existing 1 get set.
    distance = distance_transform_edt(1 - mask)

    expanded_mask = (distance <= padding).astype(np.uint8)

    return expanded_mask


def drop_mask_components_at_positions(
    mask,
    positions,
    max_area_px=150,
    max_extent_px=None,
    reference_image=None,
):
    """
    Drop small connected components of *mask* that cover a listed position.

    A compact defect blob sitting exactly on a known source (e.g. a
    transient misread as a cosmic ray) is a suspect flag, not a real data
    hole.  Components larger than ``max_area_px`` (chip gaps, trails,
    columns, bleed) are kept - those are genuine defects wherever they
    fall.  ``max_extent_px`` adds a compactness check: every pixel of the
    component must lie within that distance of the position, so an
    elongated defect (dead column, trail) that merely crosses the
    position is never dropped even when its area is small.  When
    ``reference_image`` is given, a component is dropped only if the
    image pixel at the position is finite: a flag covering real data is
    suspect, while a flag covering genuinely missing data is harmless to
    keep (the pixel is invalid either way).

    Parameters
    ----------
    mask : np.ndarray
        2-D boolean/int mask (True/1 = masked).
    positions : iterable of (x, y)
        Pixel positions to protect.  Non-finite and out-of-frame
        positions are skipped.
    max_area_px : int
        Maximum component area in pixels eligible for removal.
    max_extent_px : float or None
        Optional maximum allowed distance (pixels) between the position
        and any pixel of its component.  None disables the extent check.
    reference_image : np.ndarray or None
        Optional image on the same grid; the component is dropped only
        when ``reference_image`` is finite at the position.

    Returns
    -------
    (mask, dropped) : (np.ndarray, list of (x, y))
        The mask with eligible components removed (a copy when anything
        changed) and the list of positions whose components were dropped.
    """
    from scipy.ndimage import label as _ndi_label

    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.any(mask):
        return mask, []

    if max_extent_px is not None:
        try:
            max_extent_px = float(max_extent_px)
        except (TypeError, ValueError):
            max_extent_px = None
        if max_extent_px is not None and (
            not np.isfinite(max_extent_px) or max_extent_px <= 0
        ):
            max_extent_px = None

    valid = []
    for pos in positions or []:
        try:
            px, py = float(pos[0]), float(pos[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < mask.shape[1] and 0 <= iy < mask.shape[0]:
            valid.append((px, py, ix, iy))
    if not valid:
        return mask, []

    lab, n_lab = _ndi_label(np.asarray(mask, dtype=bool))
    if n_lab == 0:
        return mask, []
    areas = np.bincount(lab.ravel(), minlength=n_lab + 1)

    to_drop = np.zeros(n_lab + 1, dtype=bool)
    dropped = []
    for px, py, ix, iy in valid:
        comp = lab[iy, ix]
        if comp == 0:
            continue
        if areas[comp] > max_area_px:
            continue
        if max_extent_px is not None:
            ys, xs = np.nonzero(lab == comp)
            furthest = np.sqrt(np.max((xs - px) ** 2 + (ys - py) ** 2))
            if furthest > max_extent_px:
                continue
        if reference_image is not None and not np.isfinite(
            np.asarray(reference_image)[iy, ix]
        ):
            continue
        if not to_drop[comp]:
            to_drop[comp] = True
            dropped.append((px, py))

    if not dropped:
        return mask, []
    out = mask.copy()
    out[to_drop[lab]] = False
    return out, dropped


def contiguous_zero_mask(data, min_block_px=25):
    """True where an exact-zero pixel belongs to a sizeable contiguous block.

    Resampling/padding writes large connected regions of exact zeros, while
    a genuine zero-valued pixel on a float image is isolated.  Treating
    every zero as no-data punches NaN holes into real pixels - especially
    on integer-quantized frames where sky-level zeros are common - so only
    zero components of ``min_block_px`` or more are flagged.  This mirrors
    the largest-zero-block rule the aperture worker applies per aperture.
    """
    from scipy.ndimage import label as _ndi_label

    data = np.asarray(data)
    zero = np.isfinite(data) & (data == 0)
    if not zero.any():
        return np.zeros(data.shape, dtype=bool)
    lab, n_lab = _ndi_label(zero)
    if n_lab == 0:
        return np.zeros(data.shape, dtype=bool)
    sizes = np.bincount(lab.ravel(), minlength=n_lab + 1)
    big = np.zeros(n_lab + 1, dtype=bool)
    big[1:] = sizes[1:] >= int(min_block_px)
    return big[lab]


def set_size(width, aspect=1, fraction=1):
    """
     Function to generate size of figures produced by AutoPhOT. To specify the dimensions of a figure in matplotlib we use the figsize argument. However, the figsize argument takes inputs in inches and we have the width of our document in pts. To set the figure size we construct a function to convert from pts to inches and to determine an aesthetic figure height using the golden ratio. The golden ratio is given by:

     .. math ::

        \\phi = (5^{0.5} + 1) / 2 \\approx 1.618

    The ratio of the given width and height is set to the golden ratio


    Credit: `jwalton.info <https://jwalton.info/Embed-Publication-Matplotlib-Latex/>`_

    :param width: Width of figure in pts. 1pt == 1/72 inches
    :type width: float
    :param aspect: Aspect of image i.e. :math:`height  = width / \\phi \\times \\mathit{aspect}`, default  = 1
    :type aspect: float
    :return: Returns tuple of width, height in inches ready for use.
    :rtype: Tuple

    """

    fig_width_pt = width * fraction

    # pt -> inches (1 pt = 1/72.27 in)
    inches_per_pt = 1 / 72.27

    # Golden ratio for aesthetic figure height.
    golden_ratio = (5**0.5 + 1) / 2

    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in / golden_ratio

    fig_dim = (fig_width_in, fig_height_in * aspect)

    return fig_dim


def fit_to_pagewidth(fig_width, fig_height, width_pt=540, max_height_in=9.0):
    """
     Bound a figure size to journal page dimensions, preserving aspect.

     Multi-panel diagnostic figures are sized from their content (equal-aspect
     image cells, stamp grids), so the natural figure width grows with panel
     count and can exceed the text width of a journal page.  This scales the
     figure uniformly to fit within ``width_pt`` points (540 pt ~ 7.5 in full
     page width; 340 pt ~ 4.7 in column width) and within ``max_height_in``
     inches, so every inch-based margin and panel proportion is preserved
     while the bounding box stays page-sized.  Sizes already inside the bounds
     are returned unchanged.

     :param fig_width: Natural figure width in inches.
     :type fig_width: float
     :param fig_height: Natural figure height in inches.
     :type fig_height: float
     :param width_pt: Text width the figure must fit, in pts, default 540.
     :type width_pt: float
     :param max_height_in: Maximum figure height in inches, default 9.0
        (a journal page is ~9-9.5 in of usable height).  ``None`` disables
        the height bound.
     :type max_height_in: float
     :return: Tuple of (width, height) in inches.
     :rtype: Tuple
    """
    max_w = set_size(width_pt)[0]
    scale = 1.0
    if fig_width > max_w:
        scale = max_w / float(fig_width)
    if max_height_in is not None and fig_height * scale > max_height_in:
        scale = float(max_height_in) / float(fig_height)
    if scale >= 1.0:
        return (fig_width, fig_height)
    return (fig_width * scale, fig_height * scale)


def convert_to_mjd_astropy(date_string):
    """Parse a date string (ISOT or FITS format) and return MJD."""
    try:
        # ISOT has a 'T' separator.
        t = Time(date_string, format="isot", scale="utc")
    except ValueError:
        # FITS format has no 'T'.
        t = Time(date_string, format="fits", scale="utc")

    mjd = t.mjd

    return mjd


def biweight_stdfunc(data, axis=None):
    """biweight_scale wrapped for use as a sigma_clip/sigma_clipped_stats
    ``stdfunc`` (masked-array aware, NaN tolerant)."""
    if np.ma.isMaskedArray(data):
        data = np.asarray(data.filled(np.nan))
    return biweight_scale(np.asarray(data, dtype=float), axis=axis, ignore_nan=True)


def biweight_sky_sigma(data, mask=None):
    """Sky-noise sigma via the biweight scale (c=9.0), matching photutils'
    ``BiweightScaleBackgroundRMS`` used for the pipeline RMS map.

    Preferred over ``mad_std`` for pixel noise: on heavily quantized images
    (stacks stored on a coarse ADU lattice after lossy compression, e.g.
    PS1 pswarp products) the median absolute deviation snaps to integer
    multiples of the quantization step, turning the noise map into a
    staircase with ~10% box-to-box artifacts.  The biweight scale averages
    squared deviations, stays continuous on quantized data, and tolerates
    unmasked source flux comparably well.
    """
    arr = np.asanyarray(data, dtype=float)
    if np.ma.isMaskedArray(arr):
        arr = np.asarray(arr.filled(np.nan))
    if mask is not None:
        arr = np.where(np.asarray(mask, dtype=bool), np.nan, arr)
    try:
        sig = float(biweight_scale(arr, ignore_nan=True))
    except Exception:
        sig = float("nan")
    if not np.isfinite(sig) or sig <= 0:
        finite = arr[np.isfinite(arr)]
        sig = float(np.nanstd(finite)) if finite.size > 1 else float("nan")
    return sig


def get_image_stats(image, sigma=3, maxiters=None):
    """Return sigma-clipped mean, median, and std for *image*."""
    mean_value, median_value, std_value = sigma_clipped_stats(
        image,
        sigma=sigma,
        maxiters=maxiters,
        # background=sigma,
        cenfunc=np.nanmedian,
        stdfunc=biweight_stdfunc,
    )

    return mean_value, median_value, std_value


def calculate_bins(x, percentiles=[25, 75]):
    """Compute a Freedman-Diaconis-style bin width for *x*."""
    try:
        if not np.any(np.isfinite(x)):
            return "auto"  # default bins when there is no finite data
        q25, q75 = np.nanpercentile(x, percentiles)

        iqr = q75 - q25

        # Freedman-Diaconis bin width.
        bin_width = 2 * iqr * len(x) ** (-1 / 3)

        data_range = np.nanmax(x) - np.nanmin(x)
        bins = round(data_range / bin_width)

        return bins

    except Exception:
        return "auto"


def save_to_fits(data, output_filename):
    """Write *data* to a FITS file as float32 (preserves NaNs)."""
    try:
        # float32 preserves NaNs (chip gaps); integer dtypes cannot.
        data_to_write = data.astype(np.float32) if data.dtype.kind != "f" else data
        hdu = fits.PrimaryHDU(data_to_write)

        hdulist = fits.HDUList([hdu])

        hdulist.writeto(
            output_filename, overwrite=True, output_verify="silentfix+ignore"
        )
    except Exception as exc:
        logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
        exc_type, _, exc_tb = sys.exc_info()
        fname = (
            os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            if exc_tb
            else "unknown"
        )
        line = exc_tb.tb_lineno if exc_tb else -1
        logger.error(
            "Failed to write FITS file '%s': %s in %s:%d",
            output_filename,
            exc_type.__name__,
            fname,
            line,
            exc_info=True,
        )
        return 0, 0

    return None


def get_distance_modulus(redshift, H0=70, omega=0.3):
    """Return the distance modulus for *redshift* using a flat LambdaCDM cosmology."""
    cosmo = FlatLambdaCDM(H0=H0, Om0=omega)
    d = cosmo.luminosity_distance(redshift).value * 1e6
    dm = 5 * np.log10(d / 10)

    return dm


class SuppressStdout:
    """Context manager that temporarily redirects stdout to /dev/null."""

    def __enter__(self):
        import sys, os

        self._original_stdout = sys.stdout
        self._opened_devnull = True
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Only close stdout if we opened it (i.e., os.devnull)
        # Don't close permanently if it was already open
        if self._opened_devnull:
            sys.stdout.close()
        sys.stdout = self._original_stdout


def beta_aperture(n, flux_aperture, npix, sigma, noise=0, noise_factor=1.0):
    """
    Detection confidence (beta) for a source using aperture flux.

    Beta is the probability that the measured flux is above the n-sigma
    detection threshold (higher = more confident detection). Used for
    detection criteria and limiting magnitude calculations.

    Parameters
    ----------
    n : float
        Detection threshold in sigma (e.g., 3 for 3*sigma).
    flux_aperture : float or np.ndarray
        Background-subtracted aperture flux in **per-second** units (e-/s),
        matching ``Aperture.measure``'s ``flux_AP``.
    npix : int or float
        Geometric aperture area in pixels (same ``area`` as ``Aperture`` uses
        for background subtraction), *not* the integer pixel count of a mask.
    sigma : float
        Per-pixel background RMS in **per-second** units (e-/s per pixel),
        matching ``noiseSky`` from ``Aperture.measure``.
    noise : float, optional
        Mean background offset if not background-subtracted (default 0).
    noise_factor : float or np.ndarray, optional
        Empirical correlated-noise factor (``noise_factor`` column from
        ``Aperture.measure``).  ``sigma*sqrt(npix)`` assumes independent
        pixels and under-predicts the aperture-sum scatter on resampled
        frames; the factor corrects for that.  Non-finite or sub-unity
        values fall back to 1 (inflate only).  Default 1.

    Returns
    -------
    beta : float or np.ndarray
        Detection confidence in [0, 1]. Higher values indicate a more
        confident detection above the threshold.
    """
    # abs() keeps detection confidence symmetric: a -5 sigma dip on a
    # difference image is as significant as a +5 sigma peak (consistent
    # with the beta_psf fix, BUG-5).  The sign is checked separately in
    # the detection logic (main.py is_detection), so this only affects
    # the confidence value, not the detection decision.
    source_flux = np.abs(flux_aperture - noise * npix)

    _nf = np.asarray(noise_factor, dtype=float)
    _nf = np.where(np.isfinite(_nf) & (_nf > 1.0), _nf, 1.0)
    sigma_aperture = sigma * np.sqrt(npix) * _nf
    # Guard against division by zero.
    sigma_aperture = np.maximum(sigma_aperture, np.finfo(float).tiny)

    # z-score: how far the measured flux is above the n-sigma threshold
    z = ((n * sigma_aperture) - source_flux) / (np.sqrt(2) * sigma_aperture)

    beta = np.clip(0.5 * (1 - erf(z)), 0.0, 1.0)
    return beta


def beta_psf(n, flux_psf, flux_psf_err):
    """
    Detection confidence (beta) for a source using PSF flux and its uncertainty.

    Uses the fitted flux and its error to compute how confidently the source
    is above the n-sigma detection threshold. Prefer this over aperture-based
    beta when PSF photometry is available, as it uses the actual measurement
    uncertainty.

    Parameters
    ----------
    n : float
        Detection threshold in sigma (e.g., 3 for 3*sigma).
    flux_psf : float or np.ndarray
        PSF-fitted flux.
    flux_psf_err : float or np.ndarray
        Uncertainty on the PSF flux (1-sigma).

    Returns
    -------
    beta : float or np.ndarray
        Detection confidence in [0, 1]. Higher values indicate a more
        confident detection above the threshold.
    """
    # |flux| keeps detection confidence symmetric (a -5 sigma dip is as
    # significant as a +5 sigma peak); needed for inverted fits where
    # flux_PSF is negative.
    flux_abs = np.abs(np.asarray(flux_psf, dtype=float))
    err = np.maximum(np.asarray(flux_psf_err, dtype=float), np.finfo(float).tiny)
    # Threshold flux = n * (1-sigma error); z-score for "flux above threshold".
    # z may overflow to +/-inf for extreme flux/error values; erf saturates
    # there, so the result is still correct and the fp warning is noise.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = (n * err - flux_abs) / (np.sqrt(2) * err)
    beta = np.clip(0.5 * (1 - erf(z)), 0.0, 1.0)
    return beta


# --- Console layout constants -------------------------------------------
# One fixed rule width per heading level, one indent unit, one column
# gap: every banner, subheader, and table lands on the same columns, so a
# scan down the log finds straight edges.  '=' frames major sections at
# 80 columns, which still fits the narrowest handler budget (the
# "[WARNING] " tag reserve leaves 80 of the 90-column console width);
# '-' frames step subheaders and table titles at 70.
LOG_HEADER_WIDTH = 80
LOG_SUBHEADER_WIDTH = 70
LOG_INDENT = "  "
LOG_COL_GAP = "  "


def log_step(msg: str) -> str:
    """
    Framed subheader for pipeline steps::

        ----------------------------------------------------------------------
        X
        ----------------------------------------------------------------------

    Subordinate to ``border_msg`` section banners ('=' rules); prefer for
    routine stages inside a major section.
    """
    return border_msg(msg, body="-")


def _cell_text(c) -> str:
    """Cell text as it will be emitted: ASCII-folded, tabs as spaces.

    ``normalize_log_message`` applies the same folding downstream, so
    measuring this form keeps computed column widths equal to the
    rendered ones.
    """
    return _to_ascii(str(c)).replace("\t", "    ")


def _framed_lines(title: str, char: str, width: int) -> list[str]:
    """Rule / title / rule lines for a framed heading."""
    t = _cell_text(str(title).strip())
    if len(t) > width:
        t = t[: width - 3] + "..."
    return [char * width, t, char * width]


def border_msg(
    msg: str,
    body: str = "=",
    corner: str = "+",
    metadata: str | None = None,
    width: int | None = None,
    use_ansi: bool | None = None,
) -> str:
    """
    Section banner for major log sections::

        ================================================================================
        Title
        ================================================================================

    Parameters
    ----------
    msg : str
        Section title, framed by full-width rules above and below.
    body : str
        Rule character ('=' for major sections, '-' for sub-sections).
    corner : str
        Unused; kept for backward compatibility with older call sites.
    metadata : str | None
        Optional second line inside the frame.
    width : int | None
        Rule width; defaults to LOG_HEADER_WIDTH for '=' banners and
        LOG_SUBHEADER_WIDTH for everything else.
    use_ansi : bool | None
        Unused; kept for backward compatibility.

    Example:
        logging.info(border_msg("Template preparation", metadata="align=SWarp catalog=Gaia"))
    """
    text = str(msg).strip()
    if not text:
        return ""
    rule = str(body or "=")[0]
    if width is None:
        width = LOG_HEADER_WIDTH if rule == "=" else LOG_SUBHEADER_WIDTH
    lines = _framed_lines(text, rule, int(width))
    if metadata:
        meta_lines = []
        for seg in _cell_text(str(metadata).strip()).splitlines() or [""]:
            meta_lines.extend(
                textwrap.wrap(
                    seg,
                    width=max(1, int(width)),
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        lines[-1:-1] = meta_lines
    # Leading newline separates the banner from dense output above it.
    return "\n" + "\n".join(lines)


def _autophot_version() -> str:
    """
    Best-effort AutoPhOT version string.

    The pyproject.toml next to the code wins over install metadata: editable
    installs and PYTHONPATH runs keep __file__ in the source tree, where the
    checkout's declared version is newer than any install-time snapshot.
    """
    try:
        import re
        from pathlib import Path

        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        m = re.search(r'^\s*version\s*=\s*"([^"]+)"', pyproject.read_text(), re.M)
        if m:
            return m.group(1)
    except Exception:
        pass
    try:
        from importlib.metadata import version as pkg_version

        return pkg_version("autophot")
    except Exception:
        return "unknown"


def autophot_logo(
    version: str | None = None,
    title: str | None = None,
    width: int = LOG_HEADER_WIDTH,
) -> str:
    """
    Startup banner with the AutoPhOT wordmark and package version::

        ================================================================================

                                    A u t o P h O T
                                      v1.5.0

        ================================================================================

    version : str | None
        Version string to print under the wordmark; resolved from the
        pyproject.toml beside the code, or installed package metadata,
        when omitted.
    title : str | None
        Optional stage label printed under the version line (e.g. the
        section this banner opens).
    """
    if version is None:
        version = _autophot_version()
    w = int(width)
    lines = [
        "=" * w,
        "",
        "A u t o P h O T".center(w).rstrip(),
        f"v{version}".center(w).rstrip()[:w],
    ]
    if title:
        lines.append(str(title).center(w).rstrip()[:w])
    lines += ["", "=" * w]
    return "\n" + "\n".join(lines)


def ascii_kv(
    title: str, pairs, width: int = LOG_SUBHEADER_WIDTH, framed: bool = False
) -> str:
    """
    Key/value block with dotted leaders.

    Every value starts on the same column and wraps back to that column
    instead of being cut at the frame edge:

        Title:
          label ........... value
          longer label .... long value that keeps
                            its column

    With ``framed=True`` it is boxed in '=' rules for major blocks:

        ========================================================================
        Title
        ========================================================================
          label ........... value
        ========================================================================
    """
    rows = [(_cell_text(k).rstrip(), _cell_text(v)) for k, v in pairs]
    if not rows:
        return ""
    width = int(width)
    label_w = max(max(len(k) for k, _ in rows), 8)
    # One value column for every row; the longest label keeps a 3-dot
    # leader.  Clamp so a few value characters remain before the edge.
    val_col = label_w + len(LOG_INDENT) + 5
    val_col = min(val_col, max(len(LOG_INDENT) + 4, width - 8))
    lines = []
    if framed:
        lines.extend(_framed_lines(str(title).strip(), "=", width))
    else:
        lines.append(f"{_cell_text(str(title).strip())}:")
    for k, v in rows:
        dots = "." * max(3, val_col - len(LOG_INDENT) - len(k) - 2)
        lead = f"{LOG_INDENT}{k} {dots}"
        val_x = len(lead) + 1
        avail = max(1, width - val_x)
        segs = []
        for piece in v.splitlines() or [""]:
            segs.extend(
                textwrap.wrap(
                    piece,
                    width=avail,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        if segs == [""]:
            lines.append(lead.rstrip())
            continue
        lines.append(f"{lead} {segs[0]}".rstrip())
        cont = " " * val_x
        lines.extend(cont + s for s in segs[1:])
    if framed:
        lines.append("=" * width)
    return "\n" + "\n".join(lines)


def ascii_table(title: str, headers, rows, width: int = LOG_SUBHEADER_WIDTH) -> str:
    """
    Column table framed in '-' rules.

    Columns whose cells are mostly numbers right-align so digits compare
    by column; missing-value markers (``nan``, ``inf``, ``n/a``, ``-``)
    count as numeric so they do not flip the alignment.  Cells and
    headers that do not fit ``width`` wrap onto aligned continuation
    lines - no emitted line exceeds ``width``, so the downstream log
    wrapper can never break the columns:

        ----------------------------------------------------------------------
        Title
        ----------------------------------------------------------------------
          Method      ZP    err    N
          ------  ------  -----  ---
          AP      24.547  0.003  159
        ----------------------------------------------------------------------

    Rows shorter than ``headers`` pad with empty cells; extra cells are
    dropped.
    """
    _NUM_MISSING = frozenset(
        {"", "-", "nan", "inf", "+inf", "-inf", "n/a", "na", "none", "null"}
    )

    def _is_numeric_cell(c: str) -> bool:
        c = c.strip()
        if c.lower() in _NUM_MISSING:
            # Missing-value markers keep the column's numeric alignment.
            return True
        if "+/-" in c:
            parts = [p.strip() for p in c.split("+/-")]
            return len(parts) == 2 and all(_is_numeric_cell(p) for p in parts)
        try:
            float(c)
            return True
        except ValueError:
            return False

    headers = [_cell_text(h) for h in headers]
    rows = [[_cell_text(c) for c in r] for r in rows]
    if not headers or not rows:
        return ""
    width = int(width)
    ncols = len(headers)

    def _segs(c: str) -> list[str]:
        # Explicit newlines are cell structure, not prose to reflow.
        return c.splitlines() or [""]

    num_col = []
    for i in range(ncols):
        vals = [r[i] for r in rows if i < len(r)]
        n_num = sum(1 for v in vals if _is_numeric_cell(v))
        num_col.append(2 * n_num >= max(1, len(vals)))

    # Column width is driven by the longest unbroken segment; explicit
    # cell newlines do not inflate the column.
    col_w = [max(len(s) for s in _segs(h)) for h in headers]
    for r in rows:
        for i in range(min(ncols, len(r))):
            for seg in _segs(r[i]):
                col_w[i] = max(col_w[i], len(seg))

    # Shrink the widest columns until the body fits `width`.  Headers get
    # no floor - they wrap like cells - so over-wide headers cannot push
    # the table past its frame.
    pad_w = len(LOG_INDENT) + len(LOG_COL_GAP) * (ncols - 1)
    budget = width - pad_w
    while sum(col_w) > budget:
        wide = [k for k in range(ncols) if col_w[k] > 1]
        if not wide:
            break
        col_w[max(wide, key=lambda k: col_w[k])] -= 1

    def _wrap(c: str, i: int) -> list[str]:
        out = []
        for seg in _segs(c):
            out.extend(
                textwrap.wrap(
                    seg,
                    width=max(col_w[i], 1),
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        return out or [""]

    def _emit(cells) -> list[str]:
        wrapped = [_wrap(cells[i] if i < len(cells) else "", i) for i in range(ncols)]
        out = []
        for k in range(max(len(w) for w in wrapped)):
            out.append(
                LOG_INDENT
                + LOG_COL_GAP.join(
                    (
                        (w[k] if k < len(w) else "").rjust(col_w[i])
                        if num_col[i]
                        else (w[k] if k < len(w) else "").ljust(col_w[i])
                    )
                    for i, w in enumerate(wrapped)
                ).rstrip()
            )
        return out

    lines = []
    if title:
        lines.extend(_framed_lines(str(title), "-", width))
    else:
        lines.append("-" * width)
    lines.extend(_emit(headers))
    lines.append(LOG_INDENT + LOG_COL_GAP.join("-" * col_w[i] for i in range(ncols)))
    for r in rows:
        lines.extend(_emit(r))
    lines.append("-" * width)
    return "\n" + "\n".join(lines)


def ascii_card(title: str, lines, width: int = LOG_SUBHEADER_WIDTH) -> str:
    """
    Framed free-text block for errors, warnings, and explanatory cards:

        ========================================================================
        Title
        ========================================================================
          some explanatory line
          another line
        ========================================================================
    """
    body = [str(l) for l in lines]
    if not any(l.strip() for l in body):
        return ""
    out = _framed_lines(str(title).strip(), "=", width)
    for l in body:
        if not l.strip():
            out.append("")
            continue
        for seg in _cell_text(l).splitlines() or [""]:
            for wseg in textwrap.wrap(
                seg,
                width=max(1, width - 4),
                break_long_words=True,
                break_on_hyphens=False,
            ) or [""]:
                out.append(f"{LOG_INDENT}{wseg}")
    out.append("=" * width)
    return "\n" + "\n".join(out)


def stat_block(label: str, *lines: str, width: int = LOG_SUBHEADER_WIDTH) -> str:
    """
    Labeled stats block: the first value follows ``Label:`` and continuation
    lines align under the value column.  Entries longer than ``width``
    wrap back to that column::

        Label:    first
                  second
                  third

    ``lines`` are pre-formatted strings; blank entries are dropped.
    """
    label = _cell_text(str(label).rstrip())
    rows = [_cell_text(ln) for ln in lines if str(ln).strip()]
    if not rows:
        return label
    val_col = len(label) + 4
    avail = max(1, int(width) - val_col)
    pad = " " * val_col
    out = []
    for i, r in enumerate(rows):
        segs = []
        for piece in r.splitlines() or [""]:
            segs.extend(
                textwrap.wrap(
                    piece,
                    width=avail,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        if i == 0:
            out.append(f"{label}    {segs[0]}")
        else:
            out.append(pad + segs[0])
        out.extend(pad + s for s in segs[1:])
    return "\n".join(out)


def stat_pairs(pairs, width: int = LOG_SUBHEADER_WIDTH) -> str:
    """
    ``Label:``/value pairs, one per line, values sharing one column.
    Values longer than ``width`` wrap back under the value column::

        Image FWHM:    3.42 px
        Image seeing:  1.37 arcsec
    """
    rows = [(_cell_text(k).rstrip(), _cell_text(v)) for k, v in pairs if str(v).strip()]
    if not rows:
        return ""
    label_w = max(len(k) for k, _ in rows)
    val_col = label_w + 2
    avail = max(1, int(width) - val_col)
    out = []
    for k, v in rows:
        segs = []
        for piece in v.splitlines() or [""]:
            segs.extend(
                textwrap.wrap(
                    piece,
                    width=avail,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        out.append(f"{k.ljust(label_w)}  {segs[0]}".rstrip())
        out.extend(" " * val_col + s for s in segs[1:])
    return "\n".join(out)


def metrics_table(
    metrics: dict[str, tuple],
    title: str | None = None,
    width: int = LOG_SUBHEADER_WIDTH,
) -> str:
    """
    Format a compact two-column metrics table.

    Parameters
    ----------
    metrics : dict[str, tuple]
        Dictionary of label -> (value, unit_or_note)
        Example: {"Seeing FWHM": (3.5, "px"), "Zeropoint": (25.34, "mag")}
    title : str | None
        Optional title line printed above the table
    width : int
        Total width of the formatted block

    Returns
    -------
    str
        Formatted multi-line string ready for logging.info()
    """
    if not metrics:
        return ""
    pairs = [
        (label, f"{value} {unit}".strip()) for label, (value, unit) in metrics.items()
    ]
    return ascii_kv(title or "Metrics", pairs, width=width, framed=True)


def compact_status(filename: str, results: dict) -> str:
    """
    One-line status summary for completed image processing.

    Parameters
    ----------
    filename : str
        Base filename (will be truncated if too long)
    results : dict
        Must contain keys: 'mag', 'mag_err', 'snr', 'detected' (bool),
        optionally 'zp', 'n_cal', 'template'

    Example output:
        OK SN2024pba_ZTF_r.fits  r=18.34+/-0.03  S/N=12.5  OK Detection
    """
    base = os.path.basename(filename)
    if len(base) > 30:
        base = "..." + base[-27:]

    mag = results.get("mag", float("nan"))
    mag_err = results.get("mag_err", float("nan"))
    snr = results.get("snr", float("nan"))
    detected = results.get("detected", False)
    zp = results.get("zp")
    n_cal = results.get("n_cal")

    parts = [f"{'OK' if detected else 'o'} {base:>30}"]

    if np.isfinite(mag) and np.isfinite(mag_err):
        parts.append(f"m={mag:.2f}+/-{mag_err:.2f}")

    if np.isfinite(snr):
        parts.append(f"S/N={snr:.1f}")

    if zp is not None and np.isfinite(zp):
        parts.append(f"zp={zp:.2f}")

    if n_cal is not None:
        parts.append(f"cal={n_cal}")

    parts.append("OK Detection" if detected else "o Limit")

    return "  ".join(parts)


# Telescope/instrument config: images must have FITS header keywords TELESCOP and INSTRUME.
# telescope.yml in the working dir lists all telescopes; each entry follows the structure below.
# Top level: TELESCOP value (e.g. "1m0-01", "ESO-NTT", "Palomar 48-inch"). Under each:
#   INSTRUME: instrument name -> instrument config dict.
#
# Instrument config entry structure (build telescope.yml entries from this):
INSTRUMENT_ENTRY_STRUCTURE = {
    "Name": "",  # Human-readable label, e.g. "TELESCOP+INSTRUME"
    "filter_key_0": "FILTER",
    "mjd": "MJD-OBS",
    "date": "DATE-OBS",
    "gain": "GAIN",
    "saturate": "SATURATE",
    "readnoise": "RDNOISE",
    "airmass": "AIRMASS",
    "exptime": "EXPTIME",
    "pixel_scale": 0.4,  # float, arcsec/pixel
    # Filter mappings: header value -> catalog band (e.g. "gp": "g", "rp": "r", "ip": "i")
}

# Built-in fallback when telescope.yml is missing (one example; add others to telescope.yml).
BUILTIN_TELESCOPE_DEFAULTS = {
    # Catch-all for images with missing/empty TELESCOP and/or INSTRUME.
    "unknown": {
        "INSTRUME": {
            "unknown": {
                "Name": "unknown",
                "filter_key_0": "FILTER",
                "mjd": "MJD-OBS",
                "date": "DATE-OBS",
                "gain": "GAIN",
                "saturate": "SATURATE",
                "readnoise": "RDNOISE",
                "airmass": "AIRMASS",
                "exptime": "EXPTIME",
                "pixel_scale": 0.4,
            },
        },
    },
    "Palomar 48-inch": {
        "INSTRUME": {
            "ZTF/MOSAIC": {
                "Name": "Palomar 48-inch+ZTF/MOSAIC",
                "filter_key_0": "FILTER",
                "ZTF_g": "g",
                "ZTF_r": "r",
                "ZTF_i": "i",
                "ZTFg": "g",
                "ZTFr": "r",
                "ZTFi": "i",
                "ztf_g": "g",
                "ztf_r": "r",
                "ztf_i": "i",
                "mjd": "OBSMJD",
                "date": "DEC_RATE",
                "gain": "GAIN",
                "saturate": "SATURATE",
                "readnoise": "RDNOISE",
                "airmass": "AIRMASS",
                "exptime": "EXPTIME",
                "pixel_scale": 0.4,
            },
            "ZTF": {
                "Name": "Palomar 48-inch+ZTF",
                "filter_key_0": "FILTER",
                "ZTF_g": "g",
                "ZTF_r": "r",
                "ZTF_i": "i",
                "ZTFg": "g",
                "ZTFr": "r",
                "ZTFi": "i",
                "ztf_g": "g",
                "ztf_r": "r",
                "ztf_i": "i",
                "mjd": "OBSMJD",
                "date": "DEC_RATE",
                "gain": "GAIN",
                "saturate": "SATURATE",
                "readnoise": "RDNOISE",
                "airmass": "AIRMASS",
                "exptime": "EXPTIME",
                "pixel_scale": 0.4,
            },
        },
    },
    "SDSS": {
        "INSTRUME": {
            "SDSS": {
                "Name": "SDSS",
                "filter_key_0": "FILTER",
                "g": "g",
                "r": "r",
                "i": "i",
                "z": "z",
                "u": "u",
                "mjd": "MJD-OBS",
                "date": "DATE-OBS",
                "gain": "GAIN",
                "exptime": "EXPTIME",
                "pixel_scale": 0.4,
            },
        },
    },
    "2MASS": {
        "INSTRUME": {
            "2MASS": {
                "Name": "2MASS",
                "filter_key_0": "FILTER",
                "J": "J",
                "H": "H",
                "K": "K",
                "Ks": "K",
                "K": "K",
                "mjd": "MJD-OBS",
                "date": "DATE-OBS",
                "gain": "GAIN",
                "exptime": "EXPTIME",
                "pixel_scale": 1.0,
            },
        },
    },
    "ESO-VST": {
        "INSTRUME": {
            "OMEGACAM": {
                "Name": "ESO-VST/OMEGACAM",
                "filter_key_0": "FILTER",
                "g": "g",
                "r": "r",
                "i": "i",
                "z": "z",
                "u": "u",
                "g_SDSS": "g",
                "r_SDSS": "r",
                "i_SDSS": "i",
                "u_SDSS": "u",
                "mjd": "MJD-OBS",
                "date": "DATE-OBS",
                "gain": "GAIN",
                "exptime": "EXPTIME",
                "pixel_scale": 0.21,
            },
        },
    },
    "ESO-VISTA": {
        "INSTRUME": {
            "VIRCAM": {
                "Name": "ESO-VISTA/VIRCAM",
                "filter_key_0": "FILTER",
                "J": "J",
                "H": "H",
                "K": "K",
                "Ks": "K",
                "mjd": "MJD-OBS",
                "date": "DATE-OBS",
                "gain": "GAIN",
                "exptime": "EXPTIME",
                "pixel_scale": 0.34,
            },
        },
    },
}

# Instrument block keys in telescope.yml (only INSTRUME is supported).
INSTRUMENT_BLOCK_KEYS = ("INSTRUME",)


def get_instrument_config(telescope_data, telescope, instrument):
    """
    Resolve instrument config from telescope_data using INSTRUME only.
    Returns (block_key, config) e.g. ("INSTRUME", {...}) or (None, None) if not found.
    """
    tele_block = telescope_data.get(telescope) or {}
    for block_key in INSTRUMENT_BLOCK_KEYS:
        inst_block = tele_block.get(block_key) or {}
        if instrument in inst_block:
            return block_key, inst_block[instrument]
    return None, None


def load_telescope_config(wdir):
    """
    Load telescope.yml from wdir and merge with built-in defaults.
    Images must have TELESCOP and INSTRUME header keywords; telescope.yml lists
    all supported telescopes/instruments. User config overrides built-in.
    Returns merged dict keyed by TELESCOP then INSTRUME.
    """
    logger = logging.getLogger(__name__.rsplit(".", 1)[-1])
    out = copy.deepcopy(BUILTIN_TELESCOPE_DEFAULTS)

    # Only load from wdir telescope.yml (wdir-specific configuration)
    user_path = os.path.join(wdir, "telescope.yml")
    loaded_sources = []

    def _safe_load_yaml(path):
        try:
            if path and os.path.isfile(path):
                with open(path, "r") as stream:
                    data = yaml.safe_load(stream) or {}
                if data:
                    loaded_sources.append(os.path.abspath(path))
                return data
        except Exception:
            pass
        return {}

    def _deep_merge_into(base_out, loaded):
        # Deep-merge config into base: per-telescope and per-instrument entries are merged,
        # so an override of e.g. pixel_scale does not wipe existing filter mappings.
        if not isinstance(loaded, dict):
            return base_out
        for tele, block in loaded.items():
            base = base_out.get(tele, {})
            if not isinstance(base, dict):
                base = {}
            if not isinstance(block, dict):
                base_out[tele] = base
                continue
            for key, value in block.items():
                if key == "INSTRUME" and isinstance(value, dict):
                    inst_block = base.get("INSTRUME", {})
                    if not isinstance(inst_block, dict):
                        inst_block = {}
                    for inst_name, inst_cfg in value.items():
                        base_inst_cfg = inst_block.get(inst_name, {})
                        if not isinstance(base_inst_cfg, dict):
                            base_inst_cfg = {}
                        base_inst_cfg.update(inst_cfg or {})
                        inst_block[inst_name] = base_inst_cfg
                    base["INSTRUME"] = inst_block
                else:
                    base[key] = value
            base_out[tele] = base
        return base_out

    out = _deep_merge_into(out, _safe_load_yaml(user_path))
    if loaded_sources:
        logger.debug("telescope.yml loaded from: %s", " (merged) ".join(loaded_sources))
    else:
        logger.info(
            "telescope.yml: using built-in defaults only (no file found at %r)",
            user_path,
        )
    return out


def compute_target_crowding(
    image,
    center_xy,
    box_half_size=50,
    nsigma=3.0,
    npixels=5,
    deblend=True,
    deblend_nlevels=32,
    deblend_contrast=0.001,
    neighbor_radius_pix=30.0,
    mask_dilate_pix=2,
    max_neighbors=50,
):
    """
    Compute a simple crowded-field diagnostic around a target position.

    Returns a dict with:
      - ok: bool
      - crowding_radius_pix, box_half_size
      - n_sources_total (in cutout)
      - n_neighbors_within_radius
      - nearest_neighbor_sep_pix (or None)
      - segmentation (2D int array, cutout coordinates; 0=background)
      - neighbor_mask (2D bool array, cutout coordinates; True=neighbor pixels)
      - neighbors (list of dicts with x_pix,y_pix,sep_pix in full-image pixels,
        plus cen_err_pix = propagated 1-sigma centroid error and seg_flags =
        photutils 3.1 segmentation quality flags)
    """
    import numpy as np

    cx, cy = center_xy
    if cx is None or cy is None:
        return {"ok": False, "reason": "center_xy is None"}

    try:
        cx = float(cx)
        cy = float(cy)
    except Exception:
        return {"ok": False, "reason": "center_xy not numeric"}

    ny, nx = image.shape[:2]
    x0 = int(max(0, np.floor(cx - box_half_size)))
    x1 = int(min(nx, np.ceil(cx + box_half_size + 1)))
    y0 = int(max(0, np.floor(cy - box_half_size)))
    y1 = int(min(ny, np.ceil(cy + box_half_size + 1)))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return {"ok": False, "reason": "cutout too small"}

    cut = np.asarray(image[y0:y1, x0:x1], dtype=float)
    if not np.any(np.isfinite(cut)):
        return {"ok": False, "reason": "cutout all non-finite"}

    # MAD-based background / noise estimate (resistant to outliers).
    finite = cut[np.isfinite(cut)]
    med = np.median(finite)
    mad = np.median(np.abs(finite - med))
    sigma = 1.4826 * mad if np.isfinite(mad) and mad > 0 else np.std(finite)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = np.nanstd(finite)
    if not np.isfinite(sigma) or sigma <= 0:
        return {"ok": False, "reason": "cannot estimate noise"}

    # Segmentation/deblending (photutils) with safe fallbacks
    try:
        from photutils.segmentation import (
            detect_sources,
            detect_threshold,
            deblend_sources,
            SourceCatalog,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"photutils.segmentation unavailable: {exc}"}

    threshold = detect_threshold(cut, n_sigma=nsigma, background=med, error=sigma)
    segm = detect_sources(cut, threshold, n_pixels=npixels)
    if segm is None:
        return {
            "ok": True,
            "crowding_radius_pix": float(neighbor_radius_pix),
            "box_half_size": int(box_half_size),
            "n_sources_total": 0,
            "n_neighbors_within_radius": 0,
            "nearest_neighbor_sep_pix": None,
            "segmentation": np.zeros_like(cut, dtype=int),
            "neighbor_mask": np.zeros_like(cut, dtype=bool),
            "neighbors": [],
        }

    if deblend:
        try:
            segm = deblend_sources(
                cut,
                segm,
                n_pixels=npixels,
                n_levels=int(deblend_nlevels),
                contrast=float(deblend_contrast),
                n_threads=photutils_n_threads(),
            )
            # 3.1 records per-label deblend provenance on the returned
            # SegmentationImage; surface how many parents needed a
            # fallback so crowded-field logs can tell apart a real blend
            # from a spacing/too-many-markers bail.
            _fb = getattr(segm, "info", None) or {}
            n_npmin = len(_fb.get("non_positive_min_labels") or [])
            n_markers = len(_fb.get("too_many_markers_labels") or [])
            if n_npmin or n_markers:
                logger.debug(
                    "crowding deblend fallbacks: %d non-positive-min, "
                    "%d too-many-markers",
                    n_npmin,
                    n_markers,
                )
        except Exception:
            # If deblending fails, keep the original segmentation.
            pass

    seg_data = np.asarray(segm.data, dtype=int)
    n_sources_total = int(np.nanmax(seg_data))

    try:
        # The error array feeds photutils 3.1's propagated centroid
        # uncertainties (x/y_centroid_err), reported per neighbour below.
        cat = SourceCatalog(
            cut,
            segm,
            error=np.full(cut.shape, sigma),
            n_threads=photutils_n_threads(),
        )
        xcen = np.asarray(
            cat.x_centroid if hasattr(cat, "x_centroid") else cat.xcentroid
        )
        ycen = np.asarray(
            cat.y_centroid if hasattr(cat, "y_centroid") else cat.ycentroid
        )
        labels = np.atleast_1d(cat.label)
        try:
            cen_err = np.hypot(
                np.asarray(cat.x_centroid_err, float),
                np.asarray(cat.y_centroid_err, float),
            )
        except Exception:
            cen_err = np.full(xcen.shape, np.nan)
        try:
            # photutils 3.1 per-source provenance/quality flags
            # (deblended, edge_touch, non_finite_data, ...).
            seg_flags = np.asarray(cat.flags, dtype=int)
        except Exception:
            seg_flags = np.zeros(xcen.shape, dtype=int)
    except Exception:
        xcen = np.array([])
        ycen = np.array([])
        labels = np.array([])
        cen_err = np.array([])
        seg_flags = np.array([], dtype=int)

    # Convert centroids to full-image pixels
    neighbors = []
    if xcen.size and ycen.size:
        dx = (x0 + xcen) - cx
        dy = (y0 + ycen) - cy
        sep = np.hypot(dx, dy)

        # Identify the segment containing the target pixel (cutout coords)
        tx = int(np.clip(round(cx) - x0, 0, cut.shape[1] - 1))
        ty = int(np.clip(round(cy) - y0, 0, cut.shape[0] - 1))
        target_label = int(seg_data[ty, tx])

        order = np.argsort(sep)
        for idx in order[: max_neighbors + 1]:
            if not np.isfinite(sep[idx]):
                continue
            # SourceCatalog rows are label-ordered but read the label
            # explicitly rather than assuming idx+1.
            label = int(labels[idx]) if idx < len(labels) else int(idx + 1)
            # Prefer excluding by target_label if possible; otherwise exclude by sep ~ 0.
            if target_label > 0 and label == target_label:
                continue
            if sep[idx] < 1e-6:
                continue
            neighbors.append(
                {
                    "x_pix": float(x0 + xcen[idx]),
                    "y_pix": float(y0 + ycen[idx]),
                    "sep_pix": float(sep[idx]),
                    "cen_err_pix": (
                        float(cen_err[idx]) if idx < len(cen_err) else np.nan
                    ),
                    "seg_flags": (int(seg_flags[idx]) if idx < len(seg_flags) else 0),
                }
            )
        # Keep only within neighbor radius for metrics/list
        neighbors_within = [n for n in neighbors if n["sep_pix"] <= neighbor_radius_pix]
    else:
        # If we couldn't build a catalog, still provide segmentation outputs
        tx = int(np.clip(round(cx) - x0, 0, cut.shape[1] - 1))
        ty = int(np.clip(round(cy) - y0, 0, cut.shape[0] - 1))
        target_label = int(seg_data[ty, tx])
        neighbors_within = []

    # Neighbor mask: all segments except the target segment
    neighbor_mask = seg_data > 0
    if target_label > 0:
        neighbor_mask &= seg_data != target_label

    if mask_dilate_pix and mask_dilate_pix > 0 and np.any(neighbor_mask):
        try:
            from scipy.ndimage import binary_dilation

            neighbor_mask = binary_dilation(
                neighbor_mask, iterations=int(mask_dilate_pix)
            )
        except Exception:
            pass

    n_neighbors_within_radius = int(len(neighbors_within))
    nearest_neighbor_sep_pix = (
        float(min(n["sep_pix"] for n in neighbors_within)) if neighbors_within else None
    )

    return {
        "ok": True,
        "crowding_radius_pix": float(neighbor_radius_pix),
        "box_half_size": int(box_half_size),
        "n_sources_total": int(n_sources_total),
        "n_neighbors_within_radius": n_neighbors_within_radius,
        "nearest_neighbor_sep_pix": nearest_neighbor_sep_pix,
        "segmentation": seg_data,
        "neighbor_mask": np.asarray(neighbor_mask, dtype=bool),
        "neighbors": neighbors_within[:max_neighbors],
        "cutout_bbox_xyxy": (x0, x1, y0, y1),
        "cutout_center_xy": (cx - x0, cy - y0),
    }


class AutophotYaml:
    """Load and update YAML configuration files for AutoPhOT."""

    def __init__(self, filepath=None, dict_name=None, wdir=None):
        """Store path, optional sub-key, and working directory for later load/update."""
        self.filepath = filepath
        self.dict_name = dict_name
        self.wdir = wdir

    def load(self):
        """Load YAML from *filepath* and return the full dict or a named sub-key."""
        if self.wdir is not None:
            file_path = os.path.join(self.wdir, self.filepath)
        else:
            file_path = self.filepath

        with open(file_path, "r") as stream:
            var = yaml.safe_load(stream)

        if self.dict_name is not None:
            data = var[self.dict_name]
        else:
            data = var

        return data

    def update(self, tele, inst_key, inst, key, new_val):
        """Update a nested key in the YAML file under ``tele[inst_key][inst]``."""
        doc = {key: new_val}

        with open(self.filepath, "r") as yamlfile:
            cur_yaml = yaml.safe_load(yamlfile)
            cur_yaml_backup = copy.deepcopy(cur_yaml)

            try:
                cur_yaml[tele][inst_key][inst].update(doc)
            except Exception:
                cur_yaml = cur_yaml_backup

        with open(self.filepath, "w+") as yamlfile:
            yaml.safe_dump(cur_yaml, yamlfile, default_flow_style=False)

    def create(fname, data):

        import yaml
        import os

        target_name = fname

        if ".yml" not in fname:
            fname += ".yml"

        data_new = {os.path.basename(target_name.replace(".yml", "")): data}
        with open(fname, "w") as outfile:
            yaml.dump(data_new, outfile, default_flow_style=False)


# --- Input-config validation -----------------------------------------------
#
# The pipeline is driven by a plain YAML mapping; an unrecognised key was
# historically ignored, so a typo silently ran with the default value (and
# several dispatch options silently map a bad value to a fallback).  The
# helpers below compare a user-supplied config against the shipped schema and
# report entries the pipeline can never read.

# Sections AutomatedPhotometry.load() creates when the shipped file lacks
# them.  They carry no schema keys but appear in generated input.yaml files,
# so they must be part of the accepted schema (their children still check
# against the empty mapping, i.e. any key under them is unknown).
_CONFIG_LOADED_SECTIONS = (
    "preprocessing",
    "photometry",
    "templates",
    "wcs",
    "catalog",
    "cosmic_rays",
    "fitting",
    "source_detection",
    "limiting_magnitude",
    "alignment",
    "template_subtraction",
    "stacking",
    "background",
    "zeropoint",
    "error",
    "psf",
    "target_photometry",
)

# Top-level keys that carry runtime-injected data, not user options.
# ``name_prefix``/``objname`` come from the TNS resolution (autophot.py) and
# are read back by plot.py/limits.py for display names; ``variable_sources``
# is the SIMBAD enrichment payload.  All three land in the generated
# input.yaml, so they must round-trip validation.
_CONFIG_DATA_KEYS = frozenset({"variable_sources", "name_prefix", "objname"})

# Removed keys that older configs may still carry; warn rather than
# reject - they are ignored, not honoured.
_CONFIG_REMOVED_KEYS = frozenset(
    {
        "template_subtraction.zogy_update",
        # 2026-11 audit: no consumer anywhere in the package.
        "wcs.code_tolerance",
        "host_model.engine",
        "template_subtraction.alignment_clustered_span_frac",
        "template_subtraction.alignment_clustered_quadrant_frac",
        "photometry.psf_adaptive_smoothing_kernel",
        "background.local_interp_order",
        "background.global_interp_order",
        # 2026-11 audit follow-up: no-op compat flags and a parameter that
        # was documented but never read (upper_limit_snr; the limiting-mag
        # snr_thresholds list supplies the SNU convention instead).
        "photometry.upper_limit_snr",
        "photometry.apply_aperture_correction",
        "photometry.oversample_psf_fwhm",
        "background.global_interpolator",
        "background.local_interpolator",
    }
)

# Renamed keys still honoured at point of use; warn rather than reject.
_CONFIG_DEPRECATED_KEYS = {
    "photometry.psf_contam_asymmetry_frac": "photometry.psf_contam_asymmetry_sigma",
    "photometry.psf_contam_radial_reversal_frac": (
        "photometry.psf_contam_radial_reversal_sigma"
    ),
    "template_subtraction.sfft_sky_subtract": "template_subtraction.sky_subtract",
    "template_subtraction.zogy_sky_subtract": "template_subtraction.sky_subtract",
    "template_subtraction.sfft_forceconv": "template_subtraction.forceconv",
    "template_subtraction.zogy_forceconv": "template_subtraction.forceconv",
    "template_subtraction.alignment_max_p95_px": (
        "template_subtraction.alignment_max_p90_px"
    ),
    "template_subtraction.skip_resampling": "template_subtraction.resample_mode",
    "cosmic_rays.use_lacosmic": "cosmic_rays.cr_backend",
}

# Options whose values come from a fixed dispatch set.  Comparisons are
# case-insensitive.  A bad value otherwise degrades silently (forceconv maps
# to REF) or to a mid-run warning (finder, alignment_method).
_CONFIG_ENUM_VALUES = {
    "template_subtraction.method": {"sfft", "hotpants", "zogy", "auto", "lutra"},
    "template_subtraction.lutra_shift_method": {"auto", "wcs", "fft"},
    "stacking.method": {"swarp", "scamp_swarp", "lutra"},
    "template_subtraction.forceconv": {"auto", "ref", "sci"},
    "template_subtraction.zogy_nan_fill": {"median", "zero"},
    "template_subtraction.alignment_method": {
        "spalipy",
        "swarp",
        "reproject",
        "astroalign",
        "tweakwcs",
        "chi2_shift",
    },
    "alignment.reproject_method": {"exact", "adaptive", "interp"},
    "wcs.solver": {"astrometry", "astrometry.net", "scamp"},
    "background.fwhm_unit": {"pixels", "arcsec"},
    "source_detection.finder": {
        "dao",
        "daofind",
        "daostarfinder",
        "iraf",
        "starfind",
        "irafstarfinder",
    },
    "zeropoint.fit_method": {"mcmc", "odr", "ransac"},
    "limiting_magnitude.recovery_method": {
        "auto",
        "psf",
        "ap",
        "emcee",
        "mcmc",
    },
    "limiting_magnitude.completeness_solver": {
        "bisect",
        "logistic_mle",
        "logistic_emcee",
    },
    "catalog.use_catalog": {
        "gaia",
        "gaia_custom",
        "auto",
        "pan_starrs",
        "panstarrs",
        "sdss",
        "legacy",
        "apass",
        "2mass",
        "refcat",
        "tic",
        "skymapper",
        "custom",
    },
}

_CONFIG_SCHEMA_CACHE = None


def load_default_input_schema() -> dict:
    """Return the accepted config-key schema: autophot/data/default_input.yml plus
    the empty sections AutomatedPhotometry.load() creates, so a generated
    input.yaml round-trips validation cleanly.  Cached; do not mutate."""
    global _CONFIG_SCHEMA_CACHE
    if _CONFIG_SCHEMA_CACHE is not None:
        return _CONFIG_SCHEMA_CACHE
    path = Path(data_path("default_input.yml"))
    with open(path, "r") as f:
        schema = yaml.safe_load(f) or {}
    schema = schema.get("default_input", schema)
    for _k in _CONFIG_LOADED_SECTIONS:
        schema.setdefault(_k, {})
    _CONFIG_SCHEMA_CACHE = schema
    return schema


def config_schema_key_paths(schema=None) -> list:
    """Flatten the schema to a list of dotted key paths (for suggestions)."""
    schema = load_default_input_schema() if schema is None else schema
    out = []

    def _walk(node, prefix):
        for key, val in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.append(path)
            if isinstance(val, dict):
                _walk(val, path)

    _walk(schema, "")
    return out


def find_unknown_config_keys(config, schema=None):
    """Return ``(unknown, deprecated, removed)`` sorted lists of dotted key
    paths in *config*.

    ``unknown``: keys absent from the schema (typos, stale names, a scalar
    where a section mapping is expected).  ``deprecated``: renamed keys still
    honoured at point of use.  ``removed``: keys dropped from the schema that
    older configs may still carry - ignored, but not a fatal unknown.
    ``_``-prefixed keys are runtime slots injected by the pipeline and are
    skipped at any level.
    """
    schema = load_default_input_schema() if schema is None else schema
    unknown, deprecated, removed = [], [], []

    def _walk(cfg, sch, prefix):
        for key, val in cfg.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).startswith("_"):
                continue
            if not prefix and key in _CONFIG_DATA_KEYS:
                continue
            if not isinstance(sch, dict) or key not in sch:
                if path in _CONFIG_DEPRECATED_KEYS:
                    deprecated.append(path)
                elif path in _CONFIG_REMOVED_KEYS:
                    removed.append(path)
                else:
                    unknown.append(path)
                continue
            sch_val = sch[key]
            if isinstance(val, dict) and isinstance(sch_val, dict):
                _walk(val, sch_val, path)
            elif (
                val is not None
                and isinstance(sch_val, dict)
                and sch_val
                and not isinstance(val, dict)
            ):
                # A scalar where a section mapping is expected; null is
                # 'unset' and stays legal.
                unknown.append(f"{path} (expects a mapping of options)")

    if isinstance(config, dict):
        _walk(config, schema, "")
    else:
        unknown.append("<root> (input is not a YAML mapping)")
    return sorted(unknown), sorted(deprecated), sorted(removed)


def find_invalid_config_values(config):
    """Return ``[(path, value, allowed)]`` for enum-valued options carrying an
    unrecognised value.  None/absent values skip (pipeline defaults apply); a
    mapping value (``catalog.use_catalog`` band mapping) validates its values."""
    bad = []
    for path, allowed in _CONFIG_ENUM_VALUES.items():
        node = config
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if node is None:
            continue
        if isinstance(node, dict):
            vals = list(node.values())
        elif isinstance(node, (list, tuple)):
            vals = list(node)
        else:
            vals = [node]
        for v in vals:
            if v is None:
                continue
            if str(v).strip().lower() not in allowed:
                bad.append((path, v, sorted(allowed)))
    return bad


def check_input_config(config, schema=None) -> dict:
    """Validate a user-supplied config mapping against the shipped schema.

    Returns a report dict::

        {"unknown":     [dotted paths the pipeline cannot read],
         "deprecated":  [(path, current key name)],
         "removed":     [dotted paths dropped from the schema],
         "bad_values":  [(path, value, allowed set)]}
    """
    schema = load_default_input_schema() if schema is None else schema
    unknown, deprecated, removed = find_unknown_config_keys(config, schema)
    return {
        "unknown": unknown,
        "deprecated": [(p, _CONFIG_DEPRECATED_KEYS[p]) for p in deprecated],
        "removed": removed,
        "bad_values": find_invalid_config_values(config),
    }


def strict_config_enabled() -> bool:
    """AUTOPHOT_STRICT_CONFIG env toggle (default on): strict = hard-fail on
    unaccepted parameters; off = warn only."""
    raw = str(os.environ.get("AUTOPHOT_STRICT_CONFIG", "1"))
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def format_config_errors(report: dict, source: str = "configuration") -> str:
    """Render a ``check_input_config`` report; empty report -> empty string.
    Unknown keys get a close-match suggestion from the schema."""
    from difflib import get_close_matches

    lines = []
    for path, value, allowed in report.get("bad_values", []):
        lines.append(
            f"  - {path}: invalid value {value!r} (accepted: {', '.join(allowed)})"
        )
    schema_paths = None
    for path in report.get("unknown", []):
        if schema_paths is None:
            schema_paths = config_schema_key_paths()
        close = get_close_matches(path.split(" ", 1)[0], schema_paths, n=1, cutoff=0.6)
        hint = f"  (did you mean {close[0]!r}?)" if close else ""
        lines.append(f"  - {path}: not an accepted option{hint}")
    if not lines:
        return ""
    return (
        f"Unaccepted parameter(s) found in {source}:\n"
        + "\n".join(lines)
        + "\nRemove or fix them, or set AUTOPHOT_STRICT_CONFIG=0 to downgrade "
        "this to a warning."
    )


def get_header(fpath):
    """Read a FITS header, tolerating missing extensions.

    Looks for the ``TELESCOP`` keyword across HDUs and returns the first
    matching header, merging with the primary header if needed.

    Results are cached by (path, mtime, size); call ``invalidate_fits_cache``
    after external tools modify the file.
    """
    key = _fits_cache_key(fpath)
    if key is not None:
        with _FITS_CACHE_LOCK:
            cached = _FITS_HEADER_CACHE.get(key)
            if cached is not None:
                return cached.copy()

    from astropy.io.fits import getheader
    from astropy.io import fits

    try:
        # 'ignore_missing_end' tolerates truncated files.
        with fits.open(fpath, ignore_missing_end=True) as hdul:
            hdul.verify("silentfix+ignore")

            # FITS keywords are typically uppercase; check case-insensitively for TELESCOP
            def has_telescop(header):
                return any(k.upper() == "TELESCOP" for k in header.keys())

            if has_telescop(hdul[0].header):
                headinfo = hdul[0].header.copy()
            else:
                # TELESCOP may live in an extension HDU (e.g. the image ext).
                for i in range(1, len(hdul)):
                    if has_telescop(hdul[i].header):
                        headinfo = hdul[i].header.copy()
                        break
                else:
                    headinfo = hdul[0].header.copy()
    except KeyError as e:
        # Missing or mis-cased header keys (e.g., 'Telescop').
        raise Exception(f"KeyError: The required header keyword was not found: {e}")

    except Exception as e:
        raise Exception(f"An error occurred while reading the FITS file: {e}")

    # A list header means multiple HDUs; combine them.
    if isinstance(headinfo, list):
        combined_header = headinfo[0].header

        for ext in headinfo[1:]:
            combined_header.update(ext.header)

        headinfo = combined_header

    if key is not None:
        with _FITS_CACHE_LOCK:
            _FITS_HEADER_CACHE[key] = headinfo
            _cache_evict(_FITS_HEADER_CACHE)

    return headinfo


def get_image_and_header(fpath):
    """
    Load FITS image and header with a single file open. Same semantics as
    get_image(fpath) and get_header(fpath), but avoids opening the file twice.

    Results are cached by (path, mtime, size); call ``invalidate_fits_cache``
    after external tools modify the file.

    :param fpath: Path to the FITS file.
    :return: (image, header) where image is a 2D numpy array copy and header is a copy.
    """
    global _FITS_IMAGE_CACHE_BYTES
    key = _fits_cache_key(fpath)
    if key is not None:
        with _FITS_CACHE_LOCK:
            cached = _FITS_IMAGE_CACHE.get(key)
            if cached is not None:
                img, hdr = cached
                return img.copy(), hdr.copy()

    import os
    from astropy.io import fits

    try:
        with fits.open(fpath, ignore_missing_end=True) as hdul:
            hdul.verify("silentfix+ignore")
            # Pick the best image HDU across FITS layout conventions.
            image = None
            best_hdu_idx = None

            # Strategy 1: Try 'sci' extension first (Hubble convention)
            try:
                sci_data = hdul["sci"].data
                if (
                    sci_data is not None
                    and hasattr(sci_data, "shape")
                    and len(sci_data.shape) >= 2
                ):
                    image = np.asarray(sci_data).copy()
                    # Convert integer dtypes to float32 to preserve NaNs (chip gaps)
                    if image.dtype.kind != "f":
                        image = image.astype(np.float32)
                    best_hdu_idx = hdul.index_of("sci")
                    logger.info(
                        "Using 'sci' extension (HDU %s) with shape %s",
                        best_hdu_idx,
                        image.shape,
                    )
            except (KeyError, TypeError):
                pass

            # Strategy 2: If no 'sci' extension, find best HDU with 2D+ data
            if image is None:
                candidates = []
                for i, hdu in enumerate(hdul):
                    if hdu.data is not None:
                        try:
                            test_image = np.asarray(hdu.data)
                            if (
                                hasattr(test_image, "shape")
                                and len(test_image.shape) >= 2
                            ):
                                # Prefer larger images and Primary/Image HDUs
                                score = 0
                                if isinstance(hdu, fits.PrimaryHDU):
                                    score += 10
                                elif isinstance(hdu, fits.ImageHDU):
                                    score += 5
                                score += (
                                    np.log10(test_image.size)
                                    if test_image.size > 0
                                    else 0
                                )
                                candidates.append((score, i, test_image))
                        except Exception:
                            continue

                if candidates:
                    # Sort by score and take the best candidate
                    candidates.sort(reverse=True)
                    best_score, best_idx, best_image = candidates[0]
                    image = best_image.copy()
                    # Convert integer dtypes to float32 to preserve NaNs (chip gaps)
                    if image.dtype.kind != "f":
                        image = image.astype(np.float32)
                    best_hdu_idx = best_idx
                    logger.debug(
                        "Selected HDU %s (score=%.1f) with shape %s",
                        best_idx,
                        best_score,
                        image.shape,
                    )

            # Strategy 3: Last resort - try primary HDU
            if image is None and len(hdul) > 0:
                primary_data = hdul[0].data
                if primary_data is not None:
                    try:
                        test_image = np.asarray(primary_data)
                        if hasattr(test_image, "shape"):
                            logger.debug(
                                "Using primary HDU as fallback with shape %s",
                                getattr(test_image, "shape", "no shape"),
                            )
                            image = test_image.copy()
                            # Convert integer dtypes to float32 to preserve NaNs (chip gaps)
                            if image.dtype.kind != "f":
                                image = image.astype(np.float32)
                            best_hdu_idx = 0
                    except Exception as e:
                        logger.debug("Error with primary HDU: %s", e)

            if image is None:
                # Dump HDU structure to help debug exotic FITS layouts.
                logger.debug("HDU structure analysis:")
                for i, hdu in enumerate(hdul):
                    data_info = (
                        f"shape={getattr(hdu.data, 'shape', 'None')}"
                        if hdu.data is not None
                        else "None"
                    )
                    logger.debug(
                        "  HDU %s: %s, name='%s', data=%s",
                        i,
                        hdu.__class__.__name__,
                        hdu.name,
                        data_info,
                    )
                raise Exception(
                    f"No valid 2D+ image data found in FITS file: {os.path.basename(fpath)}"
                )

            # Cube data (e.g. data+error planes) collapses to its first 2D slice.
            if hasattr(image, "shape") and len(image.shape) > 2:
                base = os.path.basename(fpath)
                logger.warning(
                    "%s has %sD data, taking first 2D slice", base, len(image.shape)
                )
                original_shape = image.shape
                while len(image.shape) > 2:
                    image = image[0]
                image = image.copy()
                logger.info("  Reshaped from %s to %s", original_shape, image.shape)
            elif not hasattr(image, "shape") or len(image.shape) < 2:
                base = os.path.basename(fpath)
                raise Exception(
                    f"Warning: {base} is not a 2D array (found {getattr(image, 'shape', 'no shape')} data)."
                )

            # Normalize big-endian FITS payloads to native byte order once:
            # every downstream ufunc on a '>f4'/'>f8' array otherwise pays a
            # byteswap copy per operation.
            if image.dtype.byteorder == ">":
                image = image.astype(image.dtype.newbyteorder("="))

            # Use the header from the same HDU as the image data so WCS
            # keywords stay paired with the pixels they describe; merge
            # TELESCOP metadata in from another HDU if needed.
            def has_telescop(header):
                return any(k.upper() == "TELESCOP" for k in header.keys())

            headinfo = hdul[best_hdu_idx].header.copy()

            if not has_telescop(headinfo):
                for i in range(len(hdul)):
                    if has_telescop(hdul[i].header):
                        # Copy TELESCOP and related instrument keywords
                        telescop_header = hdul[i].header
                        for key in telescop_header.keys():
                            if key not in headinfo and (
                                key.upper()
                                in [
                                    "TELESCOP",
                                    "INSTRUME",
                                    "FILTER",
                                    "EXPTIME",
                                    "MJD-OBS",
                                    "DATE-OBS",
                                    "GAIN",
                                    "RDNOISE",
                                    "SATURATE",
                                ]
                            ):
                                headinfo[key] = telescop_header[key]
                        break

            # Warn when integer-stored data arrives without its FITS scaling:
            # the signature of a scaled/compressed HDU rewritten with
            # do_not_scale_image_data=True (raw stored codes left in the
            # pixels, BLANK kept but BZERO/BSCALE lost).  The ~-BZERO sky
            # pedestal is absorbed by background subtraction, but SATURATE and
            # GAIN then describe physical units the data no longer uses.
            try:
                _bitpix = headinfo.get("BITPIX", -32)
                if (
                    isinstance(_bitpix, (int, np.integer))
                    and _bitpix > 0
                    and "BLANK" in headinfo
                    and "BZERO" not in headinfo
                    and "BSCALE" not in headinfo
                ):
                    _fin = np.isfinite(image)
                    if _fin.any():
                        _med = float(np.median(image[_fin]))
                        if _med < -1.0e3:
                            logger.warning(
                                "%s: integer FITS data (BITPIX=%d) with BLANK\n"
                                "    but no BZERO/BSCALE and median %.3g ADU -\n"
                                "    the file looks like raw stored integers\n"
                                "    whose scaling was stripped. Sky level,\n"
                                "    SATURATE and flux scales may be in stored\n"
                                "    units; re-export the file with scaling\n"
                                "    applied.",
                                os.path.basename(fpath),
                                _bitpix,
                                _med,
                            )
            except Exception:
                pass

            if key is not None:
                with _FITS_CACHE_LOCK:
                    _FITS_IMAGE_CACHE[key] = (image, headinfo)
                    _FITS_IMAGE_CACHE_BYTES += image.nbytes
                    _cache_evict(_FITS_IMAGE_CACHE)
            return image, headinfo
    except KeyError as e:
        raise Exception(f"KeyError: The required header keyword was not found: {e}")
    except Exception as e:
        raise Exception(f"An error occurred while reading the FITS file: {e}")


def get_image(fpath):
    """Load a 2-D image array from a FITS file.

    Tries the ``sci`` extension first, then falls back to the primary HDU.
    Raises if the data is not 2-D.
    """
    import os
    from astropy.io import fits

    try:
        image = fits.getdata(fpath, extname="sci")

    except Exception:
        image = fits.getdata(fpath)

    # float32 preserves NaNs (chip gaps); integer dtypes cannot.
    if image.dtype.kind != "f":
        image = image.astype(np.float32)

    if len(image.shape) != 2:
        base = os.path.basename(fpath)
        raise Exception(f"Warning: {base} is not a 2D array.")

    return image


def _celestial_wcs(header):
    """Return a usable WCS for *header*, or None when it carries none."""
    try:
        w = WCS(header)
        return w if w.has_celestial else None
    except Exception:
        return None


def external_weight_to_rms(
    weight_path,
    ref_sigma: np.ndarray,
    target_header,
) -> Optional[np.ndarray]:
    """
    Fold a companion weight/noise map into a measured RMS map.

    Delivered reductions often ship a SWarp-style ``<base>.weight.fits``
    (inverse-variance-like; high = deeper) next to each image, while
    every AutoPhOT noise consumer (SExtractor ``MAP_RMS``, HOTPANTS
    ``-ini``/``-tni``) expects a sigma map.  Maps written by this
    pipeline carry ``MAPTYPE = 'RMS'`` and are already sigma maps.

    The external map supplies the spatial noise structure; the measured
    ``ref_sigma`` supplies the absolute scale, since a delivered weight
    is relative depth rather than a calibrated variance.  RMS-typed
    maps are re-anchored the same way: their shape is trusted, their
    absolute calibration is not.  Each map kind
    is resampled in its natural space: weight maps interpolate the
    weight itself (the SWarp coverage convention, tapering at edges),
    while RMS maps interpolate variance (``m^2``) so a coverage boundary
    keeps the noisier side - the safe bias for significance maps.
    Weight-type maps apply ``rel = 1/sqrt(w/median(w))``; RMS-type maps
    apply ``rel = sqrt(v/median(v))``, which reduces to ``m/median(m)``
    on the native grid.  Pixels outside the delivered footprint
    (weight <= 0 or non-finite) become NaN, matching the masked-RMS
    convention used elsewhere.

    Returns the combined map on ``ref_sigma``'s grid, or None when the
    companion is unusable - the caller then keeps ``ref_sigma``.
    """
    if not weight_path or not os.path.isfile(str(weight_path)):
        return None
    try:
        w_img = get_image(str(weight_path)).astype(np.float64)
        w_hdr = get_header(str(weight_path))
    except Exception as e:
        logging.warning(
            "External weight map %s unreadable (%s); keeping measured RMS.",
            weight_path,
            e,
        )
        return None

    is_rms_map = str(w_hdr.get("MAPTYPE", "")).strip().upper() == "RMS"
    if is_rms_map:
        # Convert sigma to variance on the SOURCE grid so reprojection
        # interpolates variances rather than sigmas.  Non-positive sigma
        # means unusable coverage -> NaN, which reproject then bleeds a
        # pixel or two inward (safer than inventing a finite noise).
        _ok = np.isfinite(w_img) & (w_img > 0)
        w_img = np.where(_ok, np.square(w_img), np.nan)

    src_wcs = _celestial_wcs(w_hdr)
    dst_wcs = _celestial_wcs(target_header)
    need_reproject = w_img.shape != ref_sigma.shape
    if not need_reproject and src_wcs is not None and dst_wcs is not None:
        # Same shape does not imply same grid (e.g. same-size reprojection).
        ny, nx = ref_sigma.shape
        for px, py in (
            (0.0, 0.0),
            (nx - 1.0, ny - 1.0),
            (nx / 2.0, ny / 2.0),
        ):
            ra, dec = src_wcs.all_pix2world(px, py, 0)
            xb, yb = dst_wcs.all_world2pix(ra, dec, 0)
            if not (
                np.isfinite(xb)
                and np.isfinite(yb)
                and np.hypot(xb - px, yb - py) <= 0.5
            ):
                need_reproject = True
                break

    if need_reproject:
        if src_wcs is None or dst_wcs is None:
            logging.warning(
                "External weight map %s is on a different grid and lacks "
                "usable WCS; keeping measured RMS.",
                weight_path,
            )
            return None
        try:
            from reproject import reproject_interp

            w_img, _ = reproject_interp(
                (w_img, src_wcs),
                dst_wcs,
                shape_out=ref_sigma.shape,
                order="bilinear",
            )
        except Exception as e:
            logging.warning(
                "External weight map %s reprojection failed (%s); "
                "keeping measured RMS.",
                weight_path,
                e,
            )
            return None

    valid = np.isfinite(w_img) & (w_img > 0)
    if not np.any(valid):
        logging.warning(
            "External weight map %s has no usable pixels; keeping measured RMS.",
            weight_path,
        )
        return None

    med = float(np.median(w_img[valid]))
    if not np.isfinite(med) or med <= 0:
        return None
    rel = np.full(w_img.shape, np.nan)
    if is_rms_map:
        rel[valid] = np.sqrt(w_img[valid] / med)
    else:
        rel[valid] = 1.0 / np.sqrt(w_img[valid] / med)
    return (np.asarray(ref_sigma, dtype=np.float64) * rel).astype(np.float32)


def read_output_csv(file_path, **kwargs):
    """Read a per-image ``Output_*.csv`` in either on-disk layout.

    Current outputs are saved transposed (``field,value`` rows following the
    preferred output order); files from older runs hold a single wide row.
    Always return the wide one-row frame so concatenation and analysis code
    is layout-agnostic.
    """
    df = pd.read_csv(file_path, **kwargs)
    if df.shape[1] == 2 and df.columns[0] == "field" and df.columns[1] == "value":
        df = (
            df.set_index("field")["value"]
            .to_frame()
            .T.reset_index(drop=True)
            .rename_axis(columns=None)
        )
    return df


def write_output_csv(df, file_path, float_format="%.6f"):
    """Write a single-row output frame transposed (``field,value`` rows).

    The output schema runs ~60 columns wide; a vertical table stays readable
    and diffs cleanly between epochs.  Row order follows the preferred
    ordering applied to the frame's columns before transposing.

    The write is atomic (tmp + fsync + os.replace): this file is the
    ``restart=False`` done-marker, so a crash mid-write must leave either
    the old file or nothing - never a truncated CSV that ``read_output_csv``
    would parse as a valid partial epoch.
    """
    tmp_path = file_path + ".tmp"
    with open(tmp_path, "w", newline="") as fh:
        df.T.to_csv(
            fh,
            header=["value"],
            index_label="field",
            float_format=float_format,
        )
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, file_path)


def concatenate_csv_files(folder_path, output_filename, loc_file="output.csv"):
    """
    Concatenate multiple CSV files into a single output file, ensuring empty cells are treated as NaN.

    Parameters:
    -----------
    folder_path : str
        Path to the folder containing CSV files to concatenate
    output_filename : str
        Name of the output concatenated CSV file
    loc_file : str, optional
        Name of the CSV files to look for in subdirectories (default: 'output.csv')
    """

    concatenated_data = []

    from fnmatch import fnmatch

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # Support wildcard patterns, e.g. loc_file="Output_*.csv"
            if ("*" in loc_file) and fnmatch(file, loc_file):
                file_path = os.path.join(root, file)

                # dtype=str preserves blank cells so they can be mapped
                # to NaN below rather than parsed as 0 or ''.
                df = read_output_csv(
                    file_path,
                    keep_default_na=True,
                    na_values=["", " ", "NA", "N/A", "NaN", "null"],
                    dtype=str,
                )

                df = df.map(
                    lambda x: np.nan if isinstance(x, str) and x.strip() == "" else x
                )

                concatenated_data.append(df)
            elif file == loc_file:
                file_path = os.path.join(root, file)

                df = read_output_csv(
                    file_path,
                    keep_default_na=True,
                    na_values=["", " ", "NA", "N/A", "NaN", "null"],
                    dtype=str,
                )

                df = df.map(
                    lambda x: np.nan if isinstance(x, str) and x.strip() == "" else x
                )

                concatenated_data.append(df)

    if not concatenated_data:
        logging.getLogger(__name__.rsplit(".", 1)[-1]).info(
            "No CSV files matched the requested pattern; nothing to concatenate."
        )
        return None

    concatenated_data = pd.concat(concatenated_data, ignore_index=True)

    # If concatenation produced duplicate column names (common when mixing legacy
    # wide-format outputs across versions), keep the first occurrence.
    if concatenated_data.columns.duplicated().any():
        concatenated_data = concatenated_data.loc[
            :, ~concatenated_data.columns.duplicated()
        ].copy()

    concatenated_data.to_csv(
        output_filename, index=False, na_rep="NaN"
    )  # write NaN explicitly

    logging.getLogger(__name__.rsplit(".", 1)[-1]).info(
        "Concatenated %d rows of tabular data into '%s'.",
        len(concatenated_data),
        output_filename,
    )

    return output_filename


def pix_dist(x1, x2, y1, y2):
    """
    Find the linear distance between two sets of points (x1,y1) -> (x2,y2)
    given by:

    .. math ::

       d = \\sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}

    :param x1: x position of point 1
    :type x1: float
    :param x2: x position of point 2
    :type x2: float
    :param y1: y position of point 1
    :type y1: float
    :param y2: y position of point 2
    :type y2: float
    :return: Distance between to points
    :rtype: float

    """

    z1 = (x1 - x2) ** 2
    z2 = (y1 - y2) ** 2

    r = np.sqrt(z1 + z2)

    return r


def gauss_1d(x, A, x0, sigma):
    """
     1D gaussian function given by:

    .. math::

    G = A \\times e^{-\\frac{x-x_o}{2\\times \\sigma^2}}

     where *G* is the 1D gaussian function, *A* is the amplitude, *x* is the linear
     range of the function, :math:`x_0` is the center of the function, and
     :math:`\\sigma` is the standard deviation.


     :param x: Linear range of gaussian function
     :type x: 1D array
     :param A: Amplitude of gaussian function
     :type A: float
     :param x0: Center/maximum of gaussian function
     :type x0: float
     :param sigma: sigma/width of gaussian function
     :type sigma: float
     :return: Returns 1 dimensional function with length equal to length of input x
     array
     :rtype: 1D array

    """

    G = A * np.exp(-((x - x0) ** 2) / (2 * sigma**2))

    return G


def snr(maxPixel, noiseBkg):
    """Return the simple signal-to-noise ratio ``maxPixel / noiseBkg``.

    Guards against a zero or non-finite noise term (which would produce Inf
    or NaN) by returning NaN instead of raising a divide-by-zero warning.
    """
    maxPixel = np.asarray(maxPixel, dtype=float)
    noiseBkg = np.asarray(noiseBkg, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        snr_value = np.divide(
            maxPixel,
            noiseBkg,
            out=np.full(np.broadcast(maxPixel, noiseBkg).shape, np.nan),
            where=np.isfinite(noiseBkg) & (noiseBkg > 0),
        )
    return snr_value


def snr_err(snr_value):
    """
     Magnitude error derived from signal to noise ratio (S/N). Equation taken from `here <https://www.ucolick.org/~bolte/AY257/s_n.png>`_. The error on the instrumental magnitude of a source is:


    .. math ::

        m \\pm \\delta m = -2.5 \\times \\log_{10} ( S \\pm N)

        m \\pm \\delta m = -2.5 \\times \\log_{10} ( S  (1 \\pm N / S ) )

        m \\pm \\delta m = -2.5 \\times \\log_{10} ( S )   - 2.5 \\times \\log_{10}(1 \\pm N / S ) )

        \\delta m = \\mp 2.5\\times \\log_{10} (1 + \\frac{1}{S/N}) \\approx \\mp 1.0857 (N / S)

     Despite the name this returns the *magnitude* uncertainty
     ``1.0857/SNR``, not an uncertainty on the S/N value itself.

     :param snr_value: Signal-to-noise ratio of a point-like source.
     :type snr_value: float
     :return: Instrumental magnitude error associated with that S / N
     :rtype: float

    """

    scalar_in = isinstance(snr_value, (int, float))
    snr_arr = np.asarray(snr_value, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Standard linear approximation: dm = (2.5/ln(10)) / SNR = 1.0857/SNR.
        # This is the upper bound of the exact 2.5*log10(1 + 1/SNR) formula and
        # is the convention used by aperture.py and zeropoint._compute_delta_mag.
        #
        # Non-positive or non-finite SNR has no meaningful magnitude error
        # (mirroring the flux <= 0 -> mag = NaN convention): return NaN rather
        # than inf (claimed infinite precision when SNR -> 0) or a negative
        # "error" for SNR < 0.
        base = (2.5 / np.log(10.0)) / snr_arr
    out = np.where(np.isfinite(snr_arr) & (snr_arr > 0), base, np.nan)
    return float(out) if scalar_in else out


def quadrature_add(values, dropped_terms=None):
    """Return the quadrature sum of *values* (sqrt of sum of squares).

    NaN terms are **skipped**, not propagated.  This prevents a single
    missing error term (e.g. NaN zeropoint_error) from silently zeroing
    out the entire calibrated magnitude error budget.  If *all* terms
    are NaN, returns NaN.

    If *dropped_terms* is a list, the skipped non-finite terms are
    appended to it so callers can tell the result is a lower bound on
    the intended budget rather than the full sum.
    """
    finite = [v for v in values if np.isfinite(v)]
    if dropped_terms is not None:
        dropped_terms.extend(v for v in values if not np.isfinite(v))
    if not finite:
        return np.nan
    return float(np.sqrt(sum(v**2 for v in finite)))


# ---------------------------------------------------------------------------
# Sampling regime classification (Howell 1989 sampling parameter)
# ---------------------------------------------------------------------------
# FWHM in pixels determines how well the PSF is sampled:
#   < 2 px : undersampled  - PSF core spans < 2 pixels, flux concentrated
#            in 1-2 pixels.  Need supersampled PSF, broader detection cuts,
#            larger fixed apertures.
#   2-3 px : critically sampled - PSF core barely resolved.  Moffat PSF
#            with free beta, moderate apertures.
#   3-5 px : well-sampled - standard PSF fitting, curve-of-growth apertures.
#   > 5 px : oversampled - SNR inefficient, warn user, larger apertures.
#
# These thresholds are configurable via input_yaml["photometry"]:
#   undersampled_fwhm_threshold (default 2.5) - already used by psf.py
#   critical_fwhm_threshold (default 3.0)
#   oversampled_fwhm_threshold (default 5.0)

SAMPLING_REGIME_UNDERSAMPLED = "undersampled"
SAMPLING_REGIME_CRITICAL = "critical"
SAMPLING_REGIME_WELL_SAMPLED = "well_sampled"
SAMPLING_REGIME_OVERSAMPLED = "oversampled"


def classify_sampling_regime(
    fwhm_px: float,
    input_yaml: dict = None,
) -> str:
    """Classify the PSF sampling regime from FWHM in pixels.

    Parameters
    ----------
    fwhm_px : float
        FWHM in pixels.
    input_yaml : dict, optional
        Configuration dict with optional thresholds under
        ``photometry``: ``undersampled_fwhm_threshold`` (default 2.5),
        ``critical_fwhm_threshold`` (default 3.0),
        ``oversampled_fwhm_threshold`` (default 5.0).

    Returns
    -------
    str
        One of ``SAMPLING_REGIME_UNDERSAMPLED``,
        ``SAMPLING_REGIME_CRITICAL``, ``SAMPLING_REGIME_WELL_SAMPLED``,
        ``SAMPLING_REGIME_OVERSAMPLED``.
    """
    if not np.isfinite(fwhm_px) or fwhm_px <= 0:
        return SAMPLING_REGIME_WELL_SAMPLED  # safe default

    phot_cfg = (input_yaml or {}).get("photometry", {}) or {}
    under_thr = float(phot_cfg.get("undersampled_fwhm_threshold", 2.5))
    crit_thr = float(phot_cfg.get("critical_fwhm_threshold", 3.0))
    over_thr = float(phot_cfg.get("oversampled_fwhm_threshold", 5.0))

    if fwhm_px <= under_thr:
        return SAMPLING_REGIME_UNDERSAMPLED
    elif fwhm_px <= crit_thr:
        return SAMPLING_REGIME_CRITICAL
    elif fwhm_px <= over_thr:
        return SAMPLING_REGIME_WELL_SAMPLED
    else:
        return SAMPLING_REGIME_OVERSAMPLED


def moffat_2d(image, x0, y0, sky, A, image_params):
    """
     Returns 2D moffat function which is given by:


    .. math::

    M = A\\times (1+\\frac{(x-x_o)^2 + (y-y_0)^2}{\\sigma^2})^{-\\beta} +
    sky


     `Credit: ltam
     <https://www.ltam.lu/physique/astronomy/projects/star_prof/star_prof.html>`_


     :param image: 2 dimensions grid to map Moffat on
     :type image: 2D  array
     :param x0: x-center of Moffat function
     :type x0: float
     :param y0: y-center of Moffat function
     :type y0: float
     :param sky: sky/offset of Moffat function
     :type sky: float
     :param A: Amplitude of Moffat function
     :type A: float
     :param image_params: Dictionary containing the keys "alpha" and "beta" with
     their corresponding values
     :type image_params: dict
     :return: 2D Moffat function with the same shape as image input
     :rtype: 2D  array

    """
    x, y = image

    alpha = image_params["alpha"]
    beta = image_params["beta"]

    a = (x - x0) ** 2

    b = (y - y0) ** 2

    c = (a + b) / (alpha**2)

    d = (1 + c) ** -beta

    e = (A * d) + sky

    return e.flatten()


def mag(flux):
    """
    Calculate magnitude of a point source (instrumental: -2.5 * log10(flux)).

    Does not mutate the input. Non-positive flux values yield NaN in the output.

    :param flux: Brightness in *per-second* units, matching ``Aperture.flux_AP`` and
        ``psf`` ``flux_PSF`` (e-/s when photometry uses ``image * gain`` in
        :mod:`aperture`).
    :type flux: float or array
    :return: Instrumental magnitude; NaN where flux <= 0
    :rtype: float or array
    """
    if isinstance(flux, (int, float)):
        if flux <= 0:
            return np.nan
        return -2.5 * np.log10(float(flux))
    if isinstance(flux, (pd.core.series.Series, np.ndarray)):
        # Use a copy for the log so we do not mutate the caller's catalog/flux array
        flux_safe = np.asarray(flux, dtype=float).copy()
        flux_safe[flux_safe <= 0] = np.nan
        return -2.5 * np.log10(flux_safe)
    return np.nan


def rebin(arr, new_shape):
    """
     Rebin an array into a specific 2D shape

    :param arr: Array of values
    :type arr: array
    :param new_shape: New shape with which to rebin array into
    :type new_shape: tuple
    :return: rebinned array
    :rtype: array

    """
    # Add divisibility check to prevent ValueError
    if arr.shape[0] % new_shape[0] != 0 or arr.shape[1] % new_shape[1] != 0:
        raise ValueError(
            f"Array dimensions {arr.shape} are not evenly divisible by new_shape {new_shape}"
        )
    shape = (
        new_shape[0],
        arr.shape[0] // new_shape[0],
        new_shape[1],
        arr.shape[1] // new_shape[1],
    )
    return arr.reshape(shape).mean(-1).mean(1)


def scale_roll(x, xc, m):
    """
    Used in building PSF function. When shiting and aligning residual tables this
    functions translates pixel shifts between different images cutouts.


    :param x: pixel position
    :type x: gloat
    :param xc: pixel position to which we want to move to
    :type xc: float
    :param m: scale multiplier
    :type m: int
    :return: DESCRIPTION
    :rtype: TYPE

    """

    dx = x - xc

    if m != 1:
        shift = int(round(dx * m))

    else:
        shift = int(dx * m)

    return shift


def remove_wcs_from_header(header):
    """
    Remove all WCS information from the header of a FITS file so that
    new WCS keywords can be merged without conflicts (e.g. after plate solving).

    Parameters:
    -----------
    header : fits.Header
        FITS header to modify in place.

    Returns:
    --------
    fits.Header
        The same header with WCS keywords removed.
    """
    # Prefixes: remove any key that starts with one of these
    wcs_prefixes = [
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
        "RADYSYS",  # RADYSYS typo in some headers
        "LONGPOLE",
        "TNX",
        "SIP_",
    ]
    # For SIP / polynomial distortion: key starts with this stem and contains '_'
    # (e.g. A_ORDER, A_0_0, B_1_2, AP_0_0, BP_2_1, D_*, DP_*)
    wcs_stem_underscore = ["A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_"]

    keys = list(header.keys())
    for key in keys:
        if key in ("NAXIS", "NAXIS1", "NAXIS2", "COMMENT", "HISTORY"):
            continue
        remove = False
        for prefix in wcs_prefixes:
            if prefix == "PC":
                # PC matrix keys are PC001001 / PC1_1 / PC01_01; the bare
                # "PC" prefix would also swallow the unrelated PCOUNT keyword.
                if key.startswith("PC") and len(key) > 2 and key[2].isdigit():
                    remove = True
                    break
                continue
            if key.startswith(prefix):
                remove = True
                break
        if not remove:
            stem = key.split("_")[0] + "_" if "_" in key else ""
            if stem in wcs_stem_underscore and key.startswith(stem.rstrip("_")):
                remove = True
        if remove:
            try:
                del header[key]
            except KeyError:
                pass

    # Add a comment to indicate WCS was removed
    header["COMMENT"] = "WCS information removed from this header"
    return header


def copy_wcs_from_header(src_header, dst_header):
    """
    Copy all WCS keywords from src_header into dst_header.

    This is the inverse of remove_wcs_from_header.  It preserves the
    exact WCS representation (CD matrix, SIP, PV, etc.) from the source
    header, unlike WCS.to_header() which may drop the CD matrix and
    write CDELT=1.0.

    Parameters
    ----------
    src_header : fits.Header
        Source FITS header containing the WCS to copy.
    dst_header : fits.Header
        Destination FITS header (modified in place).

    Returns
    -------
    fits.Header
        The modified dst_header.
    """
    wcs_prefixes = [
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
    ]
    wcs_stem_underscore = ["A_", "B_", "AP_", "BP_", "D_", "DP_", "PV_"]

    for key in src_header.keys():
        if key in ("NAXIS", "NAXIS1", "NAXIS2", "COMMENT", "HISTORY"):
            continue
        is_wcs = False
        for prefix in wcs_prefixes:
            if key.startswith(prefix):
                is_wcs = True
                break
        if not is_wcs:
            stem = key.split("_")[0] + "_" if "_" in key else ""
            if stem in wcs_stem_underscore and key.startswith(stem.rstrip("_")):
                is_wcs = True
        if is_wcs:
            dst_header[key] = src_header[key]

    return dst_header


def update_header_from_wcs(header, wcs_obj):
    """
    Update a FITS header with WCS from a WCS object (e.g. Cutout2D.wcs).

    This is the correct way to update a header from a WCS object, unlike
    ``header.update(wcs.to_header(relax=True))`` which can:
    - Drop the CD matrix and write CDELT=1.0
    - Leave stale WCS keywords from the old header

    Steps:
    1. Remove all old WCS keywords from the header.
    2. Convert WCS to header with relax=True (preserves SIP/PV keywords).
    3. Restore CD matrix if astropy dropped it.
    4. Update the header in place.

    Parameters
    ----------
    header : fits.Header
        Destination FITS header (modified in place).
    wcs_obj : astropy.wcs.WCS
        WCS object to extract keywords from.

    Returns
    -------
    fits.Header
        The modified header.
    """
    header = remove_wcs_from_header(header)
    wcs_hdr = wcs_obj.to_header(relax=True)
    header.update(wcs_hdr)
    # Preserve CD matrix from the WCS if to_header dropped it
    if not any(k.startswith("CD") for k in wcs_hdr):
        cd = getattr(wcs_obj.wcs, "cd", None)
        if cd is not None and wcs_obj.wcs.has_cd():
            header["CD1_1"] = cd[0, 0]
            header["CD1_2"] = cd[0, 1]
            header["CD2_1"] = cd[1, 0]
            header["CD2_2"] = cd[1, 1]
            for k in ["CDELT1", "CDELT2"]:
                header.pop(k, None)
    return header


def nan_crop(data, header, cx, cy, ny, nx):
    """
    Crop an image to (ny, nx) centred on (cx, cy), padding with NaN if the
    region extends beyond the array.  Only CRPIX1/CRPIX2 are updated in the
    header - all other WCS keywords (CD, SIP, PV, CTYPE, etc.) are left
    untouched, avoiding the distortion-dropping problems that Cutout2D's
    WCS round-trip can introduce.

    Parameters
    ----------
    data : np.ndarray
        2-D image array.
    header : fits.Header
        FITS header (modified in place).
    cx, cy : float
        Desired centre in 0-based pixel coordinates.
    ny, nx : int
        Desired output shape (rows, cols).

    Returns
    -------
    cropped : np.ndarray  shape (ny, nx)
    header : fits.Header   (same object, CRPIX updated)
    """
    src_ny, src_nx = data.shape

    # Output array, filled with NaN.  Integer input cannot represent NaN, so
    # promote to float (keeping float32 sources as float32).
    _out_dtype = data.dtype if np.issubdtype(data.dtype, np.floating) else np.float32
    out = np.full((ny, nx), np.nan, dtype=_out_dtype)

    # Source slice that maps into the output.
    # Use (nx-1)/2 (0-based pixel centre) not nx/2 (geometric centre between
    # pixels for even nx).  floor(x + 0.5) gives deterministic half-up
    # rounding; np.round uses round-half-to-even, which can choose different
    # integer slice origins for half-integer offsets depending on parity and
    # introduce ~0.5px shifts between science/template cutouts.
    src_y0 = int(np.floor(cy - (ny - 1) / 2.0 + 0.5))
    src_y1 = src_y0 + ny
    src_x0 = int(np.floor(cx - (nx - 1) / 2.0 + 0.5))
    src_x1 = src_x0 + nx

    # Clamp to source bounds
    sy0 = max(0, src_y0)
    sy1 = min(src_ny, src_y1)
    sx0 = max(0, src_x0)
    sx1 = min(src_nx, src_x1)

    # Corresponding destination indices
    dy0 = sy0 - src_y0
    dy1 = dy0 + (sy1 - sy0)
    dx0 = sx0 - src_x0
    dx1 = dx0 + (sx1 - sx0)

    if sy1 > sy0 and sx1 > sx0:
        out[dy0:dy1, dx0:dx1] = data[sy0:sy1, sx0:sx1]

    # Update only CRPIX - the pixel that was at (cx, cy) in the source
    # should be at (nx/2, ny/2) in the output (0-based -> FITS 1-based).
    crpix1 = header.get("CRPIX1", None)
    crpix2 = header.get("CRPIX2", None)
    if crpix1 is not None:
        header["CRPIX1"] = float(crpix1) - src_x0
    if crpix2 is not None:
        header["CRPIX2"] = float(crpix2) - src_y0

    header["NAXIS1"] = nx
    header["NAXIS2"] = ny

    return out, header


def convert_ra_dec_to_hms_dms(ra_deg, dec_deg):
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    ra_str = coord.ra.to_string(unit=u.hour, sep=":", precision=1)
    dec_str = coord.dec.to_string(sep=":", precision=1, alwayssign=True)
    return f"{ra_str}, {dec_str}"


def gaussian(gridx, gridy, x0, y0, sky, A, sigma):
    """
    2D gaussian function given by:

    .. math::

    G = A \\times e^{-\\frac{(x-x_o)^2 - (y-y_0)^2}{2\\times \\sigma^2}} + sky

    where *G* is the 2D gaussian function, *A* is the amplitude, *x* and *y* are the linear
    range of the function, :math:`x_0` and :math:`y_0` are the centers of the function,
    :math:`\\sigma` is the standard deviation, and *sky* is the amplitude offset of the function

    :param image: 2 dimensional grid to map Gaussian onto
    :type image: 2D array
    :param x0: x-center of gaussian function
    :type x0: float
    :param y0: y-center of gaussian function
    :type y0: float
    :param sky: sky/offset of gaussian function
    :type sky: float
    :param A: Amplitude of gaussian function
    :type A: float
    :param image_params: Dictionary containing the key *sigma* with corresponding value
    :type image_params: dict
    :return: 2D gaussian function with the same shape as image input
    :rtype: 2D array
    """
    from numpy import exp, array

    x = gridx
    y = gridy

    a = array(x - x0) ** 2

    b = array(y - y0) ** 2

    c = 2 * sigma**2

    d = A * exp(-1 * (a + b) / c)

    e = d + sky

    return e


def moffat(gridx, gridy, x0, y0, sky, A, alpha, beta=4.675):
    """
     Returns 2D moffat function which is given by:


    .. math::

    M = A\\times (1+\\frac{(x-x_o)^2 + (y-y_0)^2}{\\sigma^2})^{-\\beta} +
    sky


     `Credit: ltam
     <https://www.ltam.lu/physique/astronomy/projects/star_prof/star_prof.html>`_


     :param image: 2 dimensions grid to map Moffat on
     :type image: 2D  array
     :param x0: x-center of Moffat function
     :type x0: float
     :param y0: y-center of Moffat function
     :type y0: float
     :param sky: sky/offset of Moffat function
     :type sky: float
     :param A: Amplitude of Moffat function
     :type A: float
     :param image_params: Dictionary containing the keys "alpha" and "beta" with
     their corresponding values
     :type image_params: dict
     :return: 2D Moffat function with the same shape as image input
     :rtype: 2D  array

    """
    x = gridx
    y = gridy

    a = (x - x0) ** 2

    b = (y - y0) ** 2

    c = (a + b) / (alpha**2)

    d = (1 + c) ** -beta

    e = (A * d) + sky

    return e


def fwhm_moffat(alpha, beta):
    """

    Calculate FWHM from Moffat function using:

    .. math::

       FWHM = 2 \\times \alpha \\times \\sqrt{2^{\\frac{1}{\\beta}}-1}

    where :math:`\alpha` corresponds to the width of moffat function and :math:`\\beta` describes the wings

    :param image_params: Dictionary containing 2 keys: *alpha* corresponding to the fitted width of the moffat function and *beta* describing the wings.
    :type image_params: dict
    :return: Full width half maximum of moffat function
    :rtype: float

    """

    from numpy import sqrt

    fwhm = 2 * alpha * sqrt((2 ** (1 / beta)) - 1)

    return fwhm


def fwhm_gaussian(sigma):

    from numpy import sqrt, log

    fwhm = 2 * sqrt(2 * log(2)) * sigma

    return fwhm


def sigma_gaussian(fwhm):

    from numpy import sqrt, log

    sigma = fwhm / (2 * sqrt(2 * log(2)))

    return sigma


def alpha_moffat(fwhm, beta=4.675):
    """

    Calculate FWHM from Moffat function using:

    .. math::

       FWHM = 2 \\times \alpha \\times \\sqrt{2^{\\frac{1}{\\beta}}-1}

    where :math:`\alpha` corresponds to the width of moffat function and :math:`\\beta` describes the wings

    :param image_params: Dictionary containing 2 keys: *alpha* corresponding to the fitted width of the moffat function and *beta* describing the wings.
    :type image_params: dict
    :return: Full width half maximum of moffat function
    :rtype: float

    """

    from numpy import sqrt

    alpha = 0.5 * fwhm * 1 / (sqrt(2 ** (1 / beta) - 1))

    return alpha


def trim_zeros_slices(arr):
    """

    TriM a 2D array of horizontal or vertical rows completely filled with zeroes. This is useful when aligning two images When  doing so if there isn't significant overlap between the two images, the resultant images may have vertical and horizontal lines completely filled with zeroes. This function will accept an image with said zeroed columns/row and return a smaller image with those arrays removed. This function will not exclude partially filled columns or rows.

    Credit: `Stackoverflow <https://stackoverflow.com/questions/55917328/numpy-trim-zeros-in-2d-or-3d>`_


    :param arr: 2D array with horizontal or vertical rows/columns filled with zeroes.
    :type arr: 2D array.
    :return: 2D array which has been cleaned of zero columns and index map for original array.
    :rtype: tuple

    """

    boolean_array = np.zeros(arr.shape).astype(bool)

    slices = tuple(slice(idx.min(), idx.max() + 1) for idx in np.nonzero(arr))

    boolean_array[slices] = True

    return arr[slices], boolean_array


def distance_to_uniform_row_col(image, x, y):

    image = np.array(image)
    rows, cols = image.shape

    # Uniform (constant-value) rows/columns mark padded edges.
    uniform_rows = [i for i in range(rows) if np.all(image[i] == image[i, 0])]
    uniform_cols = [j for j in range(cols) if np.all(image[:, j] == image[0, j])]

    if uniform_rows:
        row_distances = [abs(x - row) for row in uniform_rows]
        min_row_distance = min(row_distances)
    else:
        min_row_distance = float("inf")  # no uniform rows found

    if uniform_cols:
        col_distances = [abs(y - col) for col in uniform_cols]
        min_col_distance = min(col_distances)
    else:
        min_col_distance = float("inf")  # no uniform columns found

    return min(min_row_distance, min_col_distance)


def points_in_circum(r, center, n=8):
    """
    Generate series of x,y coordinates a distance r from the specified center,
    rounded to the nearest pixel.

    :param r: Distance from center
    :type r: float

    :param center: (x_center, y_center) pixel coordinates
    :type center: Tuple[float, float]

    :param n: Number of points, defaults to 8
    :type n: int, optional

    :return: List of x,y coordinates placed around the center at angles 2*pi/n * i
             and rounded to nearest pixel
    :rtype: List[Tuple[int, int]]
    """

    x_center, y_center = center
    return [
        (
            round(np.cos(2 * np.pi / n * i) * r + x_center),
            round(np.sin(2 * np.pi / n * i) * r + y_center),
        )
        for i in range(n)
    ]


def flux_upper_limit(n, sigma, beta_p):

    peak_flux = (n + (np.sqrt(2) * erfinv((2 * beta_p) - 1))) * sigma

    return peak_flux


def create_ds9_region_file(
    x_list,
    y_list,
    radius,
    filename="ds9_region.reg",
    color="green",
    text="",
    overwrite=False,
    correct_position=True,
):
    """
    Create a DS9 region file containing circular regions for multiple points.

    Parameters:
    - x_list (list): List of x positions for the centers of the circles.
    - y_list (list): List of y positions for the centers of the circles.
    - radius (float): Radius of the circles.
    - filename (str): Name of the DS9 region file to be created.

    Returns:
    - None
    """

    cor = 0
    if correct_position:
        cor = 1
    if len(x_list) != len(y_list):
        raise ValueError("Number of x and y positions must be the same.")

    region_content = ""
    for x, y in zip(x_list, y_list):
        region_content += (
            f"circle({x + cor}, {y + cor}, {radius}) # color={color} text={text}\n"
        )

    if overwrite:
        n = "w"
    else:
        n = "a+"

    with open(filename, n) as file:
        file.write(region_content)
    return 1


def write_position_2_ascii(dataframe, output_file):
    """
    Write x_pix and y_pix columns from a Pandas DataFrame to an ASCII file.

    Parameters:
    - dataframe (pd.DataFrame): Input DataFrame with x_pix and y_pix columns.
    - output_file (str): Output ASCII file name.

    Returns:
    - None
    """

    if "x_pix" not in dataframe.columns or "y_pix" not in dataframe.columns:
        raise ValueError("DataFrame must have 'x_pix' and 'y_pix' columns.")

    x_pix_column = dataframe["x_pix"].values
    y_pix_column = dataframe["y_pix"].values

    output_dataframe = pd.DataFrame({"x_pix": x_pix_column, "y_pix": y_pix_column})

    with open(output_file, "w") as file:
        file.write("x y\n")
        output_dataframe.to_csv(
            file, sep=" ", header=None, index=False, float_format="%.3f"
        )


def print_progress_bar(
    iterable, total=None, prefix="", length=30, fill="#", title=None
):
    """
    Print a progress bar in the terminal for a loop.
    Parameters:
        iterable (iterable): The iterable object (e.g., list, range) that you're iterating over.
        total (int, optional): Total number of iterations. If None, the length of the iterable will be used.
        prefix (str, optional): Prefix to display before the progress bar.
        length (int, optional): Length of the progress bar in characters.
        fill (str, optional): Character used to fill the progress bar.
        title (str, optional): Title to be displayed above the progress bar.
    Example usage:
        for i in print_progress_bar(range(100), title="Processing", prefix='Progress', length=40):
            # Your loop code here
    """
    if total is None:
        total = len(iterable)

    logger = logging.getLogger(__name__.rsplit(".", 1)[-1])

    def format_bar(iteration):
        percent = 100 * (iteration / float(total))
        filled_length = int(length * iteration // total)
        bar = fill * filled_length + "-" * (length - filled_length)
        return f"{prefix} [{bar}] {percent:5.1f}%"

    if title:
        logger.info(log_step(title))

    last_logged = -1
    try:
        for i, item in enumerate(iterable, start=1):
            # Log progress at DEBUG to avoid cluttering INFO logs.
            current = int(100 * (i / float(total)))
            if current // 5 != last_logged // 5:
                logger.debug(format_bar(i))
                last_logged = current
            yield item
    finally:
        if last_logged < 100:
            logger.debug(format_bar(total))
        # Always emit a single INFO summary line for the completed loop.
        loop_label = None
        if title:
            # Use the first non-empty line of the title as a label.
            for line in str(title).splitlines():
                if line.strip():
                    loop_label = line.strip()
                    break
        if not loop_label:
            loop_label = prefix or "Progress"
        logger.info("%s completed: %d/%d item(s).", loop_label, int(total), int(total))


def get_normalized_histogram(data, bins="auto"):

    data = data[~np.isnan(data)]
    if bins == "auto":
        bins = calculate_bins(data)
    hist, bin_edges = np.histogram(data, bins=bins, density=True)

    normalization_factor = np.nanmax(hist)

    normalized_hist = hist / normalization_factor

    return normalized_hist, bin_edges


def dict_to_string_with_hashtag(dictionary, float_format="%.6f"):
    result = ""
    for key, value in dictionary.items():
        if isinstance(value, list):
            if len(value) == 1:
                value = value[0]

        if isinstance(value, float):
            value = float_format % value
        result += f"#{key}: {value}\n"
    return result


def safe_fits_write(
    fpath: str,
    image: np.ndarray,
    header: fits.Header,
    overwrite: bool = True,
    output_verify: str = "silentfix+ignore",
) -> None:
    """
    Write image and header to FITS file, preserving NaNs (chip gaps) by using float32 dtype.

    Integer dtypes cannot represent NaN values, so this function converts integer images
    to float32 before writing to ensure chip gaps and corrupted data regions are preserved.

    Parameters
    ----------
    fpath : str
        Path to output FITS file.
    image : np.ndarray
        Image data array.
    header : fits.Header
        FITS header.
    overwrite : bool, optional
        Overwrite existing file (default: True).
    output_verify : str, optional
        astropy.io.fits output verification mode (default: "silentfix+ignore").
    """
    # Sanitize header to remove non-ASCII characters
    sanitized_header = fits.Header()
    for key, value in header.items():
        try:
            if isinstance(value, str):
                # Remove non-ASCII characters from string values
                sanitized_value = "".join(
                    char if ord(char) < 128 else "?" for char in str(value)
                )
                sanitized_header[key] = sanitized_value
            elif isinstance(value, (list, tuple)):
                # Handle list values (e.g., HISTORY comments)
                sanitized_list = []
                for item in value:
                    if isinstance(item, str):
                        sanitized_list.append(
                            "".join(char if ord(char) < 128 else "?" for char in item)
                        )
                    else:
                        sanitized_list.append(item)
                sanitized_header[key] = sanitized_list
            else:
                sanitized_header[key] = value
        except (UnicodeEncodeError, ValueError):
            # Skip problematic header cards
            continue

    # Use float32 to preserve NaNs (chip gaps) - integer dtypes cannot represent NaN
    image_to_write = image.astype(np.float32) if image.dtype.kind != "f" else image

    # Try writing with sanitized header, fall back to more lenient mode if it fails
    try:
        fits.writeto(
            fpath,
            image_to_write,
            sanitized_header,
            overwrite=overwrite,
            output_verify=output_verify,
        )
    except (UnicodeEncodeError, ValueError) as e:
        # If sanitization failed, try with even more lenient verification
        fits.writeto(
            fpath,
            image_to_write,
            sanitized_header,
            overwrite=overwrite,
            output_verify="fix",
        )

    # Invalidate any cached entry for this path so subsequent reads see the new file
    invalidate_fits_cache(fpath)


def refresh_sibling_weight_map(
    image_fpath: str,
    weight_fpath: str = None,
    weight_data: np.ndarray = None,
    logger=None,
) -> None:
    """Keep ``<image>.weight<ext>`` siblings consistent after in-place resampling.

    Alignment backends can overwrite a staged template or science FITS in place
    (SWarp ``copyfile``, reproject/AstroAlign writing ``<base>.fits`` over the
    input), which leaves a ``<stem>.weight.fits`` companion describing the
    *previous* pixel grid.  SExtractor aborts with "measured frame and weight
    map have different sizes" when handed such a mismatched MAP_WEIGHT.

    For every existing sibling weight whose shape no longer matches the image:

    1. write ``weight_data`` when given (must be on the new grid), else
    2. copy ``weight_fpath`` when it exists and matches the new shape
       (e.g. a resampled weight product from SWarp), else
    3. write a binary weight map: 1 where the image is finite, else 0
       (the convention used for the SWarp input weights).

    Weights already matching the image shape, and images with no weight
    sibling at all, are left untouched - no new convention is created.
    All failures are non-fatal.
    """
    _log = (
        logger if logger is not None else logging.getLogger(__name__.rsplit(".", 1)[-1])
    )
    try:
        p = Path(str(image_fpath))
        candidates = [
            p.with_name(p.name + ".weight" + p.suffix),
            p.with_suffix(".weight.fits"),
        ]
        existing = [c for c in dict.fromkeys(candidates) if c.is_file()]
        if not existing:
            return

        img_hdr = fits.getheader(str(p))
        img_shape = (int(img_hdr["NAXIS2"]), int(img_hdr["NAXIS1"]))

        def _shape_of(fits_path):
            h = fits.getheader(str(fits_path))
            return (int(h.get("NAXIS2", -1)), int(h.get("NAXIS1", -1)))

        for sibling in existing:
            try:
                if _shape_of(sibling) == img_shape:
                    continue  # already consistent with the new grid
            except Exception:
                continue

            replaced = None
            if weight_data is not None:
                try:
                    wd = np.asarray(weight_data, dtype=np.float32)
                    if wd.shape == img_shape:
                        safe_fits_write(str(sibling), wd, img_hdr)
                        replaced = "provided weight array"
                except Exception:
                    pass
            if replaced is None and weight_fpath:
                try:
                    wp = Path(str(weight_fpath))
                    if (
                        wp.is_file()
                        and wp.resolve() != sibling.resolve()
                        and _shape_of(wp) == img_shape
                    ):
                        shutil.copyfile(str(wp), str(sibling))
                        invalidate_fits_cache(str(sibling))
                        replaced = "resampled weight %s" % wp.name
                except Exception:
                    pass
            if replaced is None:
                try:
                    img = np.asarray(fits.getdata(str(p)), dtype=float)
                    w = np.zeros(img_shape, dtype=np.float32)
                    w[np.isfinite(img)] = 1.0
                    safe_fits_write(str(sibling), w, img_hdr)
                    replaced = "binary finite-pixel mask"
                except Exception:
                    continue
            _log.warning(
                "Weight map %s was on the pre-resampling grid; replaced with %s "
                "to match %s (%dx%d).",
                sibling.name,
                replaced,
                p.name,
                img_shape[1],
                img_shape[0],
            )
    except Exception:
        return


def _sfft_match_bad_mask(
    science_image,
    template_image,
    hardware_defects_mask=None,
):
    """Return pixels to keep SFFT kernel priors away from.

    The caller's broader ``defects_mask`` includes the catalog source mask;
    using it here would reject every candidate around its own aperture
    footprint, which starved the kernel fit in sparse fields.  This helper is
    deliberately limited to invalid pixels and coordinate-aligned hardware
    defects.
    """
    bad = ~np.isfinite(np.asarray(science_image))
    template_image = np.asarray(template_image)
    if template_image.shape == bad.shape:
        bad |= ~np.isfinite(template_image)

    if hardware_defects_mask is not None:
        hardware_mask = np.asarray(hardware_defects_mask, dtype=bool)
        if hardware_mask.shape == bad.shape:
            bad |= hardware_mask
    return bad


def _sfft_post_anomaly_retry_viable(
    n_surviving_vetted,
    has_vetted_list,
    n_pipeline_priors,
    min_for_retry,
):
    """Decide whether the SFFT post-anomaly feedback retry can produce a
    constrained kernel.

    Post-anomaly positions are first-pass SubSources, so banning them
    removes constraints directly from the retry's SubSource catalog;
    ``n_surviving_vetted`` (SFFT-vetted sources not near an anomaly)
    predicts the retry's matched count.  When that count and the pipeline
    priors both sit at or below the kernel minimum, the retry cannot reach
    a constrained solution - its prior pass dies at run_sfft's
    matched-source gate and the prior-free alternative was already
    evaluated in the first pass.  A larger prior pool can still feed SFFT
    new SubSources, so it is not vetoed.
    """
    if not has_vetted_list:
        return True
    if n_surviving_vetted >= min_for_retry:
        return True
    return n_pipeline_priors > min_for_retry


def _sfft_actual_convd(header):
    """Return the image SFFT actually convolved, or an empty string."""
    if header is None:
        return ""
    convd = str(header.get("CONVD", "")).strip().upper()
    if convd in ("SCI", "REF"):
        return convd

    forcecon = str(header.get("FORCECON", "")).strip().upper()
    if forcecon in ("SCI", "REF"):
        return forcecon
    if forcecon != "AUTO":
        return ""

    try:
        fwhm_sci = float(header.get("FWHM_SCI", 0.0))
        fwhm_ref = float(header.get("FWHM_REF", 0.0))
    except (TypeError, ValueError):
        return ""
    if not (
        np.isfinite(fwhm_sci)
        and np.isfinite(fwhm_ref)
        and fwhm_sci > 0
        and fwhm_ref > 0
    ):
        return ""
    return "SCI" if fwhm_sci <= fwhm_ref else "REF"


def _sfft_photometric_flux_correction(
    header,
    convd=None,
    min_disc_pct=3.0,
    max_disc_pct=50.0,
):
    """Return the whole-image SFFT flux correction, or ``None``.

    This correction is valid only when SFFT convolved the science image: both
    the transient and the residual scale then share the convolution flux
    scale.  For ``CONVD=REF`` the transient remains in native science units,
    so multiplying the whole difference would bias the target amplitude.
    """
    actual_convd = convd if convd is not None else _sfft_actual_convd(header)
    if str(actual_convd).strip().upper() != "SCI":
        return None
    try:
        fscal_conv = float(header.get("FSCAL_CONV", header.get("FSCAL", 0.0)))
        fscal_phot = float(header.get("FSCAL_PHOT", 0.0))
        fscal_disc = float(header.get("FSCAL_DISC", np.nan))
    except (TypeError, ValueError):
        return None
    if not (
        np.isfinite(fscal_conv)
        and np.isfinite(fscal_phot)
        and fscal_conv > 0
        and fscal_phot > 0
    ):
        return None
    if not np.isfinite(fscal_disc):
        fscal_disc = (
            abs(fscal_conv - fscal_phot)
            / max(abs(fscal_conv), abs(fscal_phot), 1e-10)
            * 100.0
        )
    if min_disc_pct < fscal_disc <= max_disc_pct:
        return fscal_phot / fscal_conv
    return None


def _sfft_difference_gain(
    header,
    science_gain,
    convd=None,
    flux_corrected=False,
    flux_scale=None,
):
    """Return the gain that converts difference ADU to science electrons.

    ``CONVD=SCI`` scales a science transient by the solved convolution scale,
    so the effective gain must be ``GAIN_SCI / scale``.  ``CONVD=REF`` leaves
    the transient on the native science scale and keeps the science gain.
    ``flux_scale`` allows the caller to supply the kernel sum at the target,
    which can differ from the header mean for a spatially varying solution.
    """
    try:
        science_gain = float(science_gain)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(science_gain) or science_gain <= 0:
        return np.nan

    actual_convd = convd if convd is not None else _sfft_actual_convd(header)
    if str(actual_convd).strip().upper() != "SCI":
        return science_gain

    if flux_scale is not None:
        try:
            fscal = float(flux_scale)
        except (TypeError, ValueError):
            fscal = 0.0
    else:
        scale_key = "FSCAL_PHOT" if flux_corrected else "FSCAL_CONV"
        try:
            fscal = float(header.get(scale_key, 0.0))
        except (TypeError, ValueError):
            fscal = 0.0
        if not (np.isfinite(fscal) and fscal > 0) and not flux_corrected:
            try:
                fscal = float(header.get("FSCAL", 0.0))
            except (TypeError, ValueError):
                fscal = 0.0
    if np.isfinite(fscal) and fscal > 0:
        return science_gain / fscal
    if flux_scale is not None:
        return np.nan

    if not flux_corrected:
        try:
            diff_gain = float(header.get("GAIN", 0.0))
        except (TypeError, ValueError):
            diff_gain = 0.0
        if np.isfinite(diff_gain) and diff_gain > 0:
            return diff_gain
    return science_gain


def _keep_floor_cut(current_mask, bad_mask, metric, min_keep):
    """Apply a boolean cut bounded by a keep-floor on the surviving pool.

    Removes every ``bad_mask`` row still alive in ``current_mask`` when enough
    rows would remain; otherwise removes only the worst-ranked flagged rows
    (highest ``metric``, NaN treated as worst) so at least ``min_keep`` rows
    survive.  Because the floor is evaluated against the accumulated mask,
    successive cuts cannot combine to starve the pool.

    Returns ``(new_mask, n_removed, n_flagged)``.
    """
    current_mask = np.asarray(current_mask, dtype=bool)
    cand = np.asarray(bad_mask, dtype=bool) & current_mask
    n_flagged = int(cand.sum())
    if n_flagged == 0:
        return current_mask, 0, 0
    if int((current_mask & ~cand).sum()) >= min_keep:
        return current_mask & ~cand, n_flagged, n_flagged
    room = int(current_mask.sum()) - min_keep
    if room <= 0:
        return current_mask, 0, n_flagged
    idx = np.flatnonzero(cand)
    vals = np.nan_to_num(np.asarray(metric, dtype=float)[idx], nan=np.inf)
    order = idx[np.argsort(-vals, kind="stable")]
    drop = order[: min(room, len(order))]
    new_mask = current_mask.copy()
    new_mask[drop] = False
    return new_mask, int(len(drop)), n_flagged


def _bounded_centroid(img, x, y, box, wander_max, nonfinite_mask=None):
    """Centroid at (x, y), accepted only within wander_max px of the seed.

    A centroid landing far from its seed is a centroiding failure (the fit
    latched onto a neighbour, a mask edge, or noise), not a real position.
    Bounding the accepted drift makes a wandering centroid equivalent to a
    failed fit, so the caller keeps the source at its seed position instead
    of trusting a corrupted one.  Returns (nan, nan) when neither centroid
    function produces a bounded result.

    ``nonfinite_mask`` is ``~np.isfinite(img)`` precomputed by the caller;
    when None it is computed here.  Passing it avoids one full-image scan
    per call when centroiding many sources on the same image.
    """
    if nonfinite_mask is None:
        nonfinite_mask = ~np.isfinite(img)
    for func in (centroid_2dg, centroid_com):
        try:
            x_c, y_c = centroid_sources(
                img,
                [x],
                [y],
                box_size=box,
                centroid_func=func,
                mask=nonfinite_mask,
            )
            x_f, y_f = float(x_c[0]), float(y_c[0])
            if (
                np.isfinite(x_f)
                and np.isfinite(y_f)
                and abs(x_f - x) <= wander_max
                and abs(y_f - y) <= wander_max
            ):
                return x_f, y_f
        except Exception:
            pass
    return np.nan, np.nan


def fwhm_outlier_clip(values, sigma=3.0, rel_floor=0.10):
    """MAD sigma-clip on per-source FWHM values.

    Returns ``(outlier_mask, median, sigma_eff)`` where ``outlier_mask``
    is True for entries whose FWHM lies outside ``median +/- sigma *
    sigma_eff``.  ``sigma_eff`` is the MAD-scaled scatter floored at
    ``rel_floor`` x median: without the floor a defect-dominated pool
    (MAD collapsing onto the majority locus) flags the genuine stellar
    side as outliers, and even on clean pools the band should never be
    tighter than the irreducible per-source FWHM measurement scatter.
    Non-finite and non-positive entries are kept (not marked): callers
    decide how to vet unmeasurable sizes.
    """
    vals = np.asarray(values, dtype=float)
    finite = np.isfinite(vals) & (vals > 0)
    if int(finite.sum()) == 0 or not np.isfinite(sigma) or sigma <= 0:
        return np.zeros(len(vals), dtype=bool), np.nan, np.nan
    med = float(np.median(vals[finite]))
    mad = float(np.median(np.abs(vals[finite] - med))) * 1.4826
    sig_eff = max(mad, rel_floor * med)
    outlier = finite & (np.abs(vals - med) > sigma * sig_eff)
    return outlier, med, sig_eff
