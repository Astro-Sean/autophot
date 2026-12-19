# Changelog

All notable changes to AutoPhOT are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Repository restructured into a real ``autophot`` package. All pipeline
  modules now live under ``autophot/`` in domain subpackages
  (``pipeline``, ``photometry``, ``calibration``, ``subtraction``,
  ``analysis``, ``services``, ``core``, ``data``, ``gaia_curves``).
- ``databases/`` moved to ``autophot/data/`` and is resolved via
  ``importlib.resources`` (``functions.data_path``).
- ``check.py`` renamed to ``autophot.pipeline.telescope``;
  ``inspect_telescope.py`` merged into it.
- Installing the package no longer exposes ~25 generically named
  top-level modules (``functions``, ``check``, ``catalog``, ``main``,
  ...) in the global namespace.
- New unified ``autophot`` CLI with subcommands; the historical console
  scripts (``autophot-main``, ``autophot-driver``,
  ``autophot-inspect-telescope``, ``autophot-gaia-curves``) are unchanged.
- ``scripts/`` and ``docs/`` (minus the arXiv PDF) are now tracked.
- User-facing transient labels now keep the TNS ``name_prefix`` (e.g.
  ``SN 2022mop`` rather than ``2022mop``) in terminal output, stage
  headers, the end-of-image summary, the ``Calib_*.csv`` target header,
  and plot titles/labels (lightcurve table, periodogram, color
  composite, aperture/PSF multi-target diagnostics, additional-target
  names).  Catalog cache paths still use the canonical prefix-stripped
  name so on-disk keys are unchanged.

### Removed

- Legacy flat-layout imports removed. ``import main``,
  ``from functions import ...``, ``from utils.run_sfft import ...``,
  ``import check``, ``import autophot_gaia_curves`` etc. no longer work.
  Use ``autophot.<sub>.<module>`` paths, e.g.
  ``from autophot.photometry.psf import PSF`` or
  ``from autophot.subtraction.run_sfft import run_sfft``.
- ``python main.py`` is replaced by ``python -m autophot.pipeline.main``
  (the driver already launches children this way).
- The ``pan_starrs`` ``w`` band mapping (``w: rMeanPSFMag``) is removed:
  the PS1 mean-object table carries no ``wMeanPSFMag`` (wP1 exists only
  in stack data), so w-band images now get an honest "not served" instead
  of a wrong-band calibration.

### Added

- ``catalog.legacy_nsources`` (default 1000): configurable row cap for
  Legacy Survey queries, previously a hardcoded library default.
- ``catalog.refcat_casjobs_timeout_sec`` (default 3600): bound on waiting
  for a queued MAST CasJobs RefCat2 job, previously unbounded.
- ``tests/test_catalog_backends.py``: backend-schema and failure-mode
  coverage for the catalog acquisition layer.

### Fixed

- ``build_complete_catalog`` no longer aborts on the first member
  catalog without coverage; members that fail, clean to nothing, or
  return no rows are skipped with a warning, and an all-failed build
  returns empty without writing a cache file.
- Backend quality gates that silently no-op when a survey drops the
  column they filter on now warn once per process (e.g. 2MASS ``Qflg``,
  SDSS ``clean``, SkyMapper ``class_star``).
- ``refcat`` is admitted to ``use_catalog: auto`` when a credential-free
  backend can serve it (local copy or VizieR mirror); MAST credentials
  are only required for the CasJobs path.
- ``fetch_refcat2_local`` cone filter now wraps RA across RA=0 instead of
  dropping sources east of the meridian.
- Error-model audit fixes (Scorr/variance handling): PSF-path injection
  trials now add the Poisson term on the realized stamp
  (``clip(control + model, 0)/gain``) instead of a model-only term, so
  trials share the ``calc_total_error`` convention the delivered fits
  use - limits on Scorr-weighted epochs were biased deep at real-flux
  sites.  The matched-filter map, its injection-trial stamp term, and
  the empirical-FAP null now share one sigma convention
  (``sqrt(V_D)`` minus the per-pixel astrometric term the map re-adds
  coherently); the trial stamp ``z`` previously mixed the propagated
  ``V_D`` scale with the smooth ``background_rms`` scale.
- Frame-level systematic folds (SFFT kernel-model, flux-scale
  discrepancy, LPI background-infill) now apply to additional-target
  and other-transient rows, not only the primary target; the
  inverted-column fold adds kernel+scale terms in quadrature.
- ``local_bkg_flux_error`` budgets the annulus actually used (shrunk
  radii or the global-median fallback), not the configured radii.
- The ODR zeropoint systematic floor uses the mode-anchored
  clipped-locus MAD, matching the MCMC estimator (BUG 147); the
  all-points MAD was contamination-inflated.
- ``maxPixel_err`` uses ``clip(peak,0)`` for the Poisson term (negative
  peaks no longer get phantom noise); ``smooth_variance_sigma`` now
  smooths the variance rather than sigma (removes the Jensen bias).
- Silent error-map fills (``_sanitize_error_array`` non-finite pixels,
  ``background_rms`` NaN fills, ``scorr_variance_bkg_map`` fallback)
  now log instead of filling silently.
- Stale catalog caches are refreshed for all nine backends (was three);
  pre-proper-motion Gaia caches and caches from failed GaiaXPy builds are
  detected and rebuilt once.
- ``clean()`` writes the proper-motion-propagated Gaia positions back to
  RA/DEC so a row's sky and pixel positions share the observation epoch.
- ``check_starshape`` no longer crashes when all cutouts fail or masks
  misalign, no longer mutates the caller's DataFrame, and now applies the
  roundness/sharpness masks it computes.
- ``catalog.max_distance`` is re-evaluated per image from the configured
  baseline, so a wide-field query no longer loosens the distance cut for
  later narrow fields.
- VizieR ``VIZIER_SERVER``/``ROW_LIMIT`` are saved and restored per
  query; they no longer leak process-wide onto the shared singleton.
- ``download()`` raises ``ValueError`` instead of ``sys.exit()`` for an
  unrecognized catalog name.
- A queued MAST CasJobs job can no longer hang the pipeline
  (``refcat_casjobs_timeout_sec``).
