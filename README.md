<div align="center">

<img src="logo.png" alt="AutoPhOT logo" width="520">



<h1>AutoPhOT: Automated Photometry Of Transients</h1>


[![Anaconda Version](https://anaconda.org/astro-sean/autophot/badges/version.svg)](https://anaconda.org/astro-sean/autophot)
[![Latest Release Date](https://anaconda.org/astro-sean/autophot/badges/latest_release_date.svg)](https://anaconda.org/astro-sean/autophot)
[![License](https://anaconda.org/astro-sean/autophot/badges/license.svg)](https://anaconda.org/astro-sean/autophot)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
[![Downloads](https://anaconda.org/astro-sean/autophot/badges/downloads.svg)](https://anaconda.org/astro-sean/autophot)

[Conda package](https://anaconda.org/astro-sean/autophot) | [Paper](https://ui.adsabs.harvard.edu/abs/2022A%26A...667A..62B) | [Report an issue](https://github.com/Astro-Sean/autophot/issues)

</div>

---

AutoPhOT processes FITS images of transients and variable sources. Built on [Photutils](https://photutils.readthedocs.io/) and [Astropy](https://www.astropy.org/), it locates a target in each frame, measures its flux, calibrates the measurements against survey catalogs, and builds a light curve. It supports different telescopes, filters, and pixel scales, and wraps established astronomy tools at each step: [Astrometry.net](https://astrometry.net/) solves the WCS, [MaxiMask](https://github.com/mpaillassa/MaxiMask) flags cosmic rays, satellite trails, and detector defects, [SExtractor](https://github.com/astromatic/sextractor) detects the sources, [spalipy](https://github.com/Lyalpha/spalipy), [SCAMP](https://github.com/astromatic/scamp), [SWarp](https://github.com/astromatic/swarp), and [astroalign](https://github.com/quatrope/astroalign) align frames and templates, and [SFFT](https://github.com/thomasvrussell/sfft), [HOTPANTS](https://github.com/acbecker/hotpants), or [ZOGY](https://github.com/pmvreeswijk/ZOGY) run the template subtraction.



> [!NOTE]
> One person maintains AutoPhOT. If you find a problem, open an issue on GitHub and I will look into it.

<h2 align="center">What does AutoPhOT do?</h2>

![One epoch end to end: the science frame, the aligned reference, the difference image, and the matched-filter significance map](figures/example_subtraction.png)

- **Hands off photometric measurement.** Give it a folder of FITS frames and a target name or coordinates and it returns a calibrated light curve. *No manual steps in between; images can also run in parallel.*
- **Telescope-agnostic.** Mixed instruments, filters, and pixel scales all ingest fine; it verifies the header WCS or solves a new one with *astrometry.net* anchored to *Gaia DR3*, SIP/TPV distortion included. *The first time it meets an unknown instrument, it asks you to clarify the header details.*
- **Sees and handles contaminants.** A trained CNN (*MaxiMask*) flags cosmic rays, satellite trails, and detector defects before they reach the calibrators or the measurement.
- **Self-adjusting.** Every frame gets its own optimum cutout size, source selection, and aperture radius from the curve of growth, plus the anchor sources used for template flux scaling. *No hand-set constants.*
- **Real PSF fitting.** An empirical PSF (*ePSF* from *photutils*) built from stars in the same frame, fit by *least squares, Poisson likelihood, or MCMC*.
- **Calibrates to known reference sources.** Eight survey catalogs ([Gaia DR3](https://www.cosmos.esa.int/web/gaia/dr3), [Pan-STARRS](https://panstarrs.stsci.edu/), [SDSS](https://www.sdss.org/), [APASS](https://www.aavso.org/apass), [2MASS](https://irsa.ipac.caltech.edu/Missions/2mass.html), [Legacy Survey](https://www.legacysurvey.org/), [SkyMapper](https://skymapper.anu.edu.au/), [RefCAT2](https://archive.stsci.edu/hlsp/atlas-refcat2)) with per-filter choice, color terms, and *Gaia XP synthetic photometry* for bandpasses outside the standard set. You can also supply your own reference sources.
- **Careful handling of template subtraction.** Science and reference images register using various aligners (*[spalipy](https://github.com/Lyalpha/spalipy) (default) / SCAMP/SWarp / reproject / astroalign*), then subtract with a per-image-optimized backend: *SFFT* (default), *HOTPANTS*, or *ZOGY*, with flux scaling and difference-image quality checks.
- **Honest limits.** Injection-and-recovery tests fit with logistic-emcee return a *measured* limiting magnitude for every epoch.

<h2 align="center">Installation</h2>

### Conda (recommended)

```bash
conda install -n base -c conda-forge conda-libmamba-solver
conda config --set solver libmamba

conda create -n autophot -c conda-forge -c astro-sean python=3.12 autophot
conda activate autophot

pip install sfft==1.7.3 sip_tpv==1.1  # not on conda channels
```

AutoPhOT requires Python 3.12 and photutils>=3.1. Conda and pip install these dependencies. Check the installation with:

```bash
python -c "from autophot import AutomatedPhotometry; print('OK')"
autophot-main -h
```

### From source

```bash
git clone https://github.com/Astro-Sean/autophot.git
cd autophot
pip install .
```

For a development checkout use `pip install -e .`. Optional extras cover RefCAT2 queries and the non-default aligners: `pip install ".[refcat,aafitrans,spalipy,tweakwcs,chi2-shift]"` or `pip install ".[all]"`.

The conda package already ships SExtractor, SCAMP, and SWarp. Pip installs rely on those binaries plus `solve-field` (astrometry.net) and HOTPANTS being on `PATH`; all are optional and AutoPhOT falls back to pure-Python paths when they are absent.

`environment.yml` pins every dependency if you want a fully reproducible setup:

```bash
conda env create -f environment.yml
conda activate autophot
pip install -e .
```

<h2 align="center">Quick start</h2>

```python
from autophot import AutomatedPhotometry

config = AutomatedPhotometry.load()
config["fits_dir"] = "/path/to/your/images"
config["target_name"] = "SN2026abc"
config["target_ra"] = 123.456789
config["target_dec"] = -12.345678

output_file = AutomatedPhotometry.run_photometry(default_input=config)
```

- `from autophot import list_parameters; list_parameters()` prints each config key and its default.
- Each FITS header needs a bandpass keyword such as `FILTER`; files without one are skipped. `TELESCOP` and `INSTRUME` let AutoPhOT match the instrument to its `telescope.yml` profile.
- `config["nCPU"] = 4` (or `AUTOPHOT_NCPU=4`, which takes precedence) processes images in parallel, each with its own log. Worker settings like `photometry.aperture_n_jobs` multiply `nCPU`, so keep the product at or below your core count. `nGPU` / `AUTOPHOT_NGPU` pins workers to GPUs round-robin.
- `python -m autophot.batch_main -f im1.fits im2.fits -c config.yml --jobs 4` (or `autophot-batch`) runs a file list without a driver script.

<h2 align="center">Documentation</h2>

[`docs/autophot_methods.pdf`](docs/autophot_methods.pdf) describes the pipeline stages and the photometry, calibration, and detection methods. It also lists every `default_input.yml` parameter with its default and usage notes. The LaTeX source is `docs/autophot_methods.tex`; its tables are generated from `default_input.yml`.

[`docs/photometry_plot_guide.pdf`](docs/photometry_plot_guide.pdf) walks through every diagnostic plot of a real run on the example data: background, source vetting, aperture and PSF photometry, the zeropoint, the subtraction chain, and the completeness curve, with the equations behind each measurement. A good first read for new users.

The [`examples/run_autophot.ipynb`](examples/run_autophot.ipynb) notebook runs template subtraction on real data. Its reference appendix covers folder layouts, catalogs, alignment and subtraction, photometry, post-processing, command-line tools, and the package layout.

<h2 align="center">Citation</h2>


The AutoPhOT paper has been cited in <!-- citation-count -->86<!-- /citation-count --> papers so far (updated: <!-- citation-date -->20-12-2026<!-- /citation-date -->; [full list on SciX](https://scixplorer.org/search?q=citations%28bibcode%3A2022A%26A...667A..62B%29&sort=date%20desc)).


![Cumulative count of papers citing AutoPhOT](figures/citations_over_time.png)

If AutoPhOT is used in your work, please cite:

> Brennan, S. J., & Fraser, M. 2022, A&A, 667, A62

```bibtex
@ARTICLE{2022A&A...667A..62B,
       author = {{Brennan}, S.~J. and {Fraser}, M.},
        title = "{The AUTOmated Photometry Of Transients pipeline (AutoPhOT)}",
      journal = {\aap},
         year = 2022,
        month = nov,
       volume = {667},
          eid = {A62},
        pages = {A62},
          doi = {10.1051/0004-6361/202243067},
archivePrefix = {arXiv},
       eprint = {2201.02635},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022A%26A...667A..62B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
