"""Injection/recovery validation of the ZOGY subtraction chain.

The adversarial review's central falsification demand: inject transients of
known flux into science frames, run the full backend chain (flux-scale
estimation, kernel fitting, preconvolution, direct difference), and check
that recovered fluxes are unbiased, linear, and that blank-sky false
positives match the significance map's predictions.

These tests exercise Templates._subtract_zogy end-to-end on synthetic
images with known truth.  They are the seed of the broader Monte Carlo
validation the review required; they cover the backend chain, not yet the
alignment/photometry wrappers around it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astropy.io import fits

from autophot.subtraction.templates import Templates


def _gauss_psf(sigma: float, size: int = 31) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-0.5 * (ax[None, :] ** 2 + ax[:, None] ** 2) / sigma ** 2)
    return g / g.sum()


def _make_image(rng, shape, psf, sources, noise_sig):
    img = rng.normal(0.0, noise_sig, shape)
    for (x, y, f) in sources:
        s = psf.shape[0] // 2
        img[y - s : y + s + 1, x - s : x + s + 1] += f * psf
    return img


SHAPE = (128, 128)
# Static population: shared by science and template, must cancel.
STATICS = [(30, 30, 4000.0), (60, 25, 3000.0), (95, 40, 2500.0),
           (25, 90, 3500.0), (100, 100, 2000.0)]
# Injection positions: away from statics and edges.
INJ_XY = [(70, 70), (45, 105), (108, 70), (75, 45)]
SCI_SIGMA = 2.0
REF_SIGMA = 2.5  # broader template: exercises kernel matching + preconvolution
FLUX_SCALE = 1.3  # science counts are 1.3x reference per unit source flux


def _write(path, data, exptime=None):
    hdr = fits.Header()
    if exptime is not None:
        hdr["EXPTIME"] = exptime
    fits.writeto(str(path), np.asarray(data, dtype=float), hdr, overwrite=True)
    return str(path)


def _gauss_capture_fraction(r_px: float, sigma: float) -> float:
    """Enclosed flux fraction of a circular aperture for a Gaussian PSF."""
    return 1.0 - np.exp(-(r_px ** 2) / (2.0 * sigma ** 2))


def _aperture_flux(img, x, y, r=6.0, r_in=9.0, r_out=13.0):
    """Circular aperture sum with local background from an annulus."""
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    ap = d2 <= r * r
    ann = (d2 > r_in * r_in) & (d2 <= r_out * r_out) & np.isfinite(img)
    bkg = float(np.nanmedian(img[ann])) if ann.sum() > 10 else 0.0
    vals = img[ap & np.isfinite(img)]
    return float(vals.sum() - bkg * vals.size)


def _run_chain(tmp_path, seed, inj_fluxes, noise=1.0):
    """Build science+template, inject transients, run the subtraction chain.

    Returns (diff_image, injected) where injected is a list of
    (x, y, true_flux_counts_in_diff_units).
    """
    rng = np.random.default_rng(seed)
    psf_n = _gauss_psf(SCI_SIGMA)
    psf_r = _gauss_psf(REF_SIGMA)
    sci_sources = [(x, y, f * FLUX_SCALE) for x, y, f in STATICS]
    injected = []
    for (x, y), ftrue in zip(INJ_XY, inj_fluxes):
        if ftrue and ftrue > 0:
            # Injected in science units; FLUX_SCALE folds into the diff the
            # same way it does for statics.
            sci_sources.append((x, y, ftrue * FLUX_SCALE))
            injected.append((x, y, ftrue * FLUX_SCALE))
    sci = _make_image(rng, SHAPE, psf_n, sci_sources, noise)
    ref = _make_image(rng, SHAPE, psf_r, STATICS, noise)

    sci_f = _write(tmp_path / "sci.fits", sci, exptime=300.0)
    ref_f = _write(tmp_path / "ref.fits", ref, exptime=300.0)
    diff_f = str(tmp_path / "diff.fits")
    psf_n_f = _write(tmp_path / "psf_n.fits", psf_n)
    psf_r_f = _write(tmp_path / "psf_r.fits", psf_r)

    cfg = {
        "wdir": str(tmp_path),
        "template_subtraction": {
            "sky_subtract": True,
            "forceconv": "AUTO",
            "zogy_write_score_images": True,
        },
    }
    t = Templates(input_yaml=cfg)
    hdr = fits.getheader(sci_f)
    # Pass the static positions as matching sources so the preferred
    # aperture flux-scale estimator is exercised - without them the chain
    # silently falls back to the PSF-biased pixel-ratio estimator and the
    # harness validates the wrong thing.
    res = t._subtract_zogy(
        sci_f, ref_f, diff_f, hdr,
        psf_n_f, psf_r_f,
        science_saturate=1e9,
        template_saturate=1e9,
        method="zogy",
        science_fwhm=SCI_SIGMA * 2.3548,
        template_fwhm=REF_SIGMA * 2.3548,
        matching_sources=[(x, y) for x, y, _f in STATICS],
    )
    assert res == "done", f"subtraction did not complete: {res}"
    diff = np.asarray(fits.getdata(diff_f), dtype=float)
    return diff, injected


class TestInjectionRecovery:
    """End-to-end flux recovery through the fixed subtraction chain."""

    def test_flux_recovery_unbiased_and_linear(self, tmp_path):
        """Recovered flux must scale linearly with injected flux and pass
        through zero - the review's core quantitative demand."""
        flux_levels = [500.0, 1500.0, 4000.0, 0.0]
        n_seeds = 4
        rec = {f: [] for f in flux_levels}
        for seed in range(n_seeds):
            sub = tmp_path / f"run{seed}"
            sub.mkdir()
            diff, injected = _run_chain(sub, seed, flux_levels)
            for x, y, ftrue in injected:
                rec[ftrue / FLUX_SCALE].append(
                    _aperture_flux(diff, x, y) / FLUX_SCALE
                )
        # The diff carries science units; the aperture capture fraction for
        # the broader (matched) PSF corrects the expectation.
        capture = _gauss_capture_fraction(6.0, REF_SIGMA)
        for ftrue in (500.0, 1500.0, 4000.0):
            vals = np.asarray(rec[ftrue]) / ftrue
            med = float(np.median(vals))
            # Median recovery within 12% of the capture-corrected truth.
            assert med == pytest.approx(capture, abs=0.12), (
                f"flux {ftrue}: median recovery fraction {med:.3f} "
                f"vs capture-corrected expectation {capture:.3f}"
            )
        # Linearity: recovered flux at 4000 must be ~8x that at 500.
        r4000 = float(np.median(np.asarray(rec[4000.0])))
        r500 = float(np.median(np.asarray(rec[500.0])))
        assert r4000 / r500 == pytest.approx(8.0, rel=0.10)

    def test_zero_injection_recovers_zero(self, tmp_path):
        """A position with no injected flux must recover ~zero flux: no
        subtraction-generated ghost flux."""
        flux_levels = [0.0, 0.0, 0.0, 0.0]
        diff, _ = _run_chain(tmp_path, 7, flux_levels)
        for x, y in INJ_XY:
            f = _aperture_flux(diff, x, y)
            # Noise in an r=6 aperture: sigma_pix * sqrt(N) scaled by the
            # noise inflation of the convolved template.  Generous bound of
            # 300 counts against a systematic floor - ghost flux from
            # mis-scaling or misregistration would be a fixed fraction of
            # the 2000-4000 count statics.
            assert abs(f) < 300.0, f"ghost flux {f:.1f} at ({x},{y})"

    def test_blank_sky_false_positives(self, tmp_path):
        """Blank-sky scorr must not produce significant excesses: the
        significance map is the pipeline's detection gate, so its tail
        behaviour is the false-positive budget."""
        diff, _ = _run_chain(tmp_path, 11, [1500.0, 1500.0, 1500.0, 1500.0])
        scorr = np.asarray(
            fits.getdata(tmp_path / "zogy_scorr_diff.fits"), dtype=float
        )
        yy, xx = np.mgrid[0 : scorr.shape[0], 0 : scorr.shape[1]]
        excl = np.zeros(scorr.shape, bool)
        for x, y, _f in STATICS + [(x, y, 0) for x, y in INJ_XY]:
            excl |= (xx - x) ** 2 + (yy - y) ** 2 < 15 ** 2
        edge = 14
        inner = np.zeros_like(excl)
        inner[edge:-edge, edge:-edge] = True
        blank = scorr[~excl & inner & np.isfinite(scorr)]
        # No blank pixel may exceed 5 sigma: chance expectation at
        # threshold 5 for a few thousand pixels is ~1e-3, so a single
        # exceedance already indicates mis-calibrated significance.
        assert np.abs(blank).max() < 5.0, (
            f"blank-sky significance peaks at {np.abs(blank).max():.1f} "
            "- false positives at detection threshold"
        )
        # Bulk calibration: unit-normal within measurement tolerance.
        assert 0.5 < blank.std() < 1.5

    def test_detection_efficiency_at_moderate_snr(self, tmp_path):
        """Transients well above the noise floor must be detected in every
        realization - completeness at moderate S/N is the other half of
        the detection budget."""
        n_seeds = 4
        n_det = 0
        n_tot = 0
        for seed in range(20, 20 + n_seeds):
            sub = tmp_path / f"det{seed}"
            sub.mkdir()
            diff, injected = _run_chain(sub, seed, [1500.0] * 4)
            scorr = np.asarray(
                fits.getdata(sub / "zogy_scorr_diff.fits"), dtype=float
            )
            for x, y, _f in injected:
                stamp = scorr[y - 3 : y + 4, x - 3 : x + 4]
                n_tot += 1
                if np.nanmax(stamp) > 4.0:
                    n_det += 1
        assert n_det == n_tot, f"detected {n_det}/{n_tot} at 1500 counts"
