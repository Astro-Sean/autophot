"""Injection/recovery validation of the template-subtraction chain.

The adversarial review's central falsification demand: inject transients of
known flux into science frames, run the full backend chain (flux-scale
estimation, kernel fitting, preconvolution, direct difference), and check
that recovered fluxes are unbiased, linear, and that blank-sky false
positives match the significance map's predictions.

These tests exercise the subtraction backends end-to-end on synthetic
images with known truth: Templates._subtract_zogy for the ZOGY chain and
the public Templates.subtract(method="sfft") for the external SFFT
backend.  TestDiffPhotometryPrecision closes the loop on the difference
image with fixed-centroid photutils PSF photometry, checking error-bar
calibration (pull distribution) against the pipeline's own empirical
noise-factor correction.  The alignment/photometry wrappers above the
backends remain outside this harness.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astropy.io import fits
from astropy.table import Table
from photutils.psf import ImagePSF, PSFPhotometry

from autophot.photometry.aperture import _empirical_noise_factor
from autophot.subtraction.templates import Templates, _zogy_residual_shift


def _gauss_psf(sigma: float, size: int = 31) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-0.5 * (ax[None, :] ** 2 + ax[:, None] ** 2) / sigma ** 2)
    return g / g.sum()


def _make_image(rng, shape, sigma, sources, noise_sig, stamp_half=15):
    """Synthetic frame: Gaussian pixel noise plus normalized Gaussian sources.

    ``sources`` is a list of ``(x, y, flux)`` with **0-based** x, y that may
    be fractional.  Each stamp is the PSF point-sampled at detector-pixel
    centres around the (possibly fractional) source position - the
    effective-PSF convention the pipeline's own injection trials use - and
    renormalised to sum 1 so the injected flux is conserved on the pixel
    grid regardless of sub-pixel phase.  Stamps clipped by the image edge
    are truncated with the window, not rebroadcast.
    """
    img = rng.normal(0.0, noise_sig, shape)
    gy, gx = np.mgrid[
        -stamp_half : stamp_half + 1, -stamp_half : stamp_half + 1
    ]
    for (x, y, f) in sources:
        cx, cy = int(np.floor(x)), int(np.floor(y))
        stamp = np.exp(
            -0.5 * ((gx + cx - x) ** 2 + (gy + cy - y) ** 2) / sigma ** 2
        )
        stamp /= stamp.sum()
        y0, y1 = cy - stamp_half, cy + stamp_half + 1
        x0, x1 = cx - stamp_half, cx + stamp_half + 1
        sy0, sx0 = max(0, -y0), max(0, -x0)
        sy1 = stamp.shape[0] - max(0, y1 - shape[0])
        sx1 = stamp.shape[1] - max(0, x1 - shape[1])
        iy0, ix0 = y0 + sy0, x0 + sx0
        iy1, ix1 = y0 + sy1, x0 + sx1
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        img[iy0:iy1, ix0:ix1] += f * stamp[sy0:sy1, sx0:sx1]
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

# --- Precision-photometry / SFFT field -------------------------------------
# Fractional injection positions exercise the sub-pixel stamp painter; all
# are >=15 px from the edge and >=15 px from any static/empty position.
FRAC_INJ_XY = [(70.55, 70.30), (45.30, 105.65), (108.65, 70.45), (75.40, 45.60)]
FRAC_INJ_FLUX = [1500.0, 2500.0, 1500.0, 2500.0]  # reference-count units
# Two blank-sky positions used for the zero-flux ghost check.
EMPTY_XY = [(55.5, 60.5), (115.4, 95.6)]
# Denser, brighter, well-separated static pool (nearest pair >=18 px) for
# the precision tests: more aperture-scale ratios and more LSQ kernel
# stamps per realization, without wing overlap biasing either estimate.
STATICS_DENSE = [
    (x, y, f * 2.5)
    for x, y, f in (
        STATICS
        + [
            (16, 55, 9000.0), (50, 80, 8000.0), (112, 28, 9500.0),
            (85, 15, 7800.0), (15, 110, 9200.0), (63, 111, 8200.0),
            (65, 90, 7200.0),
        ]
    )
]
# ZOGY options tuned for this field.  ``forceconv: SCI`` convolves the
# sharper science PSF onto the reference PSF, so the difference image
# carries the known REF_SIGMA PSF that the photometry model is built
# from.  ``zogy_astrometric_shift`` is on (the production default): the
# frames are aligned by construction, and the corrected unnormalized
# cross-correlation estimator returns "already aligned" (~0.01 px
# measured null scatter) on them, so this test now exercises the
# production path.  It was previously disabled because the OLD
# phase-normalized estimator injected ~0.3 px spurious shifts on
# different-seeing pairs - the bug TestZogyResidualShift and
# TestZogyShiftEndToEnd guard.  The LSQ kernel support is deliberately
# left at its production default: the kernel-width-scaled compact stencil
# (4 sigma_k + 1 px, sigma_k = 1.5 px here -> hw 7) keeps the solve off
# the b0/kernel-mass degenerate taps that biased recovered flux ~+1% at
# the old 0.8*FWHM+3 sizing (hw 8).  This test is the regression guard
# for that sizing choice.
DIFF_TS = {
    "forceconv": "SCI",
    "zogy_astrometric_shift": True,
}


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


def _run_chain(
    tmp_path,
    seed,
    inj_fluxes,
    noise=1.0,
    statics=STATICS,
    inj_xy=INJ_XY,
    ts_overrides=None,
    ref_shift=None,
):
    """Build science+template, inject transients, run the subtraction chain.

    ``statics``/``inj_xy``/``ts_overrides`` let a caller use a denser field,
    fractional injection positions, or non-default template_subtraction
    settings; defaults reproduce the original behaviour exactly.
    ``ref_shift=(dx, dy)`` draws the reference stars at ``(x+dx, y+dy)``
    while the ``matching_sources`` hint stays at the science positions,
    mimicking a bulk misregistration left by the global alignment.

    Returns (diff_image, injected) where injected is a list of
    (x, y, true_flux_counts_in_diff_units).
    """
    rng = np.random.default_rng(seed)
    psf_n = _gauss_psf(SCI_SIGMA)
    psf_r = _gauss_psf(REF_SIGMA)
    sci_sources = [(x, y, f * FLUX_SCALE) for x, y, f in statics]
    injected = []
    for (x, y), ftrue in zip(inj_xy, inj_fluxes):
        if ftrue and ftrue > 0:
            # Injected in science units; FLUX_SCALE folds into the diff the
            # same way it does for statics.
            sci_sources.append((x, y, ftrue * FLUX_SCALE))
            injected.append((x, y, ftrue * FLUX_SCALE))
    ref_sources = list(statics)
    if ref_shift is not None:
        _rdx, _rdy = float(ref_shift[0]), float(ref_shift[1])
        ref_sources = [(x + _rdx, y + _rdy, f) for x, y, f in statics]
    sci = _make_image(rng, SHAPE, SCI_SIGMA, sci_sources, noise)
    ref = _make_image(rng, SHAPE, REF_SIGMA, ref_sources, noise)

    sci_f = _write(tmp_path / "sci.fits", sci, exptime=300.0)
    ref_f = _write(tmp_path / "ref.fits", ref, exptime=300.0)
    diff_f = str(tmp_path / "diff.fits")
    psf_n_f = _write(tmp_path / "psf_n.fits", psf_n)
    psf_r_f = _write(tmp_path / "psf_r.fits", psf_r)

    ts_cfg = {
        "sky_subtract": True,
        "forceconv": "AUTO",
        "zogy_write_score_images": True,
    }
    if ts_overrides:
        ts_cfg.update(ts_overrides)
    cfg = {
        "wdir": str(tmp_path),
        "template_subtraction": ts_cfg,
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
        matching_sources=[(x, y) for x, y, _f in statics],
    )
    assert res == "done", f"subtraction did not complete: {res}"
    diff = np.asarray(fits.getdata(diff_f), dtype=float)
    return diff, injected


def _blank_sigma(diff, source_xy, edge=14, exclude_r=15.0):
    """Robust per-pixel scatter of blank diff pixels (source disks + edge
    excluded) - the constant error floor for the photometry tests."""
    yy, xx = np.mgrid[0 : diff.shape[0], 0 : diff.shape[1]]
    excl = np.zeros(diff.shape, bool)
    for x, y in source_xy:
        excl |= (xx - x) ** 2 + (yy - y) ** 2 < exclude_r ** 2
    inner = np.zeros_like(excl)
    inner[edge:-edge, edge:-edge] = True
    blank = diff[~excl & inner & np.isfinite(diff)]
    med = float(np.median(blank))
    return float(1.4826 * np.median(np.abs(blank - med)))


class TestZogyResidualShift:
    """``_zogy_residual_shift``: the ZOGY residual-translation estimator
    (Zackay, Ofek & Gal-Yam 2016, III.4).

    The unnormalized cross-correlation estimator replaced the
    phase-normalized refiner that applied ~0.3-0.7 px spurious
    "corrections" to already-aligned pairs (its whitened cross-power
    spectrum is noise-dominated on different-seeing data, and the
    apply-and-remeasure check was self-consistent with the wrong
    answer).  These tests pin the null behaviour of the production
    default and its recovery of a true sub-pixel displacement.
    """

    @staticmethod
    def _pair(seed, ref_shift=(0.0, 0.0)):
        """Science/reference pair on the 5-source STATICS field.

        ``ref_shift=(dy, dx)`` is the displacement the reference content
        carries relative to the science, so the returned correction is
        minus the displacement.  Inputs are median-subtracted and pass a
        full-overlap validity mask, matching the filled/cleaned arrays
        the production caller hands the estimator.
        """
        rng = np.random.default_rng(seed)
        dy_t, dx_t = float(ref_shift[0]), float(ref_shift[1])
        sci_sources = [(x, y, f * FLUX_SCALE) for x, y, f in STATICS]
        ref_sources = [(x + dx_t, y + dy_t, f) for x, y, f in STATICS]
        sci = _make_image(rng, SHAPE, SCI_SIGMA, sci_sources, 1.0)
        ref = _make_image(rng, SHAPE, REF_SIGMA, ref_sources, 1.0)
        sci = sci - float(np.median(sci))
        ref = ref - float(np.median(ref))
        return sci, ref, np.ones(SHAPE, dtype=bool)

    def test_aligned_pairs_apply_no_shift(self):
        """Zero-offset pairs must never be corrected - the regression the
        split-half + significance-floor verification guards."""
        for seed in range(8):
            sci, ref, valid = self._pair(seed)
            _dy, _dx, info = _zogy_residual_shift(sci, ref, valid)
            assert info["applied"] is False, (
                f"seed {seed}: applied spurious shift "
                f"{info.get('shift')} px (reason={info.get('reason')})"
            )

    def test_true_displacement_is_recovered(self):
        """A real (dy, dx) = (0.6, -0.4) px template displacement must be
        applied: the returned shift is the correcting translation."""
        for seed in range(4):
            sci, ref, valid = self._pair(seed, ref_shift=(0.6, -0.4))
            dy, dx, info = _zogy_residual_shift(sci, ref, valid)
            assert info["applied"] is True and info["verified"] is True, (
                f"seed {seed}: true shift not applied "
                f"(reason={info.get('reason')})"
            )
            assert dy == pytest.approx(-0.6, abs=0.1)
            assert dx == pytest.approx(+0.4, abs=0.1)

    def test_phase_estimator_accepted(self):
        """``estimator="phase"`` (the legacy normalized weighting) remains
        a selectable option: the call runs and reports its decision.
        Its less strict null behaviour is documented in the function
        docstring, so only the interface is asserted here."""
        sci, ref, valid = self._pair(0)
        dy, dx, info = _zogy_residual_shift(
            sci, ref, valid, estimator="phase"
        )
        assert info["estimator"] == "phase"
        assert np.isfinite(dy) and np.isfinite(dx)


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


def _write_wcs(path, data, exptime=300.0, fwhm=4.7):
    """Write a FITS frame carrying a valid celestial WCS (and the scalar
    header cards the public subtract() entry point consumes)."""
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = 64.0
    hdr["CRPIX2"] = 64.0
    hdr["CRVAL1"] = 150.0
    hdr["CRVAL2"] = 2.0
    hdr["CDELT1"] = -0.0002778
    hdr["CDELT2"] = 0.0002778
    hdr["EXPTIME"] = exptime
    hdr["GAIN"] = 1.0
    hdr["SATURATE"] = 60000.0
    hdr["FWHM"] = fwhm
    hdr["FILTER"] = "r"
    fits.writeto(str(path), np.asarray(data, dtype=float), hdr, overwrite=True)
    return str(path)


def _run_sfft_chain(tmp_path, seed):
    """Build science+template on a shared WCS grid, inject transients, and
    run the public subtract() entry point with the external SFFT backend.

    Returns (diff_fpath, kernel_half_width, injected_ref) where
    injected_ref is a list of (x, y, injected counts in reference units).
    """
    rng = np.random.default_rng(seed)
    sci_sources = [(x, y, f * FLUX_SCALE) for x, y, f in STATICS_DENSE]
    injected = []
    for (x, y), ftrue in zip(FRAC_INJ_XY, FRAC_INJ_FLUX):
        sci_sources.append((x, y, ftrue * FLUX_SCALE))
        injected.append((x, y, ftrue))
    sci = _make_image(rng, SHAPE, SCI_SIGMA, sci_sources, 1.0)
    ref = _make_image(rng, SHAPE, REF_SIGMA, STATICS_DENSE, 1.0)

    sci_f = _write_wcs(
        tmp_path / "sci.fits", sci, fwhm=SCI_SIGMA * 2.3548
    )
    ref_f = _write_wcs(
        tmp_path / "ref.fits", ref, fwhm=REF_SIGMA * 2.3548
    )
    # The target position is the first injected transient: the pipeline
    # uses it to ban the transient from the kernel-fit prior pool, the
    # same protection it gives real targets.
    cfg = {
        "wdir": str(tmp_path),
        "target_x_pix": FRAC_INJ_XY[0][0],
        "target_y_pix": FRAC_INJ_XY[0][1],
        "fwhm": SCI_SIGMA * 2.3548,
        "nCPU": 1,
        "template_subtraction": {
            "sky_subtract": True,
            "forceconv": "AUTO",
            "sfft_num_threads": 1,
        },
    }
    t = Templates(input_yaml=cfg)
    diff_f, _mask, _masked_centers, kernel_half_width = t.subtract(
        sci_f,
        ref_f,
        method="sfft",
        kernel_order=0,
        matching_sources=[(x, y) for x, y, _f in STATICS_DENSE],
    )
    return diff_f, kernel_half_width, injected


class TestDiffPhotometryPrecision:
    """Fixed-centroid PSF-photometry closure on ZOGY difference images.

    The chain deliverable is not just a visually clean subtraction: the
    pipeline must also deliver fluxes whose stated errors behave like
    real errors.  This class injects known transients at fractional
    pixel positions, photometers them at the known centroids with a PSF
    model built from the known reference PSF (CONVD=SCI means the diff
    carries the REF_SIGMA PSF), and checks the pull distribution
    (f_fit - f_true) / flux_err: median near zero (no residual bias),
    scatter near unity (calibrated errors), ghost flux absent at empty
    positions, and consistency with the pipeline's own empirical
    noise-factor correction for resampling-correlated noise.
    """

    @staticmethod
    def _forced_phot(diff, err, positions_flux):
        """Fixed-centroid PSFPhotometry at injected/blank positions."""
        psf = ImagePSF(_gauss_psf(REF_SIGMA), oversampling=1)
        psf.x_0.fixed = True
        psf.y_0.fixed = True
        phot = PSFPhotometry(psf, fit_shape=(15, 15))
        init = Table(
            {
                "x_0": [p[0] for p in positions_flux],
                "y_0": [p[1] for p in positions_flux],
                "flux": [1000.0] * len(positions_flux),
            }
        )
        return phot(diff, error=err, init_params=init)

    def test_fractional_stamp_conserves_flux_and_position(self):
        """Sanity of the harness itself: a fractional-position stamp must
        conserve its injected flux and reproduce the injected centroid -
        otherwise every downstream pull is garbage in, garbage out."""
        rng = np.random.default_rng(0)
        x0, y0, flux = 70.55, 70.30, 2000.0
        img = _make_image(rng, SHAPE, REF_SIGMA, [(x0, y0, flux)], 0.0)
        total = float(img.sum())
        # Point-sampled PSF renormalized to unit sum: total conserved to
        # float precision (edge clipping cannot fire at this position).
        assert total == pytest.approx(flux, rel=1e-6)
        yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
        cx = float((img * xx).sum() / total)
        cy = float((img * yy).sum() / total)
        assert cx == pytest.approx(x0, abs=0.01)
        assert cy == pytest.approx(y0, abs=0.01)

    def test_fixed_centroid_photometry_pulls(self, tmp_path):
        """Recovered fluxes at the true centroids must be unbiased and
        carry ~calibrated errors."""
        source_xy = (
            [(x, y) for x, y, _f in STATICS_DENSE]
            + FRAC_INJ_XY
            + EMPTY_XY
        )
        positions_flux = (
            [(x, y, f * FLUX_SCALE) for (x, y), f in zip(FRAC_INJ_XY, FRAC_INJ_FLUX)]
            + [(x, y, 0.0) for x, y in EMPTY_XY]
        )
        pulls = []
        ratios = []
        enf_diff = None
        enf_err = None
        n_seeds = 6
        for seed in range(n_seeds):
            sub = tmp_path / f"p{seed}"
            sub.mkdir()
            diff, _injected = _run_chain(
                sub,
                seed,
                FRAC_INJ_FLUX,
                statics=STATICS_DENSE,
                inj_xy=FRAC_INJ_XY,
                ts_overrides=DIFF_TS,
            )
            sigma_blank = _blank_sigma(diff, source_xy)
            assert sigma_blank > 0
            err = np.full(diff.shape, sigma_blank)
            res = self._forced_phot(diff, err, positions_flux)
            for row, (x, y, ftrue) in zip(res, positions_flux):
                fmeas = float(row["flux_fit"])
                ferr = float(row["flux_err"])
                assert np.isfinite(fmeas) and np.isfinite(ferr) and ferr > 0
                if ftrue > 0:
                    pulls.append((fmeas - ftrue) / ferr)
                    ratios.append(fmeas / ftrue)
                else:
                    # Zero-flux ghost check: no fake signal at a blank
                    # position beyond 5 sigma.
                    assert abs(fmeas) < 5.0 * ferr, (
                        f"ghost flux {fmeas:.1f} +- {ferr:.1f} "
                        f"at empty ({x},{y}), seed {seed}"
                    )
            if seed == 0:
                enf_diff = diff
                enf_err = err
        pulls = np.asarray(pulls)
        ratios = np.asarray(ratios)
        assert len(pulls) == 4 * n_seeds
        med_ratio = float(np.median(ratios))
        med_pull = float(np.median(pulls))
        pull_std = float(pulls.std())
        # Recovered/injected must be unbiased at the percent level.
        assert med_ratio == pytest.approx(1.0, abs=0.03), (
            f"median recovered/injected {med_ratio:.4f}"
        )
        # Pull distribution centred on zero: |median(pull)| < 0.25
        # catches a coherent flux-scale/PSF-model bias; the raw scatter
        # must sit in the honest-error window (well below 0.5 would mean
        # over-dispersed error bars, far above 1 means under-dispersed).
        assert abs(med_pull) < 0.25, f"median pull {med_pull:+.3f}"
        assert 0.5 < pull_std < 2.2, f"raw pull std {pull_std:.3f}"
        # The pipeline's own empirical-noise-factor machinery on one of
        # the diffs must agree with the observed pull scatter: factor in
        # [1, 3] (it can only inflate errors), and rescaling the pull
        # scatter by it must land near unity.
        factor, n_ap = _empirical_noise_factor(
            enf_diff,
            enf_err,
            4.0,
            9,
            14,
            source_xy=source_xy,
            n_trials=800,
            seed=0,
        )
        assert n_ap >= 50, f"ENF usable apertures {n_ap}"
        assert 1.0 <= factor <= 3.0, f"empirical noise factor {factor:.3f}"
        corrected = pull_std / factor
        assert 0.6 <= corrected <= 1.5, (
            f"ENF-corrected pull std {corrected:.3f} "
            f"(raw {pull_std:.3f}, factor {factor:.3f}) - "
            "far below 1 means the base error is over-dispersed"
        )


class TestSFFTRecovery:
    """Recovery of injected transients through the external SFFT backend.

    Exercises the public subtract() entry point (WCS validation, mask
    building, sky subtraction, SFFT subprocess, quality checks) rather
    than the internal ZOGY helper, so the backend the pipeline runs by
    default is covered by the same injection/recovery falsification.
    """

    _needs_sfft = pytest.mark.skipif(
        importlib.util.find_spec("sfft") is None
        or shutil.which("sex") is None,
        reason="sfft package or SExtractor binary not available",
    )

    @_needs_sfft
    def test_sfft_recovers_injected_flux(self, tmp_path):
        """Injected transients must come back within +-15% of
        capture-corrected truth, and empty positions must not show ghost
        flux - mirroring the ZOGY harness's falsification demand on the
        external backend."""
        cap = _gauss_capture_fraction(6.0, REF_SIGMA)
        for seed in (0, 1):
            sub = tmp_path / f"sfft{seed}"
            sub.mkdir()
            diff_f, khw, injected = _run_sfft_chain(sub, seed)
            # Evidence the SFFT backend actually ran (not a silent
            # fallback to another method).
            assert diff_f is not None and Path(diff_f).is_file(), (
                "no difference image from subtract(method='sfft')"
            )
            assert isinstance(khw, (int, np.integer)) and khw >= 5
            assert (sub / "SFFT_Solution.fits").is_file(), (
                "SFFT_Solution.fits missing - the SFFT subprocess did "
                "not run to completion"
            )
            assert (sub / "SFFT_sci.txt").is_file(), "SFFT run log missing"
            diff = np.asarray(fits.getdata(diff_f), dtype=float)
            for x, y, ftrue_ref in injected:
                # The SFFT difference image is in reference flux units
                # (FSCAL_PHOT ~ 1/FLUX_SCALE folds the convolution-side
                # scale); the aperture capture fraction is taken on the
                # broader reference-PSF (CONVD=SCI) it carries.
                rec = _aperture_flux(diff, x, y) / (ftrue_ref * cap)
                assert rec == pytest.approx(1.0, abs=0.15), (
                    f"SFFT recovery {rec:.3f} at ({x},{y}), seed {seed}"
                )
            for x, y in EMPTY_XY:
                ghost = _aperture_flux(diff, x, y)
                assert abs(ghost) < 300.0, (
                    f"SFFT ghost flux {ghost:.1f} at ({x},{y}), "
                    f"seed {seed}"
                )


class TestZogyShiftEndToEnd:
    """End-to-end check of the ZOGY residual-astrometric-shift step.

    The ``ZSHFT_DX``/``ZSHFT_DY`` header cards record the translation the
    chain applied to the cleaned reference before the kernel solve.  A
    template displaced by ``(+dx, +dy)`` needs ``(-dx, -dy)`` applied, so
    the cards must land on minus the injected displacement.  On
    aligned-by-construction pairs the corrected estimator returns
    "already aligned" and the cards stay ~zero - the old estimator's
    0.3-0.7 px spurious corrections on these exact frames are the
    regression being guarded.

    ``zogy_residual_warp`` is disabled here deliberately: it runs
    *before* the astrometric-shift step and, with the >=6 vetted anchors
    this field supplies, legitimately absorbs a uniform translation
    itself (lag RMS 0.72 -> 0.00 px measured on these frames), leaving
    the shift step "already aligned".  The warp is orthogonal machinery;
    disabling it isolates the ZSHFT path under test.
    """

    _OVERRIDES = dict(
        DIFF_TS, zogy_astrometric_shift=True, zogy_residual_warp=False
    )

    def test_aligned_pair_gets_no_spurious_shift(self, tmp_path):
        for seed in range(3):
            sub = tmp_path / f"al{seed}"
            sub.mkdir()
            _run_chain(
                sub,
                seed,
                FRAC_INJ_FLUX,
                statics=STATICS_DENSE,
                inj_xy=FRAC_INJ_XY,
                ts_overrides=self._OVERRIDES,
                ref_shift=(0.0, 0.0),
            )
            hdr = fits.getheader(sub / "diff.fits")
            assert abs(float(hdr["ZSHFT_DX"])) < 0.15, (
                f"seed {seed}: ZSHFT_DX={hdr['ZSHFT_DX']} "
                "on an aligned pair"
            )
            assert abs(float(hdr["ZSHFT_DY"])) < 0.15, (
                f"seed {seed}: ZSHFT_DY={hdr['ZSHFT_DY']} "
                "on an aligned pair"
            )

    def test_misaligned_template_is_corrected(self, tmp_path):
        dx_t, dy_t = 0.6, -0.4
        capture = _gauss_capture_fraction(6.0, REF_SIGMA)
        rec = []
        for seed in range(3):
            sub = tmp_path / f"mis{seed}"
            sub.mkdir()
            diff, injected = _run_chain(
                sub,
                seed,
                FRAC_INJ_FLUX,
                statics=STATICS_DENSE,
                inj_xy=FRAC_INJ_XY,
                ts_overrides=self._OVERRIDES,
                ref_shift=(dx_t, dy_t),
            )
            hdr = fits.getheader(sub / "diff.fits")
            assert float(hdr["ZSHFT_DX"]) == pytest.approx(-dx_t, abs=0.15), (
                f"seed {seed}: ZSHFT_DX={hdr['ZSHFT_DX']} "
                f"vs required {-dx_t}"
            )
            assert float(hdr["ZSHFT_DY"]) == pytest.approx(-dy_t, abs=0.15), (
                f"seed {seed}: ZSHFT_DY={hdr['ZSHFT_DY']} "
                f"vs required {-dy_t}"
            )
            for x, y, ftrue_diff in injected:
                # Same capture-corrected tolerance as the linearity test:
                # the corrected pair must still recover injected flux.
                rec.append(
                    _aperture_flux(diff, x, y)
                    / (ftrue_diff * capture)
                )
        med = float(np.median(rec))
        assert med == pytest.approx(1.0, abs=0.12), (
            f"median recovered/injected {med:.3f} after shift correction"
        )
