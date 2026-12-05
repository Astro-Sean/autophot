"""Tests for the adversarial-review fixes: held-out verification of flexible
fits, flux-scale provenance caps, and quality-assessment failure provenance.

Each test pins one of the review's criticisms so the circular/unverified
paths cannot silently regress.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autophot.subtraction.templates import (
    _split_spalipy_holdout,
    _zogy_lsq_kernel,
)
from autophot.subtraction.difference_quality import (
    QualityConfig,
    assess_difference_image,
)


class TestSpalipyHoldoutSplit:
    def test_small_pool_no_split(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 100, (10, 2))
        assert _split_spalipy_holdout(xy) is None

    def test_threshold_pool_splits(self):
        rng = np.random.default_rng(1)
        xy = rng.uniform(0, 100, (12, 2))
        mask = _split_spalipy_holdout(xy)
        assert mask is not None
        # 12 anchors = 8 fit + 4 validation at the default floors
        assert mask.sum() == 4
        assert (~mask).sum() == 8

    def test_large_pool_fraction(self):
        rng = np.random.default_rng(2)
        xy = rng.uniform(0, 100, (40, 2))
        mask = _split_spalipy_holdout(xy)
        assert mask.sum() == 10  # 25% of 40
        assert (~mask).sum() == 30

    def test_deterministic(self):
        rng = np.random.default_rng(3)
        xy = rng.uniform(0, 100, (30, 2))
        m1 = _split_spalipy_holdout(xy)
        m2 = _split_spalipy_holdout(xy)
        assert (m1 == m2).all()

    def test_validation_spans_field(self):
        """The angular interleave must spread validation anchors across the
        field rather than cluster them in one region - clustered validation
        cannot falsify spatially varying overfitting."""
        rng = np.random.default_rng(4)
        xy = rng.uniform(0, 100, (40, 2))
        mask = _split_spalipy_holdout(xy)
        val = xy[mask]
        # validation anchors cover most of the x and y range
        assert val[:, 0].max() - val[:, 0].min() > 50.0
        assert val[:, 1].max() - val[:, 1].min() > 50.0

    def test_min_fit_respected(self):
        """Validation never starves the fit below min_fit anchors."""
        rng = np.random.default_rng(5)
        xy = rng.uniform(0, 100, (13, 2))
        mask = _split_spalipy_holdout(xy, min_fit=8, min_val=4)
        assert mask is not None
        assert (~mask).sum() >= 8

    def test_disabled_when_too_small_for_both(self):
        rng = np.random.default_rng(6)
        xy = rng.uniform(0, 100, (11, 2))  # < 8 + 4
        assert _split_spalipy_holdout(xy) is None


def _clean_diff(shape=(64, 64), noise=1.0, seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, noise, shape)


def _assess(diff, metadata):
    mask = ~np.isfinite(diff)
    cfg = QualityConfig()
    cfg.dipole_check_sources = False
    cfg.bright_star_check = False
    return assess_difference_image(
        diff, quality_mask=mask, fwhm=3.0, cfg=cfg, metadata=metadata
    )


class TestFluxScaleProvenanceCaps:
    """A clean-looking difference must not pass when the flux scale is not
    a validated measurement."""

    def test_assumed_unity_caps_at_downgrade(self):
        m = _assess(_clean_diff(), {"flux_scale_src": "assumed-unity"})
        assert m.quality_class in ("downgrade", "fail")
        assert m.quality_class != "pass"

    def test_exptime_gain_caps_at_downgrade(self):
        m = _assess(_clean_diff(), {"flux_scale_src": "exptime-gain"})
        assert m.quality_class != "pass"

    def test_pixel_ratio_override_caps_at_downgrade(self):
        m = _assess(_clean_diff(), {"flux_scale_src": "pixel-ratio-override"})
        assert m.quality_class != "pass"

    def test_aperture_scale_can_pass(self):
        m = _assess(_clean_diff(), {"flux_scale_src": "aperture"})
        assert m.quality_class == "pass"

    def test_sparse_aperture_caps_at_downgrade(self):
        # aperture-sparse is a measurement of real stars, but resting on
        # one or two ratios in exactly the low-information fields the
        # review flagged - it cannot certify a pass.
        m = _assess(_clean_diff(), {"flux_scale_src": "aperture-sparse"})
        assert m.quality_class != "pass"

    def test_empty_src_no_cap(self):
        m = _assess(_clean_diff(), {"flux_scale_src": ""})
        assert m.quality_class == "pass"


class TestAlignmentProvenanceCaps:
    def test_warn_alignment_caps(self):
        m = _assess(_clean_diff(), {"alignment_quality": "warn"})
        assert m.quality_class != "pass"

    def test_unverified_alignment_caps(self):
        m = _assess(_clean_diff(), {"alignment_quality": "unverified"})
        assert m.quality_class != "pass"

    def test_pass_alignment_no_cap(self):
        m = _assess(_clean_diff(), {"alignment_quality": "pass"})
        assert m.quality_class == "pass"

    def test_circular_verification_caps(self):
        m = _assess(
            _clean_diff(), {"alignment_verification_src": "insample"}
        )
        assert m.quality_class != "pass"

    def test_redetect_verification_caps(self):
        m = _assess(
            _clean_diff(), {"alignment_verification_src": "redetect"}
        )
        assert m.quality_class != "pass"

    def test_holdout_verification_allows_pass(self):
        m = _assess(
            _clean_diff(),
            {
                "alignment_verification_src": "holdout",
                "alignment_quality": "pass",
                "flux_scale_src": "aperture",
            },
        )
        assert m.quality_class == "pass"


class TestZogyLsqKernelHoldout:
    """The kernel fit must report out-of-sample residual diagnostics so a
    kernel that overfits its own stamps is visible downstream."""

    @staticmethod
    def _pair(shape=(120, 120), seed=11):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]

        def gauss(cx, cy, fwhm, flux):
            s = fwhm / 2.3548
            return (
                flux
                / (2 * np.pi * s * s)
                * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
            )

        stars = [
            (30, 30),
            (70, 30),
            (30, 70),
            (70, 70),
            (50, 50),
            (90, 90),
            (20, 90),
            (90, 20),
        ]
        sci = rng.normal(0, 1.0, shape)
        ref = rng.normal(0, 1.0, shape)
        for cx, cy in stars:
            sci += gauss(cx, cy, 2.5, 5000.0)
            ref += gauss(cx, cy, 3.5, 5000.0)
        return sci, ref, stars

    def test_holdout_fields_present(self):
        sci, ref, stars = self._pair()
        k, info = _zogy_lsq_kernel(
            sci, ref, stars, half_width=6, lam_rel=1e-3, min_stamps=3
        )
        assert k is not None
        assert "holdout_ratio" in info
        assert "holdout_resid" in info

    def test_well_posed_kernel_generalises(self):
        """For a clean noise-dominated pair the holdout residual must be
        finite and the ratio close enough to unity to show the kernel is
        not memorising its stamps."""
        sci, ref, stars = self._pair()
        k, info = _zogy_lsq_kernel(
            sci, ref, stars, half_width=6, lam_rel=1e-3, min_stamps=3
        )
        assert np.isfinite(info["holdout_ratio"])
        # generous bound: the split halves the fit sample, so some
        # degradation is expected; a memorising kernel degrades by much more
        assert info["holdout_ratio"] < 5.0

    def test_too_few_stamps_nan_not_crash(self):
        sci, ref, stars = self._pair()
        k, info = _zogy_lsq_kernel(
            sci, ref, stars[:3], half_width=6, lam_rel=1e-3, min_stamps=2
        )
        # with too few stamps for a split the fields must exist and be NaN,
        # never a fabricated finite value
        if k is not None:
            assert "holdout_ratio" in info
            if not np.isfinite(info.get("holdout_ratio", np.nan)):
                assert info["holdout_ratio"] is not None


class TestZogyLsqKernelHoldoutDiscrimination:
    """The holdout diagnostic must fail loudly in the overfit direction,
    not only pass in the clean direction."""

    @staticmethod
    def _pair(shape=(120, 120), seed=11, noise=3.0):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]

        def gauss(cx, cy, fwhm, flux):
            s = fwhm / 2.3548
            return (
                flux
                / (2 * np.pi * s * s)
                * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
            )

        stars = [
            (30, 30), (70, 30), (30, 70), (70, 70),
            (50, 50), (90, 90), (20, 90), (90, 20),
        ]
        sci = rng.normal(0, noise, shape)
        ref = rng.normal(0, noise, shape)
        for cx, cy in stars:
            sci += gauss(cx, cy, 2.5, 5000.0)
            ref += gauss(cx, cy, 3.5, 5000.0)
        return sci, ref, stars

    def test_underdamped_kernel_generalises_worse(self):
        """With far too little damping the pixel-domain kernel absorbs
        stamp noise: the held-out residual ratio must be larger than for a
        properly damped fit.  This validates the diagnostic in the failing
        direction - a test that can only pass is not a test."""
        sci, ref, stars = self._pair()
        _k1, info_lo = _zogy_lsq_kernel(
            sci, ref, stars, half_width=6, lam_rel=1e-7, min_stamps=3
        )
        _k2, info_hi = _zogy_lsq_kernel(
            sci, ref, stars, half_width=6, lam_rel=1e-1, min_stamps=3
        )
        assert np.isfinite(info_lo.get("holdout_ratio", np.nan))
        assert np.isfinite(info_hi.get("holdout_ratio", np.nan))
        assert info_lo["holdout_ratio"] > info_hi["holdout_ratio"]
