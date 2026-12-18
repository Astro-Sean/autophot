"""Measure sensitivity to PSF-star selection on reduced, sky-subtracted FITS.

Run with python -m scripts.validate_sparse_psf FRAME... > trials.csv
Inputs need FWHM (pixels), GAIN (e-/ADU) and SATURATE (ADU). This probes
shape sensitivity at fixed positions, not the end-to-end calibrated error.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sep
from astropy.io import fits
from scipy.spatial import cKDTree

from autophot.photometry.psf import _analytic_psf_stamp, measure_epsf_fwhm_native
from autophot.pipeline.main import _analytic_star_cutouts


def candidates(data, width, saturation, sigma):
    """Select round, isolated high-S/N sources before splitting the field."""
    objects = sep.extract(np.where(np.isfinite(data), data, 0), 5 * sigma)
    x, y = objects["x"], objects["y"]
    xy = np.column_stack((x, y))
    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    edge = np.minimum.reduce([x, y, data.shape[0] - y, data.shape[1] - x])
    size = 2.355 * np.sqrt(objects["a"] * objects["b"])
    keep = (
        (objects["flag"] == 0)
        & (objects["peak"] > 30 * sigma)
        & (objects["peak"] < 0.6 * saturation)
        & (objects["b"] > 0.8 * objects["a"])
        & (size > 0.75 * width)
        & (size < 1.6 * width)
        & (nearest > 7 * width)
        & (edge > 7 * width)
    )
    sources = pd.DataFrame(xy[keep], columns=["x_pix", "y_pix"])
    side = 2 * int(np.ceil(6 * width)) + 1
    stars = _analytic_star_cutouts(data, sources, side)
    return [s for s in stars if np.isfinite(s.data).all()]


def fluxes(star, model, width, gain, sigma):
    """Same pixels and sky for every trial. Return fluxes in ADU."""
    cx, cy = star.cutout_center
    y, x = np.indices(star.data.shape)
    r = np.hypot(x - cx, y - cy) / width
    signal = star.data - np.median(star.data[(r > 4) & (r < 5)])
    aperture = signal[r < 3].sum()
    use = r < 2
    profile = model.evaluate(x[use], y[use], flux=1.0, x_0=cx, y_0=cy)
    d = signal[use]
    weight = 1 / (sigma**2 + np.maximum(d, 0) / gain)
    weighted = np.dot(weight * profile, d) / np.dot(weight * profile, profile)
    sky_limit = np.dot(profile, d) / np.dot(profile, profile)
    return aperture, weighted, sky_limit


def trials(path, seed, repeats, components, sizes):
    image, header = fits.getdata(path, header=True)
    data = np.ascontiguousarray(image, dtype=np.float32)
    width, gain, sat = (float(header[k]) for k in ("FWHM", "GAIN", "SATURATE"))
    # Match the SExtractor default for no-limit headers.
    if sat >= 1e9:
        print(path, "using nominal saturation 60000 ADU", file=sys.stderr)
        sat = 60000.0
    sigma = 1.4826 * float(np.nanmedian(np.abs(data - np.nanmedian(data))))
    if not all(np.isfinite(v) and v > 0 for v in (width, gain, sat, sigma)):
        raise ValueError(f"{path}: invalid scale or noise")
    stars = candidates(data, width, sat, sigma)
    if len(stars) < 12:
        raise ValueError(f"{path}: only {len(stars)} usable stars")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(stars))
    ntest = min(24, len(stars) // 2)
    test, pool = order[:ntest], order[ntest:]
    print(path, len(pool), "training,", ntest, "held out", file=sys.stderr)
    side = stars[0].data.shape[0]
    for trial in range(repeats):
        draw = rng.choice(pool, size=5, replace=False)
        for n in sizes:
            if not n and trial:
                continue
            sample = [stars[i] for i in draw[:n]]
            model, _ = _analytic_psf_stamp(
                width, 1, side, 4.765, stars=sample, gain=gain, max_components=components
            )
            measured = measure_epsf_fwhm_native(model.data, 1)
            if not 0.6 * width <= measured <= 2 * width:
                model, _ = _analytic_psf_stamp(
                    width, 1, side, 4.765, ellipticity=model._autophot_ellipticity
                )
            if not np.isclose(model.data.sum(), 1, rtol=1e-6):
                raise ValueError("Bad PSF normalization")
            for i in test:
                ap, weighted, sky = fluxes(stars[i], model, width, gain, sigma)
                yield dict(
                    frame=path.name, seed=seed, fwhm=width, trial=trial, n=n,
                    requested_components=components, delivered_components=len(model._autophot_components),
                    train=":".join(map(str, draw[:n])), star=i, kind=model._autophot_kind,
                    used=len(model._autophot_star_fits or []), fit_width=measured,
                    aperture=ap, weighted=weighted, sky_limit=sky,
                )


def summarize(rows):
    """Report half the central 68% range across training draws, in percent."""
    for (name, n), group in rows.groupby(["frame", "n"]):
        if not (group[["aperture", "weighted", "sky_limit"]] > 0).all().all():
            raise ValueError(f"{name}: nonpositive or missing flux")
        matrix = group.pivot(index="trial", columns="star", values=["weighted", "aperture", "sky_limit"])
        ratio = matrix.weighted / matrix.aperture
        scale = ratio.median(axis=1)
        # Approximate the bright-to-faint calibration transfer. Each test
        # star is excluded from the scale used to correct its own flux.
        corrected = np.column_stack([
            matrix.sky_limit[i] / ratio.drop(columns=i).median(axis=1)
            for i in ratio.columns
        ])
        common = differential = np.nan
        if len(scale) > 1:
            lo, hi = np.percentile(corrected, [16, 84], axis=0)
            differential = np.median((hi - lo) / (2 * np.median(corrected, axis=0)))
            common = np.diff(np.percentile(scale, [16, 84]))[0] / (2 * scale.median())
        yield dict(
            frame=name, requested=n, offset_pct=100 * (scale.median() - 1),
            common_pct=100 * common, differential_pct=100 * differential,
            canonical=int(group.drop_duplicates("trial").kind.eq("analytic-canonical").sum()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=7919)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--components", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--sizes", type=int, nargs="+", choices=range(6), default=[0, 1, 2, 3, 5])
    args = parser.parse_args()
    rows = [
        row for path in args.frames
        for row in trials(path, args.seed, args.repeats, args.components, args.sizes)
    ]
    results = pd.DataFrame(rows)
    results.to_csv(sys.stdout, index=False)
    pd.DataFrame(summarize(results)).to_csv(sys.stderr, index=False)
