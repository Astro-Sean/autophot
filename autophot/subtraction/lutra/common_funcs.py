#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vendored from https://github.com/Zackay-Lab/LUTRA (Library/common_funcs.py)
Original authors: Matan Schlanger, Barak Zackay (2026)
arXiv:2607.18054 - License: CC BY 4.0

Minor adaptation: import path changed from `LUTRA.Library.common_funcs`
to relative import `.common_funcs` for packaging inside autophot.
"""

import numpy as np
import scipy
import sys
import warnings
from scipy.special import sinc
from astropy.io import fits
from astropy.wcs import WCS
import sklearn
import sklearn.linear_model
from photutils.detection import find_peaks
from collections.abc import Iterable


def crop_around_center(img, crop_size):
    """
    Crop a numpy 2D array to a certain size around the center of the image.

    Parameters:
    img (numpy.ndarray): Input 2D numpy array.
    crop_size (int): Desired size of the cropped image.

    Returns:
        numpy.ndarray: Cropped image.
    """
    height, width = img.shape[:2]
    start_y = height // 2 - crop_size[0] // 2
    start_x = width // 2 - crop_size[1] // 2
    return img[start_y:start_y + crop_size[0], start_x:start_x + crop_size[1]]


def resize_image(img, new_shape):
    """
    Resize a 2D NumPy array by either padding or cropping along each dimension.

    Parameters:
        arr (np.ndarray): Input 2D NumPy array.
        new_shape (tuple): Desired new shape as a tuple (rows, columns).

    Returns:
        np.ndarray: Resized 2D NumPy array.
    """

    new_image = img.copy()
    rows, cols = new_image.shape
    new_rows, new_cols = new_shape

    # Pad or crop rows
    if rows < new_rows:
        new_image = np.pad(new_image, ((0, new_rows - rows), (0, 0)), mode='constant')
    elif rows > new_rows:
        new_image = new_image[:new_rows, :]

    # Pad or crop columns
    if cols < new_cols:
        new_image = np.pad(new_image, ((0, 0), (0, new_cols - cols)), mode='constant')
    elif cols > new_cols:
        new_image = new_image[:, :new_cols]

    return new_image


def periodic_corr(x, y, normalize=False):
    """Periodic correlation, implemented using the FFT.

    """
    h, w = max(x.shape[0], y.shape[0]), max(x.shape[1], y.shape[1])
    x_padded = np.zeros((h, w), dtype=x.dtype)
    x_padded[:x.shape[0], :x.shape[1]] = x
    y_padded = np.zeros((h, w), dtype=y.dtype)
    y_padded[:y.shape[0], :y.shape[1]] = y

    xdft = np.fft.fft2(x_padded)
    ydft = np.fft.fft2(y_padded, s=xdft.shape)
    shifted_corr = np.fft.ifft2(xdft * ydft.conj()).real

    # Shifting so the peak is in the middle
    shift_pix = tuple([int(q / 2) for q in y.shape])
    corr = np.roll(shifted_corr, shift_pix, axis=(0, 1))
    if normalize:
        corr /= (np.std(x) * np.std(y) * np.prod(corr.shape))
    return corr


def correlation_without_shift(signal, kernel):
    """Cross-correlate signal with kernel such that the output is spatially aligned with signal (no shift).

    Pads the signal, performs scipy.signal.correlate in 'valid' mode, then crops out the
    shift introduced by the convolution so the result matches signal's shape and origin.

    Args:
        signal (np.ndarray): 2D input array.
        kernel (np.ndarray): 2D correlation kernel.

    Returns:
        np.ndarray: Cross-correlation result, same shape as signal.
    """
    # Calculate padding sizes based on kernel size
    pad_size = [(k // 2) for k in kernel.shape]

    # Pad the signal with zeros
    padded_signal = np.pad(signal, pad_size, mode='constant')

    # Perform cross-correlation using scipy.signal.correlate
    correlated_result = scipy.signal.correlate(padded_signal, kernel, mode='valid')

    # Calculate the shift introduced by convolution
    shift = np.array(correlated_result.shape) - np.array(signal.shape)

    # Correct for the shift by cropping the result
    corrected_result = correlated_result[
                       shift[0] // 2: correlated_result.shape[0] - (shift[0] - shift[0] // 2),
                       shift[1] // 2: correlated_result.shape[1] - (shift[1] - shift[1] // 2)
                       ]

    return corrected_result


def shift_and_downsample(high_res_image, downsample=1, delta=(0, 0), padding=(0, 0), imag_eps=1e-12, verbose=True):
    """Apply a sub-pixel shift to an image in the Fourier domain, then downsample by integer striding.

    The shift is applied as a phase ramp in the FFT, enabling sub-pixel precision. After
    applying the phase ramp the image is reconstructed and every `downsample`-th pixel is kept.

    Args:
        high_res_image (np.ndarray): 2D high-resolution input image.
        downsample (int or tuple): Integer downsampling factor along each axis.
        delta (tuple): Sub-pixel shift (delta_y, delta_x) in HR pixels.
        padding (tuple): Zero-padding (pad_y, pad_x) added to each side before shifting.
        imag_eps (float): Not currently used; reserved for imaginary-part checks.
        verbose (bool): Not currently used.

    Returns:
        np.ndarray: Complex-valued downsampled image (take .real for the physical result).
    """
    if not isinstance(delta, Iterable):
        delta = (delta, delta)
    if not isinstance(downsample, Iterable):
        downsample = (downsample, downsample)

    padded_size = tuple([high_res_image.shape[j] + 2 * padding[j] for j in range(2)])
    padded_image = np.zeros(padded_size)
    padded_image[padding[0]:padded_image.shape[0] - padding[0],
    padding[1]:padded_image.shape[1] - padding[1]] = high_res_image

    high_res_fft = np.fft.fft2(padded_image)
    m, n = padded_size

    u_axis, v_axis = np.fft.fftfreq(n, d=1), np.fft.fftfreq(m, d=1)
    freq_U, freq_V = np.meshgrid(u_axis, v_axis, indexing='xy')

    phased_high_res_fft = high_res_fft * np.exp(-2 * np.pi * 1j * (delta[0] * freq_V + delta[1] * freq_U))
    shifted_image = np.fft.ifft2(phased_high_res_fft)
    trunc_image = shifted_image[padding[0]:shifted_image.shape[0] - padding[0],
                  padding[1]:shifted_image.shape[1] - padding[1]]
    downsampled_image = trunc_image[::downsample[0], ::downsample[1]]
    return downsampled_image


def _prepare_rng(rng_arg):
    """Return a numpy random Generator, accepting either an existing Generator or an integer seed."""
    res = rng_arg if isinstance(rng_arg, np.random.Generator) else np.random.default_rng(rng_arg)
    return res


def memory_footprint(variable, seen=None, units=1e6):
    """
    Calculate the memory footprint of a variable and its contents in bytes.
    Handles iterables such as lists and avoids counting the same object twice.
    """
    if seen is None:
        seen = set()
    size = sys.getsizeof(variable)
    if id(variable) in seen:
        return 0
    seen.add(id(variable))
    if isinstance(variable, str) or not hasattr(variable, '__iter__'):
        return size
    if isinstance(variable, dict):
        items = variable.items()
    else:
        items = enumerate(variable)
    for key, value in items:
        size += memory_footprint(key, seen)
        size += memory_footprint(value, seen)
    return size / units


def measure_psf_width(psf):
    """Fit a 2D Gaussian to a PSF array and return its (sigma_y, sigma_x) widths in pixels.

    Args:
        psf (np.ndarray): 2D PSF image (positive, centred).

    Returns:
        tuple[float, float]: Fitted Gaussian sigma along y and x axes, in pixels.
    """
    X, Y = np.meshgrid(range(psf.shape[1]), range(psf.shape[0]))
    dx, dy = np.mean(np.diff(X, axis=1)), np.mean(np.diff(Y, axis=0))

    def gaussian(xy_tuple, sigma_y, sigma_x, mu_y, mu_x):
        x, y = xy_tuple
        gauss = dx * dy / (2 * np.pi * np.abs(sigma_x) * np.abs(sigma_y)) * np.exp(
            -0.5 * ((y - mu_y) ** 2 / sigma_y ** 2 + (x - mu_x) ** 2 / sigma_x ** 2))
        return gauss

    xy_array = np.stack([Y.flatten(), X.flatten()])
    bounds = ([0, 0, -np.inf, -np.inf], [np.inf] * 4)
    parameters, _ = scipy.optimize.curve_fit(gaussian, xy_array, psf.flatten(), bounds=bounds)
    return parameters[0], parameters[1]


def sinc_interpolation(X, Y, Xp, Yp, Fp):
    """
    Performs Whittaker-Shannon Interpolation (sinc interpolation) of an image.
    Evaluates each column separately to avoid high memory overhead
    Args:
        X (2D np.array): X values of the points on which the function will be interpolated.
        Y (2D np.array): Y values of the points on which the function will be interpolated. Shape should match X
        Xp (2D np.array): X values of the points on which the function was measured.
        Yp (2D np.array): Y values of the points on which the function was measured. Shape should match Xp
        Fp (2D np.array): Measurements of the function. Shape should match Xp.

    Raises:
        ValueError: Raised if there's a shape mismatch

    Returns:
        res (2D np.array): WS interpolation of the function. Shape is the same as X and Y

    """
    if X.shape != Y.shape:
        raise ValueError("X and Y must have the same shape")
    if (Xp.shape != Yp.shape) or (Yp.shape != Fp.shape):
        raise ValueError("Xp, Yp and Fp must have the same shape")
    dxp = np.mean(np.diff(Xp, axis=1))
    dyp = np.mean(np.diff(Yp, axis=0))

    X_norm, Y_norm = X / dxp, Y / dyp
    Xp_norm, Yp_norm = Xp / dxp, Yp / dyp
    res = np.zeros(shape=X.shape, dtype=Fp.dtype)

    for curr_x_ind in range(Y.shape[1]):
        # Works on each column of the final result separately, as otherwise memory starts to get crazy
        # Dimensions are (row, original_col, original_row), and the interpolation sum is over the original rows and cols dims
        exp_Yp_norm = np.expand_dims(Yp_norm, axis=0).repeat(Y.shape[0], axis=0)
        exp_Xp_norm = np.expand_dims(Xp_norm, axis=0).repeat(Y.shape[0], axis=0)
        exp_Fp = np.expand_dims(Fp, axis=0).repeat(Y.shape[0], axis=0)
        exp_Y_norm = np.expand_dims(Y_norm[:, curr_x_ind], axis=(1, 2)).repeat(Yp.shape[0], axis=1) \
            .repeat(Yp.shape[1], axis=2)
        exp_X_norm = np.expand_dims(X_norm[:, curr_x_ind], axis=(1, 2)).repeat(Yp.shape[0], axis=1) \
            .repeat(Yp.shape[1], axis=2)

        Y_locs = exp_Y_norm - exp_Yp_norm
        X_locs = exp_X_norm - exp_Xp_norm

        elements = exp_Fp * sinc(X_locs) * sinc(Y_locs)
        res[:, curr_x_ind] = np.sum(elements, axis=(1, 2))
    return res


def sinc_upsample(image, upsampling_factor):
    """Upsample a 2D image by integer factor using Whittaker-Shannon (sinc) interpolation.

    Args:
        image (np.ndarray): 2D input image.
        upsampling_factor (int): Integer factor by which to increase each spatial dimension.

    Returns:
        np.ndarray: Upsampled image of shape (H * factor, W * factor).
    """
    xp, yp = np.linspace(0, 1, image.shape[1]), np.linspace(0, 1, image.shape[0])
    Xp, Yp = np.meshgrid(xp, yp)
    x, y = np.linspace(0, 1, image.shape[1] * upsampling_factor), np.linspace(0, 1, image.shape[0] * upsampling_factor)
    X, Y = np.meshgrid(x, y)
    return sinc_interpolation(X, Y, Xp, Yp, image)


def get_image_from_fits(file_path):
    """Read the first image extension from a FITS file and return image data, WCS, and header.

    Args:
        file_path (str or file-like): Path to the FITS file (or an open BytesIO buffer).

    Returns:
        tuple[np.ndarray, astropy.wcs.WCS, astropy.io.fits.Header]:
            (image_data, wcs, header). image_data is a copy of the first non-None HDU data.
    """
    # Get the first image data from the HDU list
    with fits.open(file_path) as hdulist:
        # Get the first image data from the HDU list
        image_data = None
        for hdu in hdulist:
            if hdu.data is not None:
                image_data = hdu.data.copy()  # Use copy() instead of deepcopy()
                break

        # Extract WCS information
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_wcs = WCS(hdulist[0].header)

        # Extract the header
        header = hdulist[0].header.copy()  # Ensure header is copied
        return image_data, image_wcs, header


def calculate_distance(point1y, point1x, point2y, point2x):
    """Return the Euclidean distance between two 2D points (or arrays of points).

    Args:
        point1y, point1x: y and x coordinates of the first point (scalars or arrays).
        point2y, point2x: y and x coordinates of the second point (scalars or arrays).

    Returns:
        float or np.ndarray: Euclidean distance(s).
    """
    return np.sqrt((point2x - point1x) ** 2 + (point2y - point1y) ** 2)


def find_matching_points(measures, GT, radius):
    """Match detected points to ground-truth points within a pixel radius.

    Each measured point is matched to the nearest unmatched GT point within `radius`
    pixels. Unmatched measured points are false positives; unmatched GT points are misses.

    Args:
        measures (list of tuple): Detected (y, x) locations.
        GT (list of tuple): Ground-truth (y, x) locations.
        radius (float): Maximum pixel distance for a detection to count as a match.

    Returns:
        tuple: (matched_points, false_positive_points, missed_points)
    """
    matched_points = []
    false_positive_points = []
    missed_points = []
    matched_GT_points = []
    gt_points_y, gt_points_x = np.array([p[0] for p in GT]), np.array([p[1] for p in GT])
    for measure_point in measures:
        measure_point_has_match = False
        dist_vector = calculate_distance(measure_point[0], measure_point[1], gt_points_y, gt_points_x)
        if np.min(dist_vector) <= radius:
            for gt_point_ind in dist_vector.argsort():
                if dist_vector[gt_point_ind] > radius and GT[gt_point_ind] not in matched_GT_points:
                    matched_points.append(measure_point)
                    matched_GT_points.append(GT[np.argmin(dist_vector)])
                    measure_point_has_match = True
                    break  # Matched, no need to check other GT points
        if not measure_point_has_match:
            false_positive_points.append(measure_point)

    for GT_point in GT:
        if GT_point not in matched_GT_points:
            missed_points.append(GT_point)

    return matched_points, false_positive_points, missed_points


def compare_peaks_amp_by_window(y_peaks_gt, x_peaks_gt, img1, img2, window_size=5, debug_mode=False):
    """Compare peak amplitudes between two images at ground-truth peak locations.

    For each GT peak, extracts a (2*window_size x 2*window_size) patch from both images
    and records the patch maximum as the amplitude.

    Args:
        y_peaks_gt (array-like): Y pixel coordinates of GT peaks.
        x_peaks_gt (array-like): X pixel coordinates of GT peaks.
        img1 (np.ndarray): First image (typically the reference / ground truth).
        img2 (np.ndarray): Second image (typically the comparison).
        window_size (int): Half-width of the extraction patch in pixels.
        debug_mode (bool): If True, plot patches where img2 amplitude exceeds img1.

    Returns:
        tuple[list, list]: (peaks_amp1, peaks_amp2) - amplitude lists for each image.
    """
    peaks_amp1 = []
    peaks_amp2 = []

    debug_count = 0
    for x, y in zip(x_peaks_gt, y_peaks_gt):

        window_img1 = img1[y - window_size:y + window_size, x - window_size:x + window_size]
        if window_img1.shape != (window_size * 2, window_size * 2):
            continue
        peaks_amp1.append(np.max(window_img1))
        window_img2 = img2[y - window_size:y + window_size, x - window_size:x + window_size]
        peaks_amp2.append(np.max(window_img2))
        if debug_mode and np.max(window_img2) > np.max(window_img1) and debug_count < 10:
            debug_count += 1
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2)
            ax1.imshow(window_img1)
            ax1.set_title("img1")
            ax2.imshow(window_img2)
            ax2.set_title("img2")
            fig.show()
            plt.pause(1.0)
            plt.close(fig)
    return peaks_amp1, peaks_amp2


def get_image_peaks_loc(img, threshold=5, box_size=5):
    """Find local peak pixel locations in an image using photutils.find_peaks.

    Args:
        img (np.ndarray): 2D image array.
        threshold (float): Minimum peak value to report.
        box_size (int): Size of the local box used to identify local maxima.

    Returns:
        tuple[np.ndarray, np.ndarray]: (y_peaks, x_peaks) integer pixel coordinates.
    """
    peaks_table = find_peaks(img, threshold=threshold, box_size=box_size)
    y_peaks, x_peaks = peaks_table['y_peak'], peaks_table['x_peak']
    return y_peaks, x_peaks
