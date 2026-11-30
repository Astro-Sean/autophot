#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vendored from https://github.com/Zackay-Lab/LUTRA (Library/undersampled_summary.py)
Original authors: Matan Schlanger, Barak Zackay (2026)
arXiv:2607.18054 - License: CC BY 4.0

Minor adaptation: import path changed from `common_funcs` /
`LUTRA.Library.common_funcs` to relative import `.common_funcs` for
packaging inside autophot.
"""
import numpy as np
import scipy
import warnings
from collections.abc import Iterable

from .common_funcs import periodic_corr, _prepare_rng, resize_image


def stable_sum_inv(A, B, threshold=1e7):
    """
    Calculate the sum inverse of two matrices A and B, in a more stable method.

    Args:
    A: np.array with shape (..., M, N)
    B: np.array with shape (..., M, N)
    threshold: float, singular values below this value are considered zero

    Returns:
    np.array with shape (..., N, M)
    """

    # Apply singular value decomposition to the sum of A and B
    U, S, Vh = np.linalg.svd(A + B)

    # Calculate the reciprocal of the singular values
    # Any infinite or very large values are set to zero to improve stability
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S_inv = 1 / S
        S_inv[~np.isfinite(S_inv) | (S_inv > threshold)] = 0

    # Construct an identity matrix with two extra, degenerate dimensions
    big_eye = np.eye(*A.shape[-2:])[None, None, ...]

    # Repeat the identity matrix to have the same dimensions as A
    big_eye_expanded = np.repeat(np.repeat(big_eye, A.shape[0], axis=0), A.shape[1], axis=1)

    # Construct a block-diagonal matrix from the diagonal matrix S_inv
    # The resulting matrix has the same dimensions as A
    S_inv_full = np.einsum('uvjk,uvj->uvjk', big_eye_expanded, S_inv, optimize=True)

    # Calculate the matrix product of the inverses of U, S_inv_full, and Vh
    Vhinv = np.transpose(np.conj(Vh), axes=[0, 1, 3, 2])  # Since U, Vh is unitary, Vhinv = Vh.T.conj()
    Uinv = np.transpose(np.conj(U), axes=[0, 1, 3, 2])
    sum_inv = Vhinv @ S_inv_full @ Uinv

    # Return the sum inverse
    return sum_inv


class undersampled_summary_image:
    """
    Class for calculating the undersampled summary image of a given image.
        Args:
    lr_size (tuple): The size of the low-resolution images in pixels (height, width).
    downsample (int): The downsampling factor applied to the low-resolution images.
    padding_size (int or tuple, optional): The size of padding to be applied to each side of the images.
        Can be an integer for symmetric padding or a tuple (padding_height, padding_width) for asymmetric padding.
        Defaults to 0.
    rng (Generator, optional): A NumPy random number generator. Defaults to None.

    Attributes:
    gtsm (ndarray): A 3D array representing the dot product of the input images and the PSF.
    gtsg (ndarray): A 4D array representing the dot product of the PSF with itself.
    nImages (int): The number of images in the summary.
    psf_squared_like (ndarray): A 3D array representing the squared absolute value of the PSF in the Fourier domain.
    squared_transparency (float): The sum of squared transparency values.

    Methods:
    add_images_to_summary(images, PSF, noise_sigma_vec, shifts=None, shifts_lr=False, centered_psf=True, PSF_eps=0):
        Adds new images to the summary.

    get_hypothesis_likelihood(hr_sky, imag_eps=1e-12):
        Calculates the log-likelihood of a hypothesis given the summary statistics.

    get_hypothesis_mapping(hr_sky=None, add_term2=False, correlate_method="const", is_trunc=True, normalization="none"):
        Calculates the mapping between the unscrambled message and the high-resolution sky.

    find_transients(new_images, PSF, shifts, noise_sigma_vec, centered_psf=True, PSF_eps=0, shifts_lr=False, enforce_real_result=True, is_trunc=True):
        Finds transient sources in the images.

    calculate_precision_astrometry(basic_template=None, initial_position_corner=None, initial_guess=np.array([0, 0])):
        Calculates precision astrometry.

    get_psf_like(centered=True):
        Returns the point spread function (PSF) image of the summary.
    """
    def __init__(self, lr_size, downsample, padding_size=0, rng=None):
        """
        Initialize an instance of the `undersampled_summary_image` class.

        Args:
            lr_size (tuple): Tuple specifying the size of the low-resolution images (height, width).
            downsample (int): Downsampling factor for the low-resolution images.
            padding_size (int or tuple, optional): Padding size for images. Can be an int or a tuple specifying
                padding sizes for the top/bottom and left/right sides. Defaults to 0.
            rng (np.random.Generator or int, optional): NumPy random number generator. Defaults to None.

        Returns:
            None
        """

        if isinstance(padding_size, int):
            padding_size_edges = (padding_size, padding_size)
            padding_size = (padding_size_edges, padding_size_edges)
        if isinstance(padding_size, Iterable):
            padding_size_y, padding_size_x = padding_size
            padding_size_y = padding_size_y if isinstance(padding_size_y, Iterable) else (
            padding_size_y, padding_size_y)
            padding_size_x = padding_size_x if isinstance(padding_size_x, Iterable) else (
            padding_size_x, padding_size_x)
            padding_size = (padding_size_y, padding_size_x)
        self._original_lr_size = lr_size
        self._original_hr_size = tuple([q * downsample for q in self._original_lr_size])

        self._lr_size = tuple([lr_size[i] + np.sum(padding_size[i]) for i in range(2)])
        self._downsample = downsample
        self._hr_size = tuple([q * downsample for q in self._lr_size])

        self._padding_size = padding_size
        l_max = downsample ** 2
        self._l_max = l_max
        self.gtsg = np.zeros(shape=(*self._lr_size, l_max, l_max), dtype=np.complex128)
        self.gtsm = np.zeros(
            shape=(
                *self._lr_size,
                l_max,
            ),
            dtype=np.complex128,
        )
        self.psf_squared_like = np.zeros(
            shape=(
                *self._lr_size,
                l_max,
            ),
            dtype=np.complex128,
        )
        self.const = 0
        self.nImages = 0
        self.squared_transperancy = 0
        freq_v_high_res, freq_u_high_res = (
            np.fft.fftfreq(self._hr_size[0], d=1),
            np.fft.fftfreq(self._hr_size[1], d=1),
        )
        self._U_hr, self._V_hr = np.meshgrid(freq_u_high_res, freq_v_high_res, indexing="xy")

        l_u_mat, l_v_mat = np.meshgrid(np.arange(self._downsample), np.arange(self._downsample), indexing="xy")
        self._l_u, self._l_v = l_u_mat.reshape(-1), l_v_mat.reshape(-1)

        self._scrambled_U, self._scrambled_V = self._scramble_vector(self._U_hr), self._scramble_vector(self._V_hr)

        self._rng = _prepare_rng(rng)


    def _pad_image(self, img: np.ndarray, is_hr: bool = True) -> np.ndarray:
        """Pads an image to the desired size.

        Args:
          img: The input image to pad.
          is_hr: A boolean indicating whether the image is a high-resolution image.
            If True, the image will be padded to the size specified in self._hr_size.
            If False, the image will be padded to the size specified in self._lr_size.

        Returns:
          The padded image.
        """
        if (is_hr and np.any(img.shape != self._original_hr_size))\
                or ((not is_hr) and np.any(img.shape != self._original_lr_size)):
            warnings.warn("Padding image thats not in original size is extremely dangerous")
        eff_downsample = self._downsample if is_hr else 1
        out_size = self._hr_size if is_hr else self._lr_size
        padded_img = np.zeros(out_size, dtype=img.dtype)
        unpadded_slices = [
            slice(eff_downsample * q[0], out_size[i] - eff_downsample * q[1]) for i, q in enumerate(self._padding_size)
        ]
        padded_img[unpadded_slices[0], unpadded_slices[1]] = img.copy()
        return padded_img

    def _trunc_image(self, padded_img: np.ndarray, is_hr: bool = True) -> np.ndarray:
        """Truncates a padded image to its original size.

        Args:
          padded_img: The padded image to truncate.
          is_hr: A boolean indicating whether the image is a high-resolution image.
            This parameter is not used in this function, but is included for consistency with the _pad_image function.

        Returns:
          The truncated image.
        """
        eff_downsample = self._downsample if is_hr else 1
        unpadded_slices = [
            slice(eff_downsample * q[0], self._hr_size[i] - eff_downsample * q[1]) for i, q in
            enumerate(self._padding_size)
        ]
        trunc_image = padded_img[unpadded_slices[0], unpadded_slices[1]].copy()
        return trunc_image

    def _row_and_l_to_ind(self, curr_row, curr_col, l_ind):
        """Convert a (LR frequency pixel, aliasing index l) pair to the corresponding HR frequency index.

        Args:
            curr_row (int): Row index in the LR frequency grid.
            curr_col (int): Column index in the LR frequency grid.
            l_ind (int): Aliasing index (0 <= l_ind < l_max).

        Returns:
            tuple[int, int]: (row_idx, col_idx) in the HR frequency array.
        """
        curr_freq_row_ind = int(curr_row + self._l_v[l_ind] * self._lr_size[0])
        curr_freq_col_ind = int(curr_col + self._l_u[l_ind] * self._lr_size[1])
        return curr_freq_row_ind, curr_freq_col_ind

    def _scramble_vector(self, v):
        """
        Transform a 2D image in high resolution into low-resolution with extra alias dimesion

        Args:
            v (np.ndarray): 2D Image of HR size.

        Returns:
            res (np.ndarray): 3D array of size (lr_h, lr_w, l_max).
        """
        if v.shape != self._hr_size:
            raise ValueError("Wrong dimensions of v")
        res = np.zeros(shape=(*self._lr_size, self._l_max), dtype=np.complex128)
        for l_ind in range(self._l_max):
            res[:, :, l_ind] = v[
                               self._l_v[l_ind] * self._lr_size[0]: (self._l_v[l_ind] + 1) * self._lr_size[0],
                               self._l_u[l_ind] * self._lr_size[1]: (self._l_u[l_ind] + 1) * self._lr_size[1],
                               ]
        return res

    def _unscramble_vector(self, v):
        """
        Transform a low-resolution with extra alias dimesion into 2D image in high resolution

        Args:
            v (np.ndarray): 3D array of size (lr_h, lr_w, l_max).

        Returns:
            res (np.ndarray): 2D Image of HR size.
        """
        if v.shape != (*self._lr_size, self._l_max):
            raise ValueError("Wrong dimensions of v")
        res = np.zeros(shape=self._hr_size, dtype=np.complex128)
        for l_ind in range(self._l_max):
            res[
            self._l_v[l_ind] * self._lr_size[0]: (self._l_v[l_ind] + 1) * self._lr_size[0],
            self._l_u[l_ind] * self._lr_size[1]: (self._l_u[l_ind] + 1) * self._lr_size[1],
            ] = v[:, :, l_ind]
        return res

    def _get_G_matrix(self, images, PSF, noise_sigma_vec, shifts_hr):
        """Build the per-frequency forward operator G and related quantities needed for Fisher accumulation.

        G encodes the combined effect of the PSF, the sub-pixel shift phase ramp, and the
        aliasing structure that maps HR Fourier coefficients into LR pixel measurements.

        Args:
            images (np.ndarray): Stacked LR images, shape (nImages, lr_h, lr_w).
            PSF (np.ndarray): Stacked HR PSF arrays, shape (nImages, hr_h, hr_w).
            noise_sigma_vec (array-like): Per-image noise standard deviations.
            shifts_hr (list of tuple): Sub-pixel shifts in HR pixels for each image.

        Returns:
            tuple:
                G_mat (np.ndarray): Forward operator, shape (lr_h, lr_w, nImages, l_max).
                images_fft (np.ndarray): FFT of the LR images.
                sigma_inv (np.ndarray): Inverse noise covariance matrix (diagonal).
                psf_fft (np.ndarray): Scrambled PSF FFT, shape (lr_h, lr_w, nImages, l_max).
        """
        nImages = 1 if images.ndim == 2 else images.shape[0]

        images_fft = np.fft.fft2(images, axes=(-2, -1))
        psf_fft = np.fft.fft2(PSF, axes=(-2, -1), s=self._hr_size)

        shifts_y_hr, shifts_x_hr = np.array([x[0] for x in shifts_hr]), np.array([x[1] for x in shifts_hr])

        # Prod because of the fourier transform of the noise. No factor 0.5 since both real and img have sqrt(0.5), so sum**2 is 1
        sigma_mat = np.diag(noise_sigma_vec ** 2 * np.prod(self._lr_size))
        sigma_inv = np.linalg.inv(sigma_mat)
        phases_arg = (-2* np.pi* 1j* (
                        np.einsum("j,vul->vujl", shifts_x_hr, self._scrambled_U, optimize=True)
                        + np.einsum("j,vul->vujl", shifts_y_hr, self._scrambled_V, optimize=True)
                )
        )
        psf_fft = np.stack([self._scramble_vector(psf_fft[j, :, :]) for j in range(nImages)], axis=2)
        G_mat = (psf_fft * np.exp(phases_arg)) / self._l_max
        return G_mat, images_fft, sigma_inv, psf_fft,

    def _summarize_images(
            self, images, PSF, noise_sigma_vec, shifts):
        """
        Compute summary statistics for images using the provided point spread function (PSF) and noise parameters.

        Args:
            images (ndarray or list[ndarray]): Input images. If a list is given, the images are stacked along the first axis.
            PSF (ndarray or list[ndarray]): Point spread function(s) to use for image convolution. If a list is given, the PSFs are stacked along the first axis.
            noise_sigma_vec (ndarray or list[float]): Vector of noise standard deviations for each image.
            shifts (ndarray or list[tuple[int, int]], optional): A list of tuples specifying the subpixel shifts between the images and some refernce. If not provided, it is set to [(0,0)] for all images.

        Returns:
            tuple:
                gtsm (ndarray): A 3D array of the dot product of the input images and PSF.
                gtsg (ndarray): A 4D array of the dot product of PSF with itself.
                nImages (int): The number of images in the input.
        """
        G_mat, images_fft, sigma_inv, psf_fft = self._get_G_matrix(images=images, PSF=PSF, shifts_hr=shifts,
                                                                   noise_sigma_vec=noise_sigma_vec,)

        gtsm = np.einsum("vujl,ji,ivu->vul", np.conj(G_mat), sigma_inv, images_fft, optimize=True)
        gtsg = np.einsum("vujl,ji,vuik->vulk", np.conj(G_mat), sigma_inv, G_mat, optimize=True)
        noise_sigma_vec = np.array(noise_sigma_vec)
        psf_squared_like = np.einsum("vujl, j->vul", np.abs(psf_fft) ** 2, 1 / (noise_sigma_vec) ** 2)
        transperancy_squared = np.sum(1 / (noise_sigma_vec) ** 2)
        nImages = images_fft.shape[0]
        return gtsm, gtsg, nImages, psf_squared_like, transperancy_squared

    def _prepare_images(self, images):
        """Validate, stack, and zero-pad input images to the padded LR size.

        Args:
            images (list[np.ndarray] or np.ndarray): 2D images or a 3D (nImages, H, W) array.

        Returns:
            np.ndarray: Stacked, padded images of shape (nImages, lr_h_padded, lr_w_padded).
        """
        if isinstance(images, list):
            fixed_images = []
            for i, image in enumerate(images):
                if image.ndim!=2:
                    raise ValueError("Illegal number of dimension in images")
                if np.any(image.shape!=self._original_lr_size):
                    warnings.warn("Image shape in index %d is not equal to lr_size. Image will be resized."%i)
                    fixed_images.append(resize_image(image, self._original_lr_size))
                else:
                    fixed_images.append(image.copy())
            images = np.stack(fixed_images)
        if not images.ndim in [2, 3]:
            raise ValueError("Illegal number of dimension in images")
        if images.ndim == 2:
            images = np.expand_dims(images, axis=0)
        if np.any(np.isnan(images)):
            raise ValueError("Images contain NaN values")
        nImages = images.shape[0]
        padded_images = np.zeros((nImages, *self._lr_size))
        for i in range(nImages):
            # slices = [slice(s, self._lr_size[i] - s) for i, s in enumerate(self._padding_size)]
            # padded_images[i, slices[0], slices[1]] = images[i, ...]
            padded_images[i, ...] = self._pad_image(images[i, ...], is_hr=False)
        return padded_images

    def _prepare_psf(self, PSF, nImages, centered_psf, PSF_eps, PSF_interpolation):
        """Validate, replicate, pad, optionally interpolate, and roll PSF templates to HR size.

        If centered_psf is True the kernel is rolled so that the PSF peak is at pixel (0, 0),
        matching the FFT convention expected by the algorithm. PSF_eps adds a tiny white-noise
        floor to guard against exact-zero entries breaking the SVD inversion.

        Args:
            PSF (np.ndarray or list): PSF array(s); 2D (shared) or 3D/list (per-image).
            nImages (int): Expected number of images.
            centered_psf (bool): If True, centre of PSF is at array centre; will be rolled to (0,0).
            PSF_eps (float): Std of additive white noise added to each PSF for regularisation.
            PSF_interpolation (bool or int): If truthy, use spline zoom (order=value or 3) to
                up-sample LR PSFs to HR size before further processing.

        Returns:
            np.ndarray: Stacked, ready-to-use PSF array of shape (nImages, hr_h, hr_w).
        """
        if isinstance(PSF, np.ndarray):
            if PSF.ndim == 2:
                PSF = np.stack([PSF] * nImages)
            elif PSF.ndim == 3:
                PSF = [PSF[i, :, :] for i in range(nImages)]
            else:
                raise ValueError("Illegal number of dimension in PSF")
        elif isinstance(PSF, Iterable):
            for p in PSF:
                if p.ndim != 2:
                    raise ValueError("Illegal number of dimension in PSF")
        # Now PSF is a list of 2D arrays
        copied_psf = [p.copy() for p in PSF]
        if PSF_interpolation:
            spline_order = PSF_interpolation if isinstance(PSF_interpolation, int) else 3
            copied_psf = [scipy.ndimage.zoom(p, self._downsample, order=spline_order) for p in copied_psf]
        for j in range(nImages):
            if copied_psf[j].shape != self._hr_size:
                if not centered_psf:
                    raise ValueError("When using a non-centered PSF, the PSF must be the same size as the image in high resolution.") #TODO: add support for non-centered PSF
                psf_pad_size = [
                    (
                        int(np.floor((self._hr_size[i] - copied_psf[j].shape[i]) / 2)),
                        int(np.ceil((self._hr_size[i] - copied_psf[j].shape[i]) / 2)),
                    )
                    for i in range(2)
                ]
                copied_psf[j] = np.pad(copied_psf[j], psf_pad_size, mode="constant", constant_values=0)
        if isinstance(copied_psf, list):
            copied_psf = np.stack(copied_psf)
        if np.any(np.isnan(copied_psf)):
            raise ValueError("PSF contain NaN values")
        if centered_psf:
            shift_size = tuple([0] + [int(-q / 2) + 1 - q % 2 for q in copied_psf.shape[1:]])
            copied_psf = np.roll(copied_psf, shift=shift_size, axis=(0, 1, 2))
        copied_psf = copied_psf + PSF_eps * self._rng.normal(size=copied_psf.shape)
        return copied_psf

    def _prepare_shifts(self, shifts, nImages, shifts_lr):
        """Validate and optionally convert LR-pixel shifts to HR-pixel shifts.

        Args:
            shifts (list of tuple or None): (delta_y, delta_x) per image. None defaults to all zeros.
            nImages (int): Expected number of images.
            shifts_lr (bool): If True, input shifts are in LR pixels and will be scaled by downsample.

        Returns:
            list of tuple: Validated shifts in HR pixels, length nImages.
        """
        if shifts is None:
            warnings.warn("No shifts were given. Assuming all shifts are zero.")
            shifts = [(0, 0)] * nImages
        if len(shifts) != nImages:
            raise ValueError("Number of shifts is different than number of images")
        for s in shifts:
            if len(s) != 2 or not isinstance(s, Iterable):
                raise ValueError("Shifts must be a list of Iterables of length 2")
        if shifts_lr:
            shifts = [(shift[0] * self._downsample, shift[1] * self._downsample) for shift in shifts]
        return shifts

    def _prepare_noise_sigma_vec(self, noise_sigma_vec, nImages):
        """Validate and return the per-image noise standard deviation vector as a numpy array.

        Args:
            noise_sigma_vec (array-like): Per-image noise sigmas, length nImages.
            nImages (int): Expected number of images.

        Returns:
            np.ndarray: 1D float array of noise sigmas, shape (nImages,).
        """
        if len(noise_sigma_vec) != nImages or not isinstance(noise_sigma_vec, Iterable):
            raise ValueError("noise_sigma_vec must be an Iterable of length nImages")
        if isinstance(noise_sigma_vec, np.ndarray) and noise_sigma_vec.ndim != 1:
            raise ValueError("noise_sigma_vec can be either a list or a 1D numpy array")
        sigma_arr = np.array(noise_sigma_vec)
        if np.any(sigma_arr < 0):
            raise ValueError("Noise sigma must be non-negative")
        return sigma_arr

    def _prepare_inputs(self, images, psfs, noise_sigma_vec, shifts, shifts_lr=False, centered_psf=True,
                        PSF_eps=0, PSF_interpolation=False):
        """Run all per-batch preparation steps and return validated, ready-to-use inputs.

        Convenience wrapper that calls _prepare_images, _prepare_psf, _prepare_noise_sigma_vec,
        and _prepare_shifts in order.

        Returns:
            tuple: (images, psfs, noise_sigma_vec, shifts) all validated and prepared.
        """
        images = self._prepare_images(images)
        nImages = images.shape[0]
        psfs = self._prepare_psf(psfs, nImages, centered_psf, PSF_eps, PSF_interpolation)
        noise_sigma_vec = self._prepare_noise_sigma_vec(noise_sigma_vec, nImages)
        shifts = self._prepare_shifts(shifts, nImages, shifts_lr)
        return images, psfs, noise_sigma_vec, shifts

    def add_images_to_summary(self, images, PSF, noise_sigma_vec, shifts=None, shifts_lr=False, centered_psf=True,
                              PSF_eps=0, PSF_interpolation=False, rng=None):
        """
        Adds new images to the overall summary
        Args:
            images (ndarray or list[ndarray]): Input images. If a list is given, the images are stacked along the first axis.
            PSF (ndarray or list[ndarray]): Point spread function(s) to use for image convolution. If a list is given, the PSFs are stacked along the first axis.
            noise_sigma_vec (ndarray or list[float]): Vector of noise standard deviations for each image.
            shifts (ndarray or list[tuple[int, int]], optional): A list of tuples specifying the subpixel shifts between the images and some refernce. If not provided, it is set to [(0,0)] for all images.
            centered_psf (bool, optional): Whether the PSF is centered around the middle of the arrray. Defaults to True.
            PSF_eps (float, optional): The amount of additive white noise to add to the PSF. Defaults to 0.

        Returns:
            None.

        """
        images, psfs, noise_sigma_vec, shifts = self._prepare_inputs(
            images, PSF, noise_sigma_vec, shifts, shifts_lr, centered_psf, PSF_eps, PSF_interpolation
        )
        curr_gtsm, curr_gtsg, nImages, psf_squared_like, transperancy = self._summarize_images(
            images, psfs, noise_sigma_vec, shifts=shifts, )
        self.gtsm += curr_gtsm
        self.gtsg += curr_gtsg
        self.nImages += nImages
        self.psf_squared_like += psf_squared_like
        self.squared_transperancy += transperancy

    def get_hypothesis_likelihood(
            self,
            hr_sky,
            imag_eps=1e-12,
    ):
        """
        Calculates the log-likelihood of an hypothesis, given the summary statstics.

        Args:
            hr_sky (np.ndarray): Sky that represents the tested hypothesis. Currently supports only 2D arrays (single images)
            imag_eps (float, optional): Maximal negligible imagianary part (relative to real part) of the result. Defaults to 1e-12.

        Returns:
            float: Log-likelihood of the hypothesis given the summary statistics.

        """
        if self.nImages < self._l_max:
            raise ValueError("Insufficient data")
        if hr_sky.shape != self._original_hr_size:
            warnings.warn("Sky isn't in the same size as images, this might cause unexpected problems")
        padded_sky = self._pad_image(hr_sky, is_hr=True)
        sky_fft = np.fft.fft2(padded_sky, s=self._hr_size)
        sky_fft_reshaped = self._scramble_vector(sky_fft)
        term1 = np.real(np.sum(np.conj(self.gtsm) * sky_fft_reshaped))
        term2 = -0.5 * np.einsum(
            "vul, vulk, vuk", np.conj(sky_fft_reshaped), self.gtsg, sky_fft_reshaped, optimize=True
        )
        res_likelihood = term1 + term2

        if res_likelihood != 0 and np.abs(np.imag(res_likelihood) / np.real(res_likelihood)) > imag_eps:
            warnings.warn("Non negligible imaginary pary of likelihood")
        return np.real(res_likelihood).astype(np.float64)

    def get_hypothesis_mapping(
            self,
            hr_sky: np.ndarray = None,
            add_quadratic_term: bool = False,
            correlate_method: str = "const",
            is_trunc: bool = True,
            normalization: str = "none",
            enforce_real_result: bool = True,
    ) -> np.ndarray:
        """
        Calculates the mapping between the unscrambled message and the high resolution sky.

        Parameters
        ----------
        hr_sky : numpy array
            The high resolution sky image.
        add_quadratic_term : bool, optional
            Whether to add term2 to the mapping. Default is False.
        correlate_method : str, optional
            The method to use for correlation. Can be 'const', 'wrap', or 'convolve'. Default is 'const'.
        is_trunc : bool, optional
            Whether to truncate the mapping. Default is True.

        Returns
        -------
        numpy array
            The mapping between the unscrambled message and the high resolution sky.
        """
        if self.nImages < self._l_max:
            raise ValueError("Insufficient data")
        if hr_sky is None:
            hr_sky = np.zeros(self._hr_size)
            point_loc = tuple([int(q / 2) for q in self._hr_size])
            hr_sky[point_loc] = 1
        unscrambled_gtsm_fft = self._unscramble_vector(self.gtsm)
        unscrambled_gtsm_image = np.fft.ifft2(unscrambled_gtsm_fft)

        # Taking conj, since scipy conjugates the second term of correlation, not first
        summary_statistic_raw = np.conj(unscrambled_gtsm_image)

        if correlate_method == "const":
            mapping = scipy.signal.correlate(summary_statistic_raw, hr_sky, mode="same")
        elif correlate_method == "wrap":
            mapping = periodic_corr(summary_statistic_raw, hr_sky, )
        elif correlate_method == "convolve":
            mapping = scipy.ndimage.convolve(summary_statistic_raw, hr_sky[::-1, ::-1], mode="grid-wrap")
        else:
            raise ValueError("Invalid mapping method")

        # Because of the multiplicative N in likelihood
        mapping *= np.prod(self._hr_size)

        if add_quadratic_term:
            sky_fft = np.fft.fft2(hr_sky, s=self._hr_size)
            sky_fft_reshaped = self._scramble_vector(sky_fft)
            term2 = -0.5 * np.einsum("vul, vulk, vuk", np.conj(sky_fft_reshaped), self.gtsg, sky_fft_reshaped,
                                     optimize=True)
            mapping += term2

        trunc_mapping = self._trunc_image(mapping) if is_trunc else mapping
        if normalization == 'counts':
            sky_fft = np.fft.fft2(hr_sky, s=self._hr_size)
            t_vec = self._scramble_vector(sky_fft)
            photometry_den = np.einsum("vul, vulk, vuk", np.conj(t_vec), self.gtsg, t_vec, optimize=True)
            trunc_mapping /= photometry_den

        return np.real(trunc_mapping) if enforce_real_result else trunc_mapping


    def get_photometry_mapping(self, hr_sky=None, is_trunc=True):
        warnings.warn("get_photometry_mapping is deprecated. Use get_hypothesis_mapping with normalization='counts' instead.")
        return self.get_hypothesis_mapping(hr_sky=hr_sky, is_trunc=is_trunc, add_quadratic_term=False, normalization='counts')

    def get_psf_like(self, centered=True):
        """Reconstruct the effective summary PSF from the accumulated psf_squared_like statistic.

        The result is the square root of the per-frequency sum of squared PSF values across
        all reference images, converted back to the spatial domain.

        Args:
            centered (bool): If True, return the PSF centred at the image centre (display friendly).
                If False, return it with the peak at (0, 0) (Fourier convention).

        Returns:
            np.ndarray: 2D real-valued effective PSF of the original HR size.
        """
        unscrambled_psf_fourier = self._unscramble_vector(np.sqrt(self.psf_squared_like))
        padded_psf = np.fft.ifft2(unscrambled_psf_fourier)

        shift_size = tuple([(int(q / 2) + q % 2) + self._padding_size[i][0] * self._downsample for i, q in
                            enumerate(self._original_hr_size)])
        centered_psf = np.roll(padded_psf, shift=shift_size, axis=(0, 1))
        trunc_psf = self._trunc_image(centered_psf, is_hr=True)
        shift_back = tuple([(int(-q / 2) - q % 2) for q in self._original_hr_size])
        edged_psf = np.roll(trunc_psf, shift=shift_back, axis=(0, 1)).real
        if centered:
            shift_to_new_center = tuple([(int(q / 2)) for q in self._original_hr_size])
            return np.roll(edged_psf, shift=shift_to_new_center, axis=(0, 1))
        else:
            return edged_psf

    def find_transients(
            self,
            new_images,
            PSF,
            noise_sigma_vec,
            shifts,
            centered_psf=True,
            PSF_eps=0,
            shifts_lr=False,
            enforce_real_result=True,
            is_trunc=True,
            normalization='counts',
            PSF_interpolation=False,
    ):
        """Perform Bayesian image subtraction to detect transient sources in new images.

        Uses the accumulated summary statistics (gtsg, gtsm) from the reference set and
        the Fisher matrix of the new image to compute the optimal linear estimate of
        any transient flux present in the new image but absent in the reference stack.

        The result is an HR image where positive values indicate excess flux (transient
        candidates). When normalization='counts', the map is calibrated in flux units
        (counts per PSF).

        Args:
            new_images (list or np.ndarray): New LR image(s) to test for transients.
            PSF (list or np.ndarray): PSF(s) for the new image(s).
            noise_sigma_vec (array-like): Per-image noise sigmas for the new images.
            shifts (list of tuple): Sub-pixel shifts for the new images.
            centered_psf (bool): If True, PSF centre is at array centre.
            PSF_eps (float): Additive white-noise epsilon on PSF for regularisation.
            shifts_lr (bool): If True, shifts are given in LR pixels.
            enforce_real_result (bool): If True, uses irfft2 half-spectrum trick to
                enforce a real output and suppress any imaginary residual.
            is_trunc (bool): If True, crop the output back to the original (unpadded) HR size.
            normalization (str): 'counts' to normalise to flux units; 'none' for raw output.
            PSF_interpolation (bool or int): Spline order for upsampling an LR PSF.

        Returns:
            np.ndarray: 2D HR transient map.
        """
        new_images, PSF, noise_sigma_vec, shifts = self._prepare_inputs(
            new_images, PSF, noise_sigma_vec, shifts, shifts_lr=shifts_lr, centered_psf=centered_psf, PSF_eps=PSF_eps,
        PSF_interpolation=PSF_interpolation)
        BhM_tensor, BhB_tensor, _, _, _ = self._summarize_images(
            new_images, PSF, noise_sigma_vec, shifts=shifts,
        )

        AhA_tensor = self.gtsg
        y0h_sigma_a = np.expand_dims(self.gtsm.conj(), axis=2)
        y1h_sigma_b = np.expand_dims(BhM_tensor.conj(), axis=2)
        inv_tensor = stable_sum_inv(AhA_tensor, BhB_tensor)

        S_scrambled = np.einsum('vuij, vuij,vui->vuj', AhA_tensor, inv_tensor, BhM_tensor.conj())-\
            np.einsum('vuij, vuij,vui->vuj', BhB_tensor, inv_tensor, self.gtsm.conj())
        S_scrambled = S_scrambled.reshape(*self._lr_size, self._l_max)
        unscrambled_S = self._unscramble_vector(S_scrambled).conj()

        point_source_sky = np.zeros(self._hr_size)
        point_source_sky[0, 0] = 1
        point_source_fft = np.fft.fft2(point_source_sky)
        point_source_scrambled = np.expand_dims(self._scramble_vector(point_source_fft), axis=3)
        if normalization == 'counts':
            norm = np.sum(point_source_scrambled.conj().transpose(0, 1, 3,
                                                              2) @ AhA_tensor @ inv_tensor @ BhB_tensor @ point_source_scrambled).real
            norm /= np.prod(self._hr_size)  # Why is this necessary? I don't know.
            unscrambled_S /= norm

        if enforce_real_result:
            unscrambled_S_real_image = unscrambled_S[:, :unscrambled_S.shape[1] // 2 + 1]
            padded_image = np.fft.irfft2(unscrambled_S_real_image)
        else:
            padded_image = np.fft.ifft2(unscrambled_S)

        trunc_img = self._trunc_image(padded_image) if is_trunc else padded_image
        return trunc_img

    def calculate_precision_astrometry(self, basic_template=None, initial_position_corner=None,
                                       initial_guess=np.array([0, 0])):
        """Estimate the sub-pixel position of a source template by maximising the likelihood over shifts.

        Uses scipy.optimize.minimize with the 'trust-constr' method to find the shift
        (delta_y, delta_x) that maximises the inner product between the shifted template
        and the accumulated sufficient statistic gtsm.

        Args:
            basic_template (np.ndarray, optional): Small HR source template. Defaults to a single pixel.
            initial_position_corner (list, optional): (y, x) top-left corner to place the template.
                Defaults to the image centre.
            initial_guess (np.ndarray): Starting (delta_y, delta_x) shift for optimisation.

        Returns:
            np.ndarray: Optimised sub-pixel shift (delta_y, delta_x) in HR pixels.
        """
        if basic_template is None:
            basic_template = np.ones((1, 1))
        if initial_position_corner is None:
            initial_position_corner = [int((self._original_hr_size[0] - 1) / 2),
                                       int((self._original_hr_size[1] - 1) / 2)]

        image_template = np.zeros(self._original_hr_size)
        image_template[initial_position_corner[0]:initial_position_corner[0] + basic_template.shape[0],
        initial_position_corner[1]:initial_position_corner[1] + basic_template.shape[1]] = basic_template
        image_template = self._pad_image(image_template, is_hr=True)
        template_fft = np.fft.fft2(image_template, self._hr_size)
        scrambled_template_fft = self._scramble_vector(template_fft)

        def likelihood_for_delta(delta, inverse=True):
            delta_y, delta_x = delta if isinstance(delta, Iterable) else (delta, delta)
            phase_vec = np.exp(-2j * np.pi * (delta_y * self._scrambled_V + self._scrambled_U * delta_x))
            T_tag = phase_vec * scrambled_template_fft
            likelihood = np.real(np.sum(T_tag * self.gtsm.conj()))
            return (-likelihood if inverse else likelihood)

        bounds = scipy.optimize.Bounds([-2, -2], [2, 2])
        opt_res = scipy.optimize.minimize(likelihood_for_delta, initial_guess, method='trust-constr', bounds=bounds)
        return opt_res.x

    def find_cosmic_rays(self, new_images, PSF, shifts, noise_sigma_vec,
                         centered_psf=True, PSF_eps=0, shifts_lr=False, is_trunc=True, cosmic_ray_template=None,
                         add_window=False, result_lr=False, PSF_interpolation=False):
        """Detect unresolved, PSF-independent artifacts (cosmic rays) in new images.

        Unlike find_transients (which searches for PSF-shaped sources), this method
        projects the new image residual onto the complement of the forward model subspace,
        making it sensitive to pixel-scale artifacts that are not explained by any PSF-convolved
        sky signal. A matched filter can be applied via cosmic_ray_template.

        Args:
            new_images (list or np.ndarray): New LR image(s) to screen.
            PSF (list or np.ndarray): PSF(s) for the new image(s).
            shifts (list of tuple): Sub-pixel shifts for the new images.
            noise_sigma_vec (array-like): Per-image noise sigmas for the new images.
            centered_psf (bool): If True, PSF centre is at array centre.
            PSF_eps (float): Additive white-noise epsilon on PSF for regularisation.
            shifts_lr (bool): If True, shifts are given in LR pixels.
            is_trunc (bool): If True, crop output to the original unpadded HR size.
            cosmic_ray_template (np.ndarray, optional): HR template for the expected
                artifact shape. Defaults to a delta function (single bright pixel).
            add_window (bool): If True, multiply the template by a downsampling-scale
                box window in Fourier space to suppress LR signal leakage.
            result_lr (bool): If True, downsample the output to LR resolution.
            PSF_interpolation (bool or int): Spline order for upsampling an LR PSF.

        Returns:
            np.ndarray: 2D detector map normalised to flux units.
        """

        new_images, PSF, noise_sigma_vec, shifts = self._prepare_inputs(
            new_images, PSF, noise_sigma_vec, shifts, shifts_lr=shifts_lr, centered_psf=centered_psf, PSF_eps=PSF_eps,
            PSF_interpolation=PSF_interpolation)

        G_n_mat, new_images_fft, new_noise_sigma_inv, new_psf_fft = self._get_G_matrix(images=new_images, PSF=PSF,
                                                                                       shifts_hr=shifts,
                                                                                       noise_sigma_vec=noise_sigma_vec,
                                                                                       )
        G_n_h = np.transpose(G_n_mat.conj(), axes=(0, 1, 3, 2))
        M_R_h = np.expand_dims(self.gtsm.conj(), axis=2)
        MRh_Ch = M_R_h @ stable_sum_inv(self.gtsg, np.zeros_like(self.gtsg)) @ G_n_h

        new_Gtsg = G_n_h @ new_noise_sigma_inv @ G_n_mat
        sigma_new_images_inv = new_noise_sigma_inv - new_noise_sigma_inv @ G_n_mat @ stable_sum_inv(self.gtsg, new_Gtsg) \
                               @ G_n_h @ new_noise_sigma_inv
        M_n_h = np.transpose(new_images_fft.conj(), axes=(1, 2, 0))
        M_n_h = np.expand_dims(M_n_h, axis=2)
        Sh = (M_n_h - MRh_Ch) @ sigma_new_images_inv
        Sh = np.squeeze(Sh, axis=2)
        if cosmic_ray_template is None:
            cosmic_ray_template = np.zeros(self._hr_size)
            cosmic_ray_template[0, 0] = 1
        else:
            cosmic_ray_template = self._pad_image(cosmic_ray_template, is_hr=True)

        cosmic_ray_template_fft = np.fft.fft2(cosmic_ray_template)
        if add_window:
            window_img = np.ones((self._downsample, self._downsample))
            window_fft = np.fft.fft2(window_img, s=self._hr_size)
            cosmic_ray_template_fft = cosmic_ray_template_fft * window_fft
        cosmic_ray_template_scrambled = self._scramble_vector(cosmic_ray_template_fft)
        detector_fft_scrambled = Sh * cosmic_ray_template_scrambled
        detector_fft = self._unscramble_vector(detector_fft_scrambled).conj()

        detector_img = np.fft.ifft2(detector_fft)
        if is_trunc:
            detector_img = self._trunc_image(detector_img)
        if result_lr:
            detector_img = detector_img[::self._downsample, ::self._downsample]
        cosmic_ray_template_expanded = np.expand_dims(cosmic_ray_template_scrambled, axis=2)
        norm = np.sum(cosmic_ray_template_expanded.conj().transpose(0, 1, 3,
                                                                    2) @ sigma_new_images_inv @ cosmic_ray_template_expanded).real
        norm /= np.prod(self._hr_size)
        return detector_img / norm

