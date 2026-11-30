"""Vendored LUTRA library (Schlanger & Zackay 2026, arXiv:2607.18054).

Original code: https://github.com/Zackay-Lab/LUTRA
License: CC BY 4.0 (as stated on the arXiv preprint).

LUTRA (Linear Undersampled Transients & Addition) performs mathematically
optimal co-addition and subtraction of undersampled astronomical images,
achieving super-resolution output and ~1.25x SNR improvement over Drizzle-
based approaches on ZTF data.
"""

from .undersampled_summary import undersampled_summary_image, stable_sum_inv

__all__ = ["undersampled_summary_image", "stable_sum_inv"]
__version__ = "2026.07.20"
