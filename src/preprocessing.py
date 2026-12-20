"""Preprocessing functions from Task 1 (notebooks/01_preprocessing.ipynb, by Mohamed Elkhateb).

Copied here unchanged so that every later task (handcrafted features, BoVW, ...) can
import the SAME preprocessing instead of re-implementing it. The chosen configuration
is read from results/milestone1/preprocessing/best_preprocessing.json.
"""
import json

import cv2
import numpy as np

from src.shared import RESULTS_DIR


def conv2d_channel(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Vectorized 2D spatial convolution with reflect padding (from scratch using NumPy)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('ijkl,kl->ij', windows, kernel)


def apply_filter(img: np.ndarray, filter_type: str = 'none', ksize: int = 3) -> np.ndarray:
    """Applies mean, Gaussian, or median filter from scratch on an HxWxC float32 image in [0, 255]."""
    if filter_type == 'none':
        return img.copy()
    out = np.zeros_like(img, dtype=np.float32)
    pad = ksize // 2
    if filter_type == 'mean':
        kernel = np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)
        for c in range(img.shape[2]):
            out[:, :, c] = conv2d_channel(img[:, :, c], kernel)
    elif filter_type == 'gaussian':
        sigma = 1.0
        ax = np.arange(-pad, pad + 1, dtype=np.float32)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        kernel /= kernel.sum()
        for c in range(img.shape[2]):
            out[:, :, c] = conv2d_channel(img[:, :, c], kernel)
    elif filter_type == 'median':
        for c in range(img.shape[2]):
            padded = np.pad(img[:, :, c], ((pad, pad), (pad, pad)), mode='reflect')
            windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
            out[:, :, c] = np.median(windows, axis=(-2, -1))
    else:
        raise ValueError(f'Unknown filter: {filter_type}')
    return np.clip(out, 0, 255)


def compute_histogram(channel_uint8: np.ndarray, bins: int = 256) -> np.ndarray:
    """From-scratch 1D histogram counter for uint8 channel [0, 255]."""
    flat = channel_uint8.ravel().astype(np.int64)
    hist = np.bincount(flat, minlength=bins)[:bins]
    return hist


def apply_contrast(img: np.ndarray, mode: str = 'none') -> np.ndarray:
    """From-scratch contrast stretching or histogram equalisation on HxWxC float32 [0, 255]."""
    if mode == 'none':
        return img.copy()
    out = np.zeros_like(img, dtype=np.float32)
    if mode == 'stretch':
        for c in range(img.shape[2]):
            ch = img[:, :, c]
            p2, p98 = np.percentile(ch, (2, 98))
            if p98 > p2:
                out[:, :, c] = np.clip((ch - p2) * (255.0 / (p98 - p2)), 0, 255)
            else:
                out[:, :, c] = ch
    elif mode == 'hist_eq':
        # Equalise luminance channel in YCrCb to preserve colour balance
        ycrcb = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        y = ycrcb[:, :, 0]
        hist = compute_histogram(y, 256)
        cdf = np.cumsum(hist)
        cdf_masked = np.ma.masked_equal(cdf, 0)
        cdf_norm = (cdf_masked - cdf_masked.min()) * 255.0 / (cdf_masked.max() - cdf_masked.min())
        lut = np.ma.filled(cdf_norm, 0).astype(np.uint8)
        ycrcb[:, :, 0] = lut[y]
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32)
    else:
        raise ValueError(f'Unknown contrast mode: {mode}')
    return out


def apply_normalisation(img: np.ndarray, norm_mode: str = 'none') -> np.ndarray:
    """Per-image intensity normalisation."""
    if norm_mode == 'none':
        return img / 255.0
    elif norm_mode == 'minmax':
        mn, mx = img.min(), img.max()
        return (img - mn) / (mx - mn + 1e-8)
    elif norm_mode == 'zscore':
        mean = img.mean(axis=(0, 1), keepdims=True)
        std = img.std(axis=(0, 1), keepdims=True) + 1e-8
        return (img - mean) / std
    raise ValueError(f'Unknown norm_mode: {norm_mode}')


def preprocess_image(pil_img, size=(128, 128), filter_type='none', contrast_mode='none', norm_mode='none') -> np.ndarray:
    """Full configurable preprocessing pipeline returning HxWx3 float32 array."""
    resized = pil_img.resize(size)
    arr = np.asarray(resized, dtype=np.float32)
    arr = apply_filter(arr, filter_type=filter_type)
    arr = apply_contrast(arr, mode=contrast_mode)
    arr = apply_normalisation(arr, norm_mode=norm_mode)
    return arr


# ---------------------------------------------------------------------------
# Added for Task 2 / Task 4
# ---------------------------------------------------------------------------
def load_best_config() -> dict:
    """The winning Task-1 configuration (results/milestone1/preprocessing/best_preprocessing.json)."""
    with open(RESULTS_DIR / "milestone1" / "preprocessing" / "best_preprocessing.json", encoding="utf-8") as f:
        return json.load(f)


def describe_config(cfg: dict) -> str:
    """Text for the 'preprocessing' field of the feature dictionary."""
    return (f"resize {cfg['size'][0]}x{cfg['size'][1]} (PIL), filter={cfg['filter_type']}, "
            f"contrast={cfg['contrast_mode']}, normalisation={cfg['norm_mode']} "
            f"(Task 1 setting '{cfg['best_setting']}')")


def preprocess_uint8(pil_img, cfg: dict) -> np.ndarray:
    """Apply the best Task-1 preprocessing, then map back to an RGB uint8 image.

    The descriptors need pixel values in [0, 255]. With norm_mode 'none' the
    pipeline returns img/255, so we multiply by 255. For 'minmax'/'zscore' the
    result is rescaled per image to [0, 255].
    """
    arr = preprocess_image(pil_img, tuple(cfg["size"]), cfg["filter_type"],
                           cfg["contrast_mode"], cfg["norm_mode"])
    if cfg["norm_mode"] in ("none", "minmax"):      # values already in [0, 1]
        arr = arr * 255.0
    else:                                           # zscore: rescale to [0, 255]
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255.0
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)
