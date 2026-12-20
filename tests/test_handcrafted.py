"""Tests for Task 2. Run from the project folder with:   python -m pytest tests -v

skimage / scipy are used ONLY here, to check that our from-scratch code
gives the same answers as trusted libraries.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import handcrafted as hc  # noqa: E402

rng = np.random.default_rng(0)


@pytest.fixture
def img():
    """A 128x128 RGB test image with some structure (gradients + noise + a square)."""
    y, x = np.mgrid[0:128, 0:128]
    r = (x * 2) % 256
    g = (y * 2) % 256
    b = rng.integers(0, 256, (128, 128))
    im = np.stack([r, g, b], -1).astype(np.uint8)
    im[40:80, 40:80] = [200, 30, 30]
    return im


# ---------------- shapes / names ----------------
@pytest.mark.parametrize("fam", list(hc.FAMILIES))
def test_lengths_match_names(img, fam):
    v = hc.FAMILIES[fam](img)
    names = hc.family_names(fam, img.shape[:2])
    assert v.ndim == 1
    assert len(v) == len(names)
    assert np.all(np.isfinite(v))
    assert len({n for n, _ in names}) == len(names), "column names must be unique"


# ---------------- colour ----------------
def test_colour_moments_match_scipy(img):
    from scipy.stats import kurtosis, skew
    v = hc.colour_features(img)
    red = img[..., 0].ravel() / 255.0
    np.testing.assert_allclose(v[0], red.mean(), rtol=1e-9)
    np.testing.assert_allclose(v[1], red.std(), rtol=1e-9)
    np.testing.assert_allclose(v[2], skew(red), rtol=1e-6)
    np.testing.assert_allclose(v[3], kurtosis(red), rtol=1e-6)


def test_colour_histograms_sum_to_one(img):
    v = hc.colour_features(img)
    start = 24  # 6 channels x 4 moments
    for k in range(3):
        h = v[start + k * hc.RGB_BINS: start + (k + 1) * hc.RGB_BINS]
        assert abs(h.sum() - 1) < 1e-9
    hue = v[start + 3 * hc.RGB_BINS:]
    assert len(hue) == hc.HUE_BINS and abs(hue.sum() - 1) < 1e-9


def test_constant_image_has_zero_std():
    im = np.full((64, 64, 3), 100, np.uint8)
    v = hc.colour_features(im)
    assert v[1] == 0 and v[2] == 0 and v[3] == 0


# ---------------- LBP ----------------
def test_lbp_matches_skimage(img):
    from skimage.feature import local_binary_pattern
    grey = hc.to_grey(img)
    ours = hc.lbp_image(grey, 8, 1)
    ref = local_binary_pattern(grey.astype(np.uint8), 8, 1, method="uniform").astype(int)
    inner = (slice(2, -2), slice(2, -2))        # borders are handled differently
    agree = (ours[inner] == ref[inner]).mean()
    assert agree > 0.99, f"only {agree:.3f} of pixels agree with skimage"


def test_lbp_codes_range(img):
    codes = hc.lbp_image(hc.to_grey(img))
    assert codes.min() >= 0 and codes.max() <= hc.LBP_P + 1


def test_lbp_flat_image_all_ones():
    """On a flat image every neighbour >= centre, so every code is P (all ones)."""
    codes = hc.lbp_image(np.full((20, 20), 50.0))
    assert np.all(codes == hc.LBP_P)


# ---------------- GLCM ----------------
@pytest.mark.parametrize("d,ang", [(1, 0), (2, 45), (1, 90), (4, 135)])
def test_glcm_matches_skimage(img, d, ang):
    from skimage.feature import graycomatrix, graycoprops
    q = hc.quantise(hc.to_grey(img))
    ours = hc.glcm(q, d, ang)
    ref = graycomatrix(q.astype(np.uint8), [d], [np.deg2rad(ang)], levels=hc.GLCM_LEVELS,
                       symmetric=True, normed=True)
    np.testing.assert_allclose(ours, ref[:, :, 0, 0], atol=1e-12)
    props = hc.glcm_props(ours)
    for k, name in enumerate(["contrast", "homogeneity", "energy", "correlation"]):
        np.testing.assert_allclose(props[k], graycoprops(ref, name)[0, 0], rtol=1e-7)


def test_glcm_is_normalised_and_symmetric(img):
    P = hc.glcm(hc.quantise(hc.to_grey(img)), 1, 0)
    assert abs(P.sum() - 1) < 1e-9
    np.testing.assert_allclose(P, P.T)


# ---------------- HOG ----------------
def test_hog_close_to_skimage(img):
    from skimage.feature import hog
    grey = hc.to_grey(img)
    ours = hc.hog_features(img)
    ref = hog(grey, orientations=hc.HOG_BINS, pixels_per_cell=(hc.HOG_CELL, hc.HOG_CELL),
              cells_per_block=(hc.HOG_BLOCK, hc.HOG_BLOCK), block_norm="L2-Hys", feature_vector=True)
    assert ours.shape == ref.shape
    corr = np.corrcoef(ours, ref)[0, 1]
    assert corr > 0.97, f"correlation with skimage HOG only {corr:.3f}"


def test_hog_block_norm_bounded(img):
    blocks = hc.hog_blocks(hc.hog_cells(hc.to_grey(img)))
    norms = np.linalg.norm(blocks, axis=-1)
    assert np.all(norms <= 1 + 1e-6)
    assert blocks.min() >= 0


def test_hog_vertical_edge_votes_horizontal_gradient():
    """A vertical edge has a horizontal gradient -> orientation bin 0 (0-20 deg)."""
    im = np.zeros((32, 32), float)
    im[:, 16:] = 255
    cells = hc.hog_cells(im, cell=16, bins=9)
    assert cells.sum(axis=(0, 1)).argmax() == 0


def test_pooled_hog_is_smaller(img):
    assert len(hc.hog_pooled_features(img)) < len(hc.hog_features(img))
