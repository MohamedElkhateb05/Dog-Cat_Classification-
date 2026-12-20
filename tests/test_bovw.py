"""Tests for Task 4 (Bag of Visual Words)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import bovw  # noqa: E402

rng = np.random.default_rng(0)


def textured(seed=0, size=180):
    r = np.random.default_rng(seed)
    im = np.full((size, size, 3), 120, np.uint8)
    for _ in range(25):
        p = tuple(int(v) for v in r.integers(0, size, 2))
        cv2.circle(im, p, int(r.integers(4, 25)), tuple(int(v) for v in r.integers(0, 255, 3)), -1)
    return im


def test_sift_shape_and_resize():
    d, kps, grey = bovw.sift_descriptors(textured(), return_keypoints=True)
    assert grey.shape == (224, 224)
    assert d.ndim == 2 and d.shape[1] == 128 and len(d) == len(kps) > 0


def test_flat_image_gives_zero_histogram():
    d = bovw.sift_descriptors(np.full((100, 100, 3), 77, np.uint8))
    assert d.shape == (0, 128)
    vocab = rng.random((10, 128)).astype(np.float32)
    h = bovw.bovw_histogram(d, vocab)
    assert h.shape == (10,) and h.sum() == 0


def test_sample_caps_per_image():
    lst = [rng.random((500, 128)), rng.random((50, 128))]
    s = bovw.sample_for_vocab(lst, max_per_image=200)
    assert len(s) == 250


def test_nearest_word_matches_brute_force():
    desc = rng.random((40, 128)).astype(np.float32)
    vocab = rng.random((7, 128)).astype(np.float32)
    brute = np.array([np.argmin([np.linalg.norm(x - v) for v in vocab]) for x in desc])
    np.testing.assert_array_equal(bovw.nearest_word(desc, vocab), brute)


def test_histogram_is_l1_normalised():
    desc = rng.random((63, 128)).astype(np.float32)
    vocab = rng.random((5, 128)).astype(np.float32)
    h = bovw.bovw_histogram(desc, vocab)
    assert abs(h.sum() - 1) < 1e-6 and np.all(h >= 0)


def test_vocabulary_has_k_words():
    descs = rng.random((600, 128)).astype(np.float32)
    voc = bovw.build_vocabulary(descs, 20)
    assert voc.shape == (20, 128)


def test_one_nn_perfect_on_separable_data():
    Xtr = np.vstack([rng.normal(0, .1, (20, 5)), rng.normal(5, .1, (20, 5))])
    ytr = np.repeat([0, 1], 20)
    assert bovw.one_nn_accuracy(Xtr, ytr, Xtr + 0.01, ytr) == 1.0
