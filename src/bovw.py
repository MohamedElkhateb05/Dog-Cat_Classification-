"""Method 3 - Bag of Visual Words with SIFT (Task 4).

Steps
  1. sift_descriptors(img)      -> (n_keypoints, 128) SIFT descriptors (OpenCV allowed)
  2. sample_for_vocab(...)      -> at most 200 descriptors per TRAIN image
  3. build_vocabulary(D, k)     -> k-means centres = visual words (fit on TRAIN only)
  4. bovw_histogram(desc, voc)  -> each descriptor -> nearest word, count, L1-normalise
"""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

BOVW_SIZE = 224               # images are resized to 224x224 before SIFT
MAX_PER_IMAGE = 200           # descriptors per TRAIN image used to build the vocabulary
VOCAB_SIZES = (100, 200, 500)
SEED = 42

_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def prepare(img, size=BOVW_SIZE):
    """RGB (any size) -> grey uint8 size x size."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.shape[:2] != (size, size):
        interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_LINEAR
        img = cv2.resize(img, (size, size), interpolation=interp)
    return img


def sift_descriptors(img, size=BOVW_SIZE, return_keypoints=False):
    grey = prepare(img, size)
    kps, desc = _sift().detectAndCompute(grey, None)
    if desc is None:                       # flat image -> no keypoints
        desc = np.zeros((0, 128), np.float32)
    return (desc, kps, grey) if return_keypoints else desc


def sample_for_vocab(desc_list, max_per_image=MAX_PER_IMAGE, seed=SEED):
    """Random subsample of at most max_per_image descriptors from each image, stacked."""
    rng = np.random.default_rng(seed)
    out = []
    for d in desc_list:
        if len(d) > max_per_image:
            d = d[rng.choice(len(d), max_per_image, replace=False)]
        out.append(d)
    return np.vstack(out).astype(np.float32)


def build_vocabulary(descs, k, seed=SEED):
    """k-means on TRAIN descriptors. Returns the (k, 128) word centres."""
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096,
                         n_init=3, max_iter=200)
    km.fit(descs)
    return km.cluster_centers_.astype(np.float32)


def nearest_word(desc, vocab):
    """Index of the nearest visual word for every descriptor (vectorised Euclidean)."""
    d2 = (desc ** 2).sum(1)[:, None] - 2.0 * desc @ vocab.T + (vocab ** 2).sum(1)[None, :]
    return d2.argmin(1)


def bovw_histogram(desc, vocab):
    k = len(vocab)
    if len(desc) == 0:
        return np.zeros(k, np.float32)
    h = np.bincount(nearest_word(desc.astype(np.float32), vocab), minlength=k).astype(np.float32)
    return h / h.sum()


def bovw_matrix(desc_list, vocab):
    return np.vstack([bovw_histogram(d, vocab) for d in desc_list])


def one_nn_accuracy(Xtr, ytr, Xte, yte):
    """Quick 1-NN (Euclidean, features standardised with TRAIN statistics), NumPy only.
    Used only to pick the vocabulary size on VAL."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    a2 = (A ** 2).sum(1)
    correct = 0
    for s in range(0, len(B), 512):                       # chunks of test images
        b = B[s:s + 512]
        d2 = (b ** 2).sum(1)[:, None] - 2 * b @ A.T + a2[None, :]
        correct += (ytr[d2.argmin(1)] == yte[s:s + 512]).sum()
    return correct / len(B)
