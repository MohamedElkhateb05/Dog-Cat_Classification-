"""Iterate over TRAIN / VAL / TEST using the team's shared dataset and splits.

Uses src/shared.py (downloads Oxford-IIIT Pet into data/raw on first run and reads
data/splits/splits.json), so every member uses exactly the same images and splits.
"""
import numpy as np

from src.shared import get_datasets

_CACHE = {}


def _datasets():
    if "ds" not in _CACHE:
        _CACHE["ds"] = get_datasets()          # (trainval_ds, test_ds, splits)
    return _CACHE["ds"]


def split_items(split):
    """(dataset, list of indices) for 'train', 'val' or 'test'."""
    trainval_ds, test_ds, splits = _datasets()
    if split == "train":
        return trainval_ds, splits["train_indices"]
    if split == "val":
        return trainval_ds, splits["val_indices"]
    if split == "test":
        return test_ds, splits["test_indices"]
    raise ValueError(split)


def split_labels(split):
    ds, idx = split_items(split)
    return np.array([ds._labels[i] for i in idx], dtype=np.int64)


def iter_split(split, limit=None):
    """Yield (PIL RGB image, label) one at a time - never holds all images in memory."""
    ds, idx = split_items(split)
    if limit:
        idx = idx[:limit]
    for i in idx:
        img, label = ds[i]
        yield img.convert("RGB"), int(label)


def class_names():
    return _datasets()[2]["classes"]
