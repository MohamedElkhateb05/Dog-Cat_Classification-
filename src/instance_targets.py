"""Helpers for converting Oxford-IIIT Pet trimaps to one pet instance."""

import numpy as np


PET_TRIMAP_VALUES = (1, 3)
VALID_TRIMAP_VALUES = (1, 2, 3)


def pet_instance_from_trimap(trimap, image_id):
    """Build a single-instance target, merging outline pixels into the pet."""
    raw_mask = np.asarray(trimap, dtype=np.uint8)
    if raw_mask.ndim != 2:
        raise ValueError(f"Expected a 2-D trimap, got shape {raw_mask.shape}")

    unexpected = set(np.unique(raw_mask).tolist()).difference(VALID_TRIMAP_VALUES)
    if unexpected:
        raise ValueError(f"Unexpected Oxford-IIIT Pet trimap values: {sorted(unexpected)}")

    pet_mask = np.isin(raw_mask, PET_TRIMAP_VALUES).astype(np.uint8)
    coordinates = np.argwhere(pet_mask)
    if coordinates.size:
        y_min, x_min = coordinates.min(axis=0)
        y_max, x_max = coordinates.max(axis=0) + 1
        boxes = np.asarray([[x_min, y_min, x_max, y_max]], dtype=np.float32)
        masks = pet_mask[None, :, :]
        labels = np.asarray([1], dtype=np.int64)
        area = np.asarray([pet_mask.sum()], dtype=np.float32)
    else:
        boxes = np.zeros((0, 4), dtype=np.float32)
        masks = np.zeros((0, *pet_mask.shape), dtype=np.uint8)
        labels = np.zeros((0,), dtype=np.int64)
        area = np.zeros((0,), dtype=np.float32)

    return {
        "boxes": boxes,
        "labels": labels,
        "masks": masks,
        "image_id": np.asarray([image_id], dtype=np.int64),
        "area": area,
        "iscrowd": np.zeros((len(labels),), dtype=np.int64),
    }
