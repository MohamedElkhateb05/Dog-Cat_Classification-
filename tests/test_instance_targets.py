import numpy as np
import pytest

from src.instance_targets import pet_instance_from_trimap


def test_pet_and_border_form_one_instance_with_half_open_box():
    trimap = np.asarray([
        [2, 2, 2, 2, 2],
        [2, 3, 1, 2, 2],
        [2, 1, 3, 2, 2],
        [2, 2, 2, 2, 2],
    ], dtype=np.uint8)

    target = pet_instance_from_trimap(trimap, image_id=17)

    assert target["boxes"].tolist() == [[1.0, 1.0, 3.0, 3.0]]
    assert target["labels"].tolist() == [1]
    assert target["masks"].shape == (1, 4, 5)
    assert target["masks"].sum() == 4
    assert target["image_id"].tolist() == [17]
    assert target["area"].tolist() == [4.0]


def test_empty_pet_mask_returns_valid_zero_instance_shapes():
    target = pet_instance_from_trimap(np.full((3, 4), 2, dtype=np.uint8), image_id=2)

    assert target["boxes"].shape == (0, 4)
    assert target["labels"].shape == (0,)
    assert target["masks"].shape == (0, 3, 4)
    assert target["area"].shape == (0,)


def test_unexpected_trimap_value_is_rejected():
    with pytest.raises(ValueError, match="Unexpected"):
        pet_instance_from_trimap(np.asarray([[0, 1]], dtype=np.uint8), image_id=0)
