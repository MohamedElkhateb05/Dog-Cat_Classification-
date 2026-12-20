import json
from pathlib import Path

import numpy as np

from src.feature_matrix import combine_feature_methods, save_all_feature_matrices


ROOT = Path(__file__).resolve().parent.parent


def test_combine_feature_methods_has_expected_width():
    matrix, labels, entries = combine_feature_methods(ROOT, "train")

    assert matrix.shape == (2944, 3096)
    assert labels.shape == (2944,)
    assert len(entries) == 3096
    assert [entry["index"] for entry in entries] == list(range(3096))
    assert {entry["method"] for entry in entries} == {
        "handcrafted",
        "transformer_backbone",
        "bovw",
    }


def test_save_all_feature_matrices_writes_dictionary():
    dictionary = save_all_feature_matrices(ROOT)
    output_dir = ROOT / "features" / "all"

    assert dictionary["n_features"] == 3096
    assert (output_dir / "feature_dictionary_all.json").exists()
    assert np.load(output_dir / "X_all_train.npy").shape == (2944, 3096)
    assert np.load(output_dir / "X_all_val.npy").shape == (736, 3096)
    assert np.load(output_dir / "X_all_test.npy").shape == (3669, 3096)

    saved = json.loads((output_dir / "feature_dictionary_all.json").read_text())
    assert len(saved["features"]) == 3096
