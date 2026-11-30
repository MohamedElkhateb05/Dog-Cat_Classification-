import json
from pathlib import Path

import numpy as np


def load_feature_method(root: Path, method: str, split: str):
    features_dir = root / "features"

    if method == "handcrafted":
        matrix = np.load(features_dir / "handcrafted" / f"all_{split}_X.npy")
        labels = np.load(features_dir / "handcrafted" / f"{split}_y.npy")
        dictionary = json.loads(
            (features_dir / "handcrafted" / "feature_dictionary_handcrafted.json").read_text(
                encoding="utf-8"
            )
        )
    elif method == "transformer_backbone":
        matrix = np.load(features_dir / "backbone" / f"X_backbone_{split}.npy")
        labels = np.load(features_dir / "backbone" / f"y_{split}.npy")
        dictionary = json.loads(
            (features_dir / "backbone" / "feature_dictionary_backbone.json").read_text(
                encoding="utf-8"
            )
        )
    elif method == "bovw":
        matrix = np.load(features_dir / "bovw" / f"bovw_{split}_X.npy")
        labels = np.load(features_dir / "bovw" / f"{split}_y.npy")
        dictionary = json.loads(
            (features_dir / "bovw" / "feature_dictionary_bovw.json").read_text(
                encoding="utf-8"
            )
        )
    else:
        raise ValueError(f"Unknown feature method: {method}")

    entries = dictionary["features"]
    return matrix, labels, entries


def combine_feature_methods(root: Path, split: str):
    method_order = ("handcrafted", "transformer_backbone", "bovw")
    matrices = []
    combined_labels = None
    combined_entries = []

    for method in method_order:
        matrix, labels, entries = load_feature_method(root, method, split)
        if combined_labels is None:
            combined_labels = labels
        elif not np.array_equal(combined_labels, labels):
            raise ValueError(f"Label mismatch across feature methods for split={split}")

        offset = len(combined_entries)
        for entry in entries:
            combined_entries.append(
                {
                    "index": offset + int(entry["index"]),
                    "name": entry["name"],
                    "method": entry["method"],
                    "family": entry.get("family"),
                    "computation": entry["computation"],
                    "preprocessing": entry["preprocessing"],
                    "resolution": entry["resolution"],
                }
            )

        matrices.append(matrix)

    combined = np.concatenate(matrices, axis=1)
    if combined.shape[1] != len(combined_entries):
        raise ValueError("ALL feature width differs from feature dictionary length")

    return combined.astype(np.float32, copy=False), combined_labels, combined_entries


def build_feature_dictionary(root: Path, entries_by_split):
    return {
        "description": "Columns of ALL_{split}_X.npy. ALL concatenates handcrafted, transformer backbone, and BoVW features.",
        "schema": {
            "index": "zero-based column index in ALL_{split}_X.npy",
            "name": "unique, human-readable feature name",
            "method": "handcrafted, transformer_backbone, or bovw",
            "family": "optional feature family",
            "computation": "how the feature value is computed",
            "preprocessing": "preprocessing used before feature computation",
            "resolution": "input resolution",
        },
        "method_order": [
            "handcrafted",
            "transformer_backbone",
            "bovw",
        ],
        "n_features": len(entries_by_split),
        "features": entries_by_split,
    }


def save_all_feature_matrices(root: Path):
    root = Path(root)
    output_dir = root / "features" / "all"
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = None
    for split in ("train", "val", "test"):
        matrix, labels, split_entries = combine_feature_methods(root, split)
        if entries is None:
            entries = split_entries
        elif entries != split_entries:
            raise ValueError("Feature dictionaries differ across splits")

        np.save(output_dir / f"X_all_{split}.npy", matrix)
        np.save(output_dir / f"y_{split}.npy", labels)

    dictionary = build_feature_dictionary(root, entries)
    (output_dir / "feature_dictionary_all.json").write_text(
        json.dumps(dictionary, indent=2),
        encoding="utf-8",
    )

    return dictionary
