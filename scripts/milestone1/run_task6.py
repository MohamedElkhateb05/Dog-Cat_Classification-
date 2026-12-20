import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.knn import (
    classification_metrics,
    pairwise_distances,
    predict_from_distances,
    standardize_features,
)
from src.mrmr_selection import (
    MRMR_K_VALUES,
    get_mrmr_package_metadata,
    select_mrmr_features,
)


def milliseconds_per_image(elapsed_seconds, image_count):
    return 1000.0 * elapsed_seconds / image_count


def evaluate_knn(X_train, y_train, X_val, y_val, X_test, y_test, k_knn=15, metric="cosine"):
    X_train_s, X_val_s = standardize_features(X_train, X_val)
    _, X_test_s = standardize_features(X_train, X_test)

    start = time.perf_counter()
    val_distances = pairwise_distances(X_train_s, X_val_s, metric=metric)
    val_predictions = predict_from_distances(val_distances, y_train, k=k_knn)
    val_elapsed = time.perf_counter() - start
    val_accuracy, val_macro_f1, _, val_confusion = classification_metrics(
        y_val, val_predictions
    )

    start = time.perf_counter()
    test_distances = pairwise_distances(X_train_s, X_test_s, metric=metric)
    test_predictions = predict_from_distances(test_distances, y_train, k=k_knn)
    test_elapsed = time.perf_counter() - start
    test_accuracy, test_macro_f1, _, test_confusion = classification_metrics(
        y_test, test_predictions
    )

    return {
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_macro_f1,
        "val_confusion": val_confusion,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_confusion": test_confusion,
        "val_prediction_ms_per_image": milliseconds_per_image(val_elapsed, len(y_val)),
        "test_prediction_ms_per_image": milliseconds_per_image(test_elapsed, len(y_test)),
    }


def main():
    features_dir = ROOT / "features" / "all"
    results_dir = ROOT / "results" / "milestone1" / "feature_selection"
    results_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(features_dir / "X_all_train.npy")
    X_val = np.load(features_dir / "X_all_val.npy")
    X_test = np.load(features_dir / "X_all_test.npy")
    y_train = np.load(features_dir / "y_train.npy")
    y_val = np.load(features_dir / "y_val.npy")
    y_test = np.load(features_dir / "y_test.npy")

    dictionary = json.loads(
        (features_dir / "feature_dictionary_all.json").read_text(encoding="utf-8")
    )
    feature_names = [entry["name"] for entry in dictionary["features"]]
    if len(feature_names) != X_train.shape[1]:
        raise ValueError("Feature dictionary width does not match ALL training matrix")

    # Fit mRMR once at the largest requested size, then reuse prefixes for 20/50.
    selected_indices, selected_names, selection_elapsed = select_mrmr_features(
        X_train,
        y_train,
        feature_names,
        k=100,
    )
    if len(selected_indices) != 100:
        raise RuntimeError("mRMR returned fewer than 100 features")

    table_rows = []
    selected_by_k = {}
    method_counts_by_k = {}

    for k in MRMR_K_VALUES:
        indices = selected_indices[:k]
        names = selected_names[:k]
        selected_by_k[str(k)] = {
            "indices": indices,
            "names": names,
        }

        counts = {}
        for index in indices:
            method = dictionary["features"][index]["method"]
            counts[method] = counts.get(method, 0) + 1
        method_counts_by_k[str(k)] = counts

        metrics = evaluate_knn(
            X_train[:, indices],
            y_train,
            X_val[:, indices],
            y_val,
            X_test[:, indices],
            y_test,
            k_knn=15,
            metric="cosine",
        )
        table_rows.append(
            {
                "k": k,
                "knn_k": 15,
                "distance": "cosine",
                "val_accuracy": metrics["val_accuracy"],
                "val_macro_f1": metrics["val_macro_f1"],
                "test_accuracy": metrics["test_accuracy"],
                "test_macro_f1": metrics["test_macro_f1"],
                "selection_time_s": selection_elapsed,
                "val_prediction_ms_per_image": metrics["val_prediction_ms_per_image"],
                "test_prediction_ms_per_image": metrics["test_prediction_ms_per_image"],
                "handcrafted_features": counts.get("handcrafted", 0),
                "transformer_backbone_features": counts.get("transformer_backbone", 0),
                "bovw_features": counts.get("bovw", 0),
            }
        )

        np.save(features_dir / f"X_mrmr_k{k}_train.npy", X_train[:, indices])
        np.save(features_dir / f"X_mrmr_k{k}_val.npy", X_val[:, indices])
        np.save(features_dir / f"X_mrmr_k{k}_test.npy", X_test[:, indices])

    table_path = results_dir / "task1_4_feature_selection.csv"
    fieldnames = list(table_rows[0].keys())
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    metadata = {
        "task": "Task 6 - mRMR feature selection",
        "mrmr": get_mrmr_package_metadata(),
        "k_values": list(MRMR_K_VALUES),
        "selection_fit_split": "TRAIN",
        "classification_setting": {
            "k": 15,
            "distance": "cosine",
            "source": "Table 1.3 ALL feature-set result",
        },
        "selected_features": selected_by_k,
        "method_counts": method_counts_by_k,
        "selection_time_s": selection_elapsed,
        "hardware": platform.platform(),
        "processor": platform.processor(),
    }
    (results_dir / "task1_4_feature_selection.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        "package": get_mrmr_package_metadata(),
        "selection_time_s": selection_elapsed,
        "rows": table_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
