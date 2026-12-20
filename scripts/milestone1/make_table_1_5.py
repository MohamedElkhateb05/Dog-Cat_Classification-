"""Build Table 1.5 (Cost) of Milestone 1: results/milestone1/cost/table_1_5_cost.csv

Combines the costs already logged by every task and adds the values that
were missing (memory of every feature set and of K-NN prediction):

  * extraction time per image  -> task2_extraction_time.csv, backbone_metadata.json,
                                  task4_extraction_time.csv
  * memory of the features     -> measured from the saved float32 .npy matrices (1 MB = 10^6 bytes)
  * mRMR selection time        -> task1_4_feature_selection.csv
  * K-NN prediction time       -> task8_cost_table.csv (every K and distance)
  * K-NN memory                -> measured here with tracemalloc (peak bytes while
                                  standardising + computing distances + voting for
                                  the 736 VAL images; TEST is not touched)

Run from the repo root:  python scripts/milestone1/make_table_1_5.py
"""
import csv
import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.knn import pairwise_distances, predict_from_distances, standardize_features  # noqa: E402

RES = ROOT / "results"
FEAT = ROOT / "features"
SPLITS = ("train", "val", "test")

HW_TASK2_4 = "Intel Core i7-1265U (12th Gen, 10 cores), Windows laptop, CPU only"
HW_TASK3 = "Intel64 Family 6 Model 183 (13th/14th Gen Core), CPU only, no GPU"
HW_TASK6 = "Windows 10 PC, Intel64 Family 6 Model 94 (6th Gen Core), CPU only"
HW_TASK7 = "Google Colab, Linux x86_64, 2 logical CPUs, NumPy 2.4.6"

FILES = {
    "colour": ("handcrafted", "colour_{s}_X.npy"),
    "lbp": ("handcrafted", "lbp_{s}_X.npy"),
    "glcm": ("handcrafted", "glcm_{s}_X.npy"),
    "hog": ("handcrafted", "hog_{s}_X.npy"),
    "hogpool": ("handcrafted", "hogpool_{s}_X.npy"),
    "all_handcrafted": ("handcrafted", "all_{s}_X.npy"),
    "backbone": ("backbone", "X_backbone_{s}.npy"),
    "bovw_k100": ("bovw", "bovw_{s}_X.npy"),
    "ALL": ("all", "X_all_{s}.npy"),
}


def load(fs, split):
    sub, pat = FILES[fs]
    return np.load(FEAT / sub / pat.format(s=split))


def matrix_memory(fs):
    """(n_features, KB per image, MB for all splits) of the saved float32 matrices."""
    mats = [np.load(FEAT / FILES[fs][0] / FILES[fs][1].format(s=s), mmap_mode="r") for s in SPLITS]
    n = mats[0].shape[1]
    total = sum(m.shape[0] * m.shape[1] * 4 for m in mats)
    return n, n * 4 / 1000, total / 1e6


def knn_peak_mb(fs, metric, k):
    """Peak memory (MB) of one K-NN run on VAL with the team's src/knn.py."""
    Xtr, Xva = load(fs, "train"), load(fs, "val")
    ytr = np.load(FEAT / "handcrafted" / "train_y.npy")
    tracemalloc.start()
    a, b = standardize_features(Xtr, Xva)
    d = pairwise_distances(a, b, metric=metric)
    predict_from_distances(d, ytr, k=k)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def main():
    rows = []
    header = ["stage", "feature_set", "setting", "n_features", "extraction_ms_per_image",
              "selection_time_s", "prediction_ms_per_image", "memory_kb_per_image",
              "memory_mb", "memory_what", "hardware"]

    # ---------- 1) feature extraction ----------
    t2 = {r["family"]: r for r in csv.DictReader(open(RES / "milestone1" / "handcrafted" / "task2_extraction_time.csv"))}
    t4 = {r["step"]: r for r in csv.DictReader(open(RES / "milestone1" / "bovw" / "task4_extraction_time.csv"))}
    bb = json.load(open(RES / "milestone1" / "backbone" / "backbone_metadata.json"))
    ext = {
        "colour": float(t2["colour"]["ms_per_image_mean"]),
        "lbp": float(t2["lbp"]["ms_per_image_mean"]),
        "glcm": float(t2["glcm"]["ms_per_image_mean"]),
        "hog": float(t2["hog"]["ms_per_image_mean"]),
        "hogpool": float(t2["hogpool"]["ms_per_image_mean"]),
        "all_handcrafted": float(t2["all"]["ms_per_image_mean"]),
        "backbone": float(bb["avg_extraction_ms_per_img"]),
        "bovw_k100": float(t4["total"]["ms_per_image_mean"]),
    }
    ext["ALL"] = ext["all_handcrafted"] + ext["backbone"] + ext["bovw_k100"]
    hw = {fs: HW_TASK2_4 for fs in ext}
    hw["backbone"] = HW_TASK3
    hw["ALL"] = "sum of the three methods (see their rows)"
    setting = {
        "colour": "128x128, Task-1 preprocessing", "lbp": "P=8, R=1, uniform, 4x4 grid",
        "glcm": "32 levels, d={1,2,4}, 4 angles", "hog": "16px cells, 2x2 blocks, 9 bins",
        "hogpool": "HOG blocks pooled 2x2", "all_handcrafted": "5 families concatenated",
        "backbone": "Swin-Tiny frozen, 224x224", "bovw_k100": "SIFT 224x224, k=100 words",
        "ALL": "handcrafted + backbone + BoVW",
    }
    for fs in FILES:
        n, kb, mb = matrix_memory(fs)
        rows.append(["extraction", fs, setting[fs], n, round(ext[fs], 3), "", "", round(kb, 3),
                     round(mb, 2), "float32 feature matrices, TRAIN+VAL+TEST", hw[fs]])
    # one-off BoVW cost
    sel = list(csv.DictReader(open(RES / "milestone1" / "bovw" / "task4_vocab_selection.csv")))
    k100 = next(r for r in sel if r["vocab_size"] == "100")
    rows.append(["extraction (one-off)", "bovw_k100", "k-means vocabulary fit on TRAIN", 100, "",
                 round(float(k100["kmeans_fit_s"]), 2), "", "", 350.0,
                 "SIFT descriptor cache on disk (not in repo)", HW_TASK2_4])

    # ---------- 2) mRMR ----------
    for r in csv.DictReader(open(RES / "milestone1" / "feature_selection" / "task1_4_feature_selection.csv")):
        k = int(r["k"])
        mats = [np.load(FEAT / "all" / f"X_mrmr_k{k}_{s}.npy", mmap_mode="r") for s in SPLITS]
        mb = sum(m.size * 4 for m in mats) / 1e6
        rows.append(["mRMR selection", "ALL", f"k={k} (fit on TRAIN)", k, "",
                     round(float(r["selection_time_s"]), 2), "", round(k * 4 / 1000, 3), round(mb, 2),
                     "selected float32 matrices, TRAIN+VAL+TEST", HW_TASK6])

    # ---------- 3) K-NN at each K ----------
    cost = [r for r in csv.DictReader(open(RES / "milestone1" / "cost" / "task8_cost_table.csv")) if r["record_type"] == "task7_knn"]
    peaks = {}
    for r in cost:
        key = (r["feature_set"], r["distance"])
        if key not in peaks:
            peaks[key] = knn_peak_mb(r["feature_set"], r["distance"], 15)
            print(f"measured {key}: {peaks[key]:.1f} MB")
        rows.append(["K-NN prediction", r["feature_set"], f"K={int(float(r['k']))}, {r['distance']}",
                     int(float(r["feature_count_timing"])), "", "",
                     round(float(r["prediction_ms_per_image"]), 4), "", round(peaks[key], 1),
                     "peak RAM: standardise + distances (736 VAL x 2944 TRAIN) + voting",
                     f"time: {HW_TASK7}; memory: {HW_TASK2_4}"])

    out = RES / "milestone1" / "cost" / "table_1_5_cost.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("written", out, len(rows), "rows")


if __name__ == "__main__":
    main()
