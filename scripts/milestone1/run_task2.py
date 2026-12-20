"""Task 2 - extract handcrafted features for TRAIN / VAL / TEST and save them.

Usage (from the project folder):
    python scripts/milestone1/run_task2.py              # full run
    python scripts/milestone1/run_task2.py --limit 20   # quick check on 20 images per split

Images and splits come from src/shared.py; the preprocessing is the winning
Task-1 setting in results/milestone1/preprocessing/best_preprocessing.json (applied by src/preprocessing.py).

Outputs
    features/handcrafted/{family}_{split}_X.npy   for family in colour, lbp, glcm, hog, hogpool, all
    features/handcrafted/{split}_y.npy
    features/handcrafted/feature_dictionary_handcrafted.json
    results/milestone1/handcrafted/task2_extraction_time.csv
    results/milestone1/handcrafted/task2_*.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import handcrafted as hc                                     # noqa: E402
from src.data_utils import class_names, iter_split                    # noqa: E402
from src.preprocessing import describe_config, load_best_config, preprocess_uint8  # noqa: E402

SPLITS = ("train", "val", "test")
FAMS = list(hc.FAMILIES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "features" / "handcrafted"))
    ap.add_argument("--limit", type=int, default=None, help="use only N images per split (quick test)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "milestone1" / "handcrafted").mkdir(parents=True, exist_ok=True)
    cfg = load_best_config()
    preproc_text = describe_config(cfg)
    print("Preprocessing:", preproc_text)
    size = tuple(cfg["size"])
    classes = class_names()

    times = {f: [] for f in FAMS}
    first_train = None
    for split in SPLITS:
        mats = {f: [] for f in FAMS}
        ys, kept = [], []
        for k, (pil, label) in enumerate(iter_split(split, args.limit)):
            im = preprocess_uint8(pil, cfg)
            ys.append(label)
            if split == "train" and len(kept) < 4 and label not in [l for _, l in kept]:
                kept.append((im, label))     # one image of 4 different breeds, for the figures
            for f in FAMS:
                t0 = time.perf_counter()
                mats[f].append(hc.FAMILIES[f](im))
                times[f].append(time.perf_counter() - t0)
            if (k + 1) % 500 == 0:
                print(f"   {split}: {k + 1} images")
        y = np.array(ys, dtype=np.int64)
        if split == "train":
            first_train = ([im for im, _ in kept], np.array([l for _, l in kept]))
        print(f"[{split}] {len(y)} images of size {size}, {len(set(ys))} classes")
        for f in FAMS:
            np.save(out / f"{f}_{split}_X.npy", np.vstack(mats[f]).astype(np.float32))
        np.save(out / f"all_{split}_X.npy",
                np.hstack([np.vstack(mats[f]) for f in FAMS]).astype(np.float32))
        np.save(out / f"{split}_y.npy", y)

    # ---------- feature dictionary ----------
    entries, idx = [], 0
    res = f"{size[0]}x{size[1]}"
    for f in FAMS:
        for name, how in hc.family_names(f, size):
            entries.append({"index": idx, "name": name, "method": "handcrafted",
                            "family": f, "computation": how,
                            "preprocessing": preproc_text, "resolution": res})
            idx += 1
    with open(out / "feature_dictionary_handcrafted.json", "w") as fh:
        json.dump({"description": "Columns of all_{split}_X.npy (handcrafted). Each family file "
                                  "holds the same columns in the same order, restarting at index 0.",
                   "family_order": FAMS,
                   "n_features": idx, "features": entries}, fh, indent=1)

    # ---------- timing ----------
    with open(ROOT / "results" / "milestone1" / "handcrafted" / "task2_extraction_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "n_features", "ms_per_image_mean", "ms_per_image_std"])
        for f in FAMS:
            w.writerow([f, len(hc.family_names(f, size)),
                        f"{1000 * np.mean(times[f]):.3f}", f"{1000 * np.std(times[f]):.3f}"])
        tot = np.sum([times[f] for f in FAMS], axis=0)
        w.writerow(["all", idx, f"{1000 * tot.mean():.3f}", f"{1000 * tot.std():.3f}"])
    print(open(ROOT / "results" / "milestone1" / "handcrafted" / "task2_extraction_time.csv").read())

    if not args.no_figures:
        make_figures(*first_train, classes)
    print("Done. Features in", out)


def make_figures(images, y, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ROOT / "results" / "milestone1" / "handcrafted"

    # pick one image from 4 different classes
    picks = []
    for c in np.unique(y)[:4]:
        picks.append(int(np.where(y == c)[0][0]))
    label = (lambda c: classes[c]) if classes else (lambda c: f"class {c}")

    # 1) colour + LBP histograms + GLCM stats for different breeds
    fig, ax = plt.subplots(len(picks), 4, figsize=(16, 3.2 * len(picks)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(picks):
        im = images[i]
        v = hc.colour_features(im)
        ax[r, 0].imshow(im); ax[r, 0].set_title(label(y[i])); ax[r, 0].axis("off")
        for k, col in enumerate("rgb"):
            ax[r, 1].plot(v[24 + k * hc.RGB_BINS:24 + (k + 1) * hc.RGB_BINS], color=col)
        ax[r, 1].set_title("RGB histograms")
        ax[r, 2].bar(range(hc.LBP_P + 2), hc.lbp_features(im)[:hc.LBP_P + 2])
        ax[r, 2].set_title("Global uniform LBP histogram"); ax[r, 2].set_xlabel("LBP code")
        g = hc.glcm_features(im).reshape(len(hc.GLCM_DISTANCES) * len(hc.GLCM_ANGLES_DEG), 5).mean(0)
        ax[r, 3].bar(hc.GLCM_PROPS, g); ax[r, 3].set_title("GLCM stats (mean over d, angle)")
        ax[r, 3].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(fig_dir / "task2_colour_lbp_glcm_by_breed.png", dpi=110); plt.close(fig)

    # 2) HOG and LBP visualisations
    fig, ax = plt.subplots(len(picks), 3, figsize=(10, 3.3 * len(picks)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(picks):
        im = images[i]
        grey = hc.to_grey(im)
        ax[r, 0].imshow(im); ax[r, 0].set_title(label(y[i])); ax[r, 0].axis("off")
        ax[r, 1].imshow(hc.lbp_image(grey), cmap="nipy_spectral"); ax[r, 1].set_title("LBP code map")
        ax[r, 1].axis("off")
        ax[r, 2].imshow(hog_picture(hc.hog_cells(grey)), cmap="gray"); ax[r, 2].set_title("HOG cells")
        ax[r, 2].axis("off")
    fig.tight_layout(); fig.savefig(fig_dir / "task2_hog_lbp_visualisation.png", dpi=110); plt.close(fig)
    print("Figures saved in", fig_dir)


def hog_picture(cells, cell_px=16):
    """Draw each cell's orientation histogram as short lines (our own drawing code)."""
    import cv2
    ncy, ncx, bins = cells.shape
    pic = np.zeros((ncy * cell_px, ncx * cell_px), np.float32)
    mx = cells.max() + 1e-12
    for y in range(ncy):
        for x in range(ncx):
            cy, cx = y * cell_px + cell_px // 2, x * cell_px + cell_px // 2
            for o in range(bins):
                # gradient angle -> the edge is perpendicular to it
                a = np.deg2rad((o + 0.5) * 180 / bins + 90)
                L = cell_px / 2 * cells[y, x, o] / mx
                dx, dy = L * np.cos(a), L * np.sin(a)
                cv2.line(pic, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                         float(cells[y, x, o] / mx), 1)
    return pic


if __name__ == "__main__":
    main()
