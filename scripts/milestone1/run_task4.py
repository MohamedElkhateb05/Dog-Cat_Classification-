"""Task 4 - Bag of Visual Words features for TRAIN / VAL / TEST.

Usage (from the project folder):
    python scripts/milestone1/run_task4.py                         # full run
    python scripts/milestone1/run_task4.py --limit 20 --recompute  # quick check

  Uses the ORIGINAL images from src/shared.py (the project allows "original or
  224x224" images for SIFT); each is converted to grey and resized to 224x224.

Outputs
    features/bovw/sift_cache_{split}.npz            cached SIFT descriptors (computed once)
    features/bovw/bovw_k{K}_{split}_X.npy           histograms for every vocabulary size
    features/bovw/bovw_{split}_X.npy                histograms for the CHOSEN size (use these)
    features/bovw/vocab_k{K}.npy                    visual words
    features/bovw/{split}_y.npy
    features/bovw/feature_dictionary_bovw.json
    results/milestone1/bovw/task4_vocab_selection.csv, results/milestone1/bovw/task4_extraction_time.csv
    results/milestone1/bovw/task4_keypoints.png, results/milestone1/bovw/task4_val_acc_vs_vocab.png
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
from src import bovw                                  # noqa: E402
from src.data_utils import class_names, iter_split  # noqa: E402

SPLITS = ("train", "val", "test")


def save_desc(path, desc_list):
    lens = np.array([len(d) for d in desc_list])
    np.savez_compressed(path, desc=np.vstack(desc_list).astype(np.float32), lens=lens)


def load_desc(path):
    z = np.load(path)
    return np.split(z["desc"], np.cumsum(z["lens"])[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preproc", default="greyscale, resized to 224x224 (no other preprocessing)")
    ap.add_argument("--out", default=str(ROOT / "features" / "bovw"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--recompute", action="store_true", help="ignore the cached SIFT descriptors")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "results" / "milestone1" / "bovw"
    fig_dir.mkdir(parents=True, exist_ok=True)
    classes = class_names()

    # ---------- 1. SIFT descriptors (cached) ----------
    desc, ys, sift_times, sample_imgs = {}, {}, [], None
    for split in SPLITS:
        cache = out / f"sift_cache_{split}.npz"
        if cache.exists() and (out / f"{split}_y.npy").exists() and not args.recompute:
            desc[split] = load_desc(cache)
            ys[split] = np.load(out / f"{split}_y.npy")
            print(f"[{split}] loaded {len(desc[split])} cached descriptor sets")
            continue
        dl, ys_list, picks = [], [], []
        for k, (pil, label) in enumerate(iter_split(split, args.limit)):
            im = np.asarray(pil)
            if split == "train" and len(picks) < 4 and label not in [l for _, l in picks]:
                picks.append((im, label))     # one image of 4 different breeds, for the figure
            t0 = time.perf_counter()
            dl.append(bovw.sift_descriptors(im))
            sift_times.append(time.perf_counter() - t0)
            ys_list.append(label)
            if (k + 1) % 500 == 0:
                print(f"   {split}: {k + 1} images")
        y = np.array(ys_list, dtype=np.int64)
        if split == "train":
            sample_imgs = ([im for im, _ in picks], np.array([l for _, l in picks]))
        desc[split], ys[split] = dl, y
        save_desc(cache, dl)
        np.save(out / f"{split}_y.npy", y)
        n_kp = np.array([len(d) for d in dl])
        print(f"[{split}] {len(dl)} images, keypoints/image mean {n_kp.mean():.0f}, "
              f"min {n_kp.min()}, images with 0 keypoints: {(n_kp == 0).sum()}")

    # ---------- 2. vocabulary sample from TRAIN only ----------
    sample = bovw.sample_for_vocab(desc["train"])
    print(f"vocabulary sample: {len(sample)} TRAIN descriptors (max {bovw.MAX_PER_IMAGE}/image)")

    # ---------- 3. one vocabulary per size, pick the size on VAL ----------
    rows = []
    for K in bovw.VOCAB_SIZES:
        if K > len(sample):
            print(f"skip K={K}: only {len(sample)} descriptors")
            continue
        t0 = time.perf_counter()
        vocab = bovw.build_vocabulary(sample, K)
        t_vocab = time.perf_counter() - t0
        np.save(out / f"vocab_k{K}.npy", vocab)
        X = {}
        t0 = time.perf_counter()
        for split in SPLITS:
            X[split] = bovw.bovw_matrix(desc[split], vocab)
            np.save(out / f"bovw_k{K}_{split}_X.npy", X[split])
        n_all = sum(len(desc[s]) for s in SPLITS)
        t_hist = (time.perf_counter() - t0) / n_all
        acc = bovw.one_nn_accuracy(X["train"], ys["train"], X["val"], ys["val"])
        rows.append({"vocab_size": K, "val_1nn_acc": acc, "kmeans_fit_s": t_vocab,
                     "hist_ms_per_image": 1000 * t_hist})
        print(f"K={K}: VAL 1-NN accuracy {acc:.4f}  (k-means {t_vocab:.1f}s)")

    best = max(rows, key=lambda r: r["val_1nn_acc"])   # ties -> first, i.e. the smaller vocabulary
    K = best["vocab_size"]
    print(f"Chosen vocabulary size: {K}")
    for split in SPLITS:
        np.save(out / f"bovw_{split}_X.npy", np.load(out / f"bovw_k{K}_{split}_X.npy"))

    with open(ROOT / "results" / "milestone1" / "bovw" / "task4_vocab_selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["chosen"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "chosen": r["vocab_size"] == K})
    if sift_times:
        with open(ROOT / "results" / "milestone1" / "bovw" / "task4_extraction_time.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "ms_per_image_mean", "ms_per_image_std"])
            w.writerow(["sift_detect_describe", f"{1000 * np.mean(sift_times):.3f}",
                        f"{1000 * np.std(sift_times):.3f}"])
            w.writerow([f"histogram_k{K}", f"{best['hist_ms_per_image']:.3f}", ""])
            w.writerow(["total", f"{1000 * np.mean(sift_times) + best['hist_ms_per_image']:.3f}", ""])

    # ---------- 4. feature dictionary ----------
    entries = [{"index": i, "name": f"bovw_word{i:03d}", "method": "bovw",
                "computation": f"fraction of the image's SIFT descriptors whose nearest visual word "
                               f"(Euclidean) is word {i}; vocabulary = MiniBatchKMeans (k={K}, seed "
                               f"{bovw.SEED}) on <= {bovw.MAX_PER_IMAGE} random TRAIN descriptors per "
                               f"image; histogram L1-normalised",
                "preprocessing": args.preproc, "resolution": f"{bovw.BOVW_SIZE}x{bovw.BOVW_SIZE}"}
               for i in range(K)]
    with open(out / "feature_dictionary_bovw.json", "w") as fh:
        json.dump({"description": "Columns of bovw_{split}_X.npy", "vocab_size": K,
                   "vocab_selection": rows, "n_features": K, "features": entries}, fh, indent=1)

    make_figures(rows, K, sample_imgs, classes)
    print("Done. Features in", out)


def make_figures(rows, K, sample_imgs, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    fig_dir = ROOT / "results" / "milestone1" / "bovw"

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([r["vocab_size"] for r in rows], [r["val_1nn_acc"] for r in rows], "o-")
    ax.set_xlabel("vocabulary size k"); ax.set_ylabel("VAL 1-NN accuracy")
    ax.set_title(f"BoVW: chosen k = {K}"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / "task4_val_acc_vs_vocab.png", dpi=120); plt.close(fig)

    if sample_imgs is None:   # descriptors came from cache, no images loaded
        return
    imgs, ys = sample_imgs
    fig, ax = plt.subplots(1, len(imgs), figsize=(4 * len(imgs), 4))
    ax = np.atleast_1d(ax)
    for a, im, y in zip(ax, imgs, ys):
        _, kps, grey = bovw.sift_descriptors(im, return_keypoints=True)
        vis = cv2.drawKeypoints(cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB), kps, None,
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        a.imshow(vis); a.axis("off")
        a.set_title(f"{classes[y] if classes else y}: {len(kps)} keypoints")
    fig.tight_layout(); fig.savefig(fig_dir / "task4_keypoints.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
