"""Figure 1.1b - example image and histograms for the normalisation and resizing steps
(Figure 1.1 shows the filtering and contrast steps).

Uses the same sample as Figure 1.1 (the first TRAIN image) and the Task 1 functions
from src/preprocessing.py.  Run from the repo root:
    python scripts/milestone1/make_fig_1_1b.py                      # dataset in data/raw
    python scripts/milestone1/make_fig_1_1b.py --raw-dir <folder>   # folder that contains oxford-iiit-pet/
"""
import argparse
import json
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
try:
    from src.preprocessing import apply_normalisation
except ModuleNotFoundError:  # torchvision not installed: the drawing does not need src.shared
    stub = types.ModuleType("src.shared")
    stub.RESULTS_DIR = ROOT / "results"
    sys.modules["src.shared"] = stub
    from src.preprocessing import apply_normalisation


def sample_image(raw_dir):
    """First TRAIN image, read the same way as torchvision.OxfordIIITPet(split='trainval')."""
    idx = json.load(open(ROOT / "data" / "splits" / "splits.json"))["train_indices"][0]
    base = Path(raw_dir) / "oxford-iiit-pet"
    names = [l.split()[0] for l in open(base / "annotations" / "trainval.txt") if l.strip()]
    return Image.open(base / "images" / f"{names[idx]}.jpg").convert("RGB"), names[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args()
    pil, name = sample_image(args.raw_dir)

    base128 = np.asarray(pil.resize((128, 128)), dtype=np.float32)
    variants = [
        ("Baseline 128×128\n(no normalisation)", base128, (0, 255), "pixel value"),
        ("Min-max normalisation", apply_normalisation(base128, "minmax"), (0, 1), "normalised value"),
        ("Z-score normalisation", apply_normalisation(base128, "zscore"), None, "z-score"),
        ("Resize 96×96", np.asarray(pil.resize((96, 96)), dtype=np.float32), (0, 255), "pixel value"),
        ("Resize 64×64", np.asarray(pil.resize((64, 64)), dtype=np.float32), (0, 255), "pixel value"),
    ]

    fig, axes = plt.subplots(2, len(variants), figsize=(18, 6.4))
    for col, (title, arr, rng, xlabel) in enumerate(variants):
        show = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)   # display only
        axes[0, col].imshow(show, interpolation="nearest")
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].axis("off")
        lo, hi = rng if rng else (float(arr.min()), float(arr.max()))
        for c, colr in enumerate("rgb"):
            h, edges = np.histogram(arr[:, :, c].ravel(), bins=64, range=(lo, hi))
            axes[1, col].plot((edges[:-1] + edges[1:]) / 2, h / h.sum(), color=colr, lw=1, alpha=0.8)
        axes[1, col].set_xlim(lo, hi)
        axes[1, col].set_xlabel(xlabel, fontsize=8)
        axes[1, col].set_title(f"RGB histogram ({arr.shape[0]}×{arr.shape[1]} px)", fontsize=9)
        axes[1, col].tick_params(labelsize=7)
    axes[1, 0].set_ylabel("fraction of pixels", fontsize=8)
    fig.suptitle(f"Normalisation and resizing steps (sample {name})", fontsize=11)
    fig.tight_layout()
    out = ROOT / "results" / "milestone1" / "preprocessing" / "fig_1_1b_preprocessing_norm_resize.png"
    fig.savefig(out, dpi=200)
    print("written", out)


if __name__ == "__main__":
    main()
