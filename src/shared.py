import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import OxfordIIITPet

# Global Constants & Paths
SEED = 42
NUM_CLASSES = 37
VAL_RATIO = 0.20

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_FILE = DATA_DIR / "splits" / "splits.json"
RESULTS_DIR = ROOT_DIR / "results"


def load_splits() -> dict:
    """Auto-downloads dataset locally if missing, creates stratified splits once, and returns split dict."""
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trainval_ds = OxfordIIITPet(root=str(RAW_DIR), split="trainval", download=True)
    test_ds = OxfordIIITPet(root=str(RAW_DIR), split="test", download=True)

    if SPLITS_FILE.exists():
        with open(SPLITS_FILE, "r", encoding="utf-8") as f:
            splits = json.load(f)
    else:
        labels = np.array(trainval_ds._labels)
        indices = np.arange(len(trainval_ds))
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=SEED)
        train_idx, val_idx = next(splitter.split(indices, labels))

        splits = {
            "seed": SEED,
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "test_indices": list(range(len(test_ds))),
            "counts": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_ds)),
            },
            "classes": trainval_ds.classes,
        }
        with open(SPLITS_FILE, "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)
        print(f"Created & saved splits: {splits['counts']}")

    return splits


def get_datasets():
    """Returns (trainval_dataset, test_dataset, splits_dict) for any notebook."""
    splits = load_splits()
    trainval_ds = OxfordIIITPet(root=str(RAW_DIR), split="trainval", download=False)
    test_ds = OxfordIIITPet(root=str(RAW_DIR), split="test", download=False)
    return trainval_ds, test_ds, splits


if __name__ == "__main__":
    load_splits()
