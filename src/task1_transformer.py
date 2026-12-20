"""Swin-Tiny task pipeline for Milestone 2 Task 1.

The search phases use Validation only. Test data is opened only by the
explicit --final-test run, once a best validation checkpoint has been chosen.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet


SEED = 42
IMAGE_SIZE = 224
NUM_CLASSES = 37
BATCH_SIZE = 16
MAX_EPOCHS = 20
PATIENCE = 4
WEIGHT_DECAY = 0.01
BACKBONE = "swin_tiny_patch4_window7_224"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def repo_paths(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    splits_file = data_dir / "splits" / "splits.json"
    results_dir = root / "results" / "milestone2" / "classification" / "swin_tiny" / "runs"
    return data_dir, splits_file, results_dir


def load_locked_splits(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        splits = json.load(stream)
    if int(splits.get("seed", -1)) != SEED:
        raise ValueError(f"Expected the Milestone 1 seed {SEED} in {path}")
    counts = splits.get("counts", {})
    if (counts.get("train"), counts.get("val"), counts.get("test")) != (2944, 736, 3669):
        raise ValueError(f"Unexpected locked split counts: {counts}")
    return splits


class IndexedTransform(Dataset):
    """Apply a selected transform without changing the locked sample indices."""

    def __init__(self, base: Dataset, indices: list[int], transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image, label = self.base[self.indices[item]]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


def make_loaders(data_dir: Path, splits: dict, batch_size: int = BATCH_SIZE,
                 include_test: bool = False):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    raw_dir = data_dir / "raw"
    trainval = OxfordIIITPet(root=str(raw_dir), split="trainval", download=False)
    train_ds = IndexedTransform(trainval, splits["train_indices"], train_transform)
    val_ds = IndexedTransform(trainval, splits["val_indices"], eval_transform)
    loader_args = {"batch_size": batch_size, "num_workers": 0, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_args)
    test_loader = None
    if include_test:
        test = OxfordIIITPet(root=str(raw_dir), split="test", download=False)
        test_ds = IndexedTransform(test, splits["test_indices"], eval_transform)
        test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **loader_args)
    return train_loader, val_loader, test_loader, trainval.classes


class SwinPetClassifier(nn.Module):
    def __init__(self, config: dict, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=float(config["backbone_dropout"]),
            drop_path_rate=float(config["stochastic_depth"]),
        )
        feature_count = int(self.backbone.num_features)
        if config["head_type"] == "mlp":
            self.head = nn.Sequential(
                nn.Dropout(float(config["head_dropout"])),
                nn.Linear(feature_count, 512),
                nn.GELU(),
                nn.Dropout(float(config["head_dropout"])),
                nn.Linear(512, NUM_CLASSES),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(float(config["head_dropout"])),
                nn.Linear(feature_count, NUM_CLASSES),
            )

        for parameter in self.backbone.parameters():
            parameter.requires_grad = config["fine_tuning_scope"] == "full"
        if config["fine_tuning_scope"] == "last_stage":
            found_stage = False
            for name, parameter in self.backbone.named_parameters():
                if name.startswith("layers.3") or name.startswith("norm"):
                    parameter.requires_grad = True
                    found_stage = True
            if not found_stage:
                raise RuntimeError("Could not identify the final Swin stage for partial fine tuning")
        for parameter in self.head.parameters():
            parameter.requires_grad = True

    def forward(self, images):
        return self.head(self.backbone(images))


def sampled_configs(count: int, seed: int) -> list[dict]:
    """Random search over five model-specific hyperparameters.

    Shared settings (224px, batch 16, AdamW, weight decay 0.01, cross entropy,
    augmentation and early stopping) stay fixed across every trial.
    """
    rng = random.Random(seed)
    spaces = {
        "learning_rate": [1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4],
        "backbone_dropout": [0.0, 0.05, 0.1],
        "stochastic_depth": [0.0, 0.05, 0.1, 0.2],
        "fine_tuning_scope": ["full", "last_stage"],
        "head_type": ["linear", "mlp"],
        "head_dropout": [0.0, 0.1, 0.25],
    }
    candidates = []
    seen = set()
    while len(candidates) < count:
        config = {key: rng.choice(values) for key, values in spaces.items()}
        signature = tuple(config.items())
        if signature not in seen:
            seen.add(signature)
            candidates.append(config)
    return candidates


def classification_metrics(y_true: list[int], y_pred: list[int]) -> tuple[dict, np.ndarray]:
    truth = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (truth, pred), 1)
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"accuracy": float(tp.sum() / max(1, confusion.sum())),
            "macro_f1": float(f1.mean())}, confusion


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, np.ndarray]:
    model.eval()
    truth, predictions = [], []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(images)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    metrics, confusion = classification_metrics(truth, predictions)
    metrics["inference_ms_per_image"] = elapsed * 1000.0 / max(1, len(truth))
    return metrics, confusion


def train_trial(config: dict, trial: int, train_loader: DataLoader, val_loader: DataLoader,
                device: torch.device, results_dir: Path) -> dict:
    model = SwinPetClassifier(config).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(config["learning_rate"]), weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_f1, best_epoch, stale = -1.0, 0, 0
    best_path = results_dir / f"trial_{trial:02d}_best.pt"
    history = []
    started = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach()) * len(labels)
            seen += len(labels)

        val_metrics, _ = evaluate(model, val_loader, device)
        row = {"trial": trial, "epoch": epoch, "train_loss": running_loss / max(1, seen), **val_metrics}
        history.append(row)
        print(f"trial={trial:02d} epoch={epoch:02d} loss={row['train_loss']:.4f} "
              f"val_macro_f1={val_metrics['macro_f1']:.4f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            stale = 0
            torch.save({"model_state": model.state_dict(), "config": config,
                        "trial": trial, "epoch": epoch, "val_metrics": val_metrics}, best_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    elapsed = time.perf_counter() - started
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val_metrics, val_confusion = evaluate(model, val_loader, device)
    checkpoint["val_metrics"] = val_metrics
    checkpoint["training_time_seconds"] = elapsed
    checkpoint["parameter_count"] = sum(p.numel() for p in model.parameters())
    checkpoint["trainable_parameter_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.save(checkpoint, best_path)
    return {"trial": trial, "config": config, "best_epoch": best_epoch,
            "epochs_ran": len(history), "training_time_seconds": elapsed,
            "val_metrics": val_metrics, "val_confusion": val_confusion,
            "checkpoint": best_path, "history": history}


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_knn(root: Path, split: str) -> tuple[dict, np.ndarray] | None:
    """Evaluate the Milestone 1 frozen Swin embedding K-NN reference on VAL."""
    if split != "val":
        raise ValueError("K-NN TEST results must be reused from Milestone 1, not recomputed")
    from src.knn import pairwise_distances, predict_from_distances, classification_metrics as knn_metrics
    feature_dir = root / "features" / "backbone"
    names = {"train": ("X_backbone_train.npy", "y_train.npy"),
             "val": ("X_backbone_val.npy", "y_val.npy")}
    if not all((feature_dir / name).exists() for name in names["train"] + names["val"]):
        return None
    x_train = np.load(feature_dir / names["train"][0], mmap_mode="r")
    y_train = np.load(feature_dir / names["train"][1])
    x_query = np.load(feature_dir / names[split][0], mmap_mode="r")
    y_query = np.load(feature_dir / names[split][1])
    started = time.perf_counter()
    distances = pairwise_distances(x_train, x_query, metric="cosine")
    pred = predict_from_distances(distances, y_train, k=5)
    elapsed = time.perf_counter() - started
    accuracy, macro_f1, labels, confusion = knn_metrics(y_query, pred)
    feature_bytes = sum((feature_dir / filename).stat().st_size for filename in names["train"])
    return {"accuracy": accuracy, "macro_f1": macro_f1,
            "inference_ms_per_image": elapsed * 1000.0 / max(1, len(y_query)),
            "parameters": 0, "model_size_mb": feature_bytes / (1024 ** 2),
            "training_time_seconds": 0.0, "k": 5, "distance": "cosine"}, confusion


def load_m1_knn_test_reference(root: Path, results_dir: Path) -> dict | None:
    """Reuse already-recorded Milestone 1 TEST metrics; do not evaluate TEST again."""
    metrics_path = root / "results" / "milestone1" / "knn" / "task7_final_metrics.csv"
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    row = next((r for r in rows if r.get("feature_set") == "backbone"
                and r.get("classifier") == "K-NN" and r.get("k") == "5"
                and r.get("metric") == "cosine"), None)
    if row is None:
        return None
    feature_dir = root / "features" / "backbone"
    feature_bytes = sum((feature_dir / name).stat().st_size
                        for name in ("X_backbone_train.npy", "y_train.npy")
                        if (feature_dir / name).exists())
    inference_ms = None
    cost_path = root / "results" / "milestone1" / "cost" / "task8_cost_table.csv"
    if cost_path.exists():
        with cost_path.open("r", newline="", encoding="utf-8") as stream:
            cost_rows = list(csv.DictReader(stream))
        cost = next((r for r in cost_rows if r.get("feature_set") == "backbone"
                     and r.get("k") == "5" and r.get("distance") == "cosine"
                     and r.get("record_type") == "task7_knn"), None)
        if cost and cost.get("prediction_ms_per_image"):
            inference_ms = float(cost["prediction_ms_per_image"])
    confusion_path = root / "results" / "milestone1" / "knn" / "task7_confusion_backbone_knn.csv"
    if confusion_path.exists():
        shutil.copy2(confusion_path, results_dir / "knn_test_confusion_from_m1.csv")
    return {"accuracy": float(row["test_accuracy"]),
            "macro_f1": float(row["test_macro_f1"]),
            "inference_ms_per_image": inference_ms,
            "parameters": 0,
            "model_size_mb": feature_bytes / (1024 ** 2),
            "training_time_seconds": 0.0,
            "k": 5, "distance": "cosine",
            "source": "existing Milestone 1 TEST report; not reevaluated"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=("classifier", "random-search"), default="classifier")
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--start-trial", type=int, default=1,
                        help="Resume the seeded search at a specific trial number.")
    parser.add_argument("--final-test", action="store_true",
                        help="Evaluate the selected checkpoint and K-NN on TEST once, after tuning is complete.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    data_dir, splits_file, results_dir = repo_paths(root)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; test data will not be loaded during search", flush=True)

    if args.final_test:
        final_report = results_dir / "test_metrics_once.json"
        if final_report.exists():
            raise RuntimeError(f"TEST was already evaluated; refusing to run it again: {final_report}")
        checkpoint_path = args.checkpoint or (results_dir / "best_transformer.pt")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No selected checkpoint found: {checkpoint_path}")
        splits = load_locked_splits(splits_file)
        _, _, test_loader, class_names = make_loaders(data_dir, splits, include_test=True)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = SwinPetClassifier(checkpoint["config"], pretrained=False).to(device)
        model.load_state_dict(checkpoint["model_state"])
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        transformer_metrics, transformer_cm = evaluate(model, test_loader, device)
        knn_result = load_m1_knn_test_reference(root, results_dir)
        model_bytes = checkpoint_path.stat().st_size
        report = {"split": "test", "seed": SEED, "checkpoint": str(checkpoint_path),
                  "transformer": {**transformer_metrics, "parameters": total_params,
                                  "trainable_parameters": trainable_params,
                                  "training_time_seconds": checkpoint.get("training_time_seconds"),
                                  "model_size_mb": model_bytes / (1024 ** 2)},
                  "knn_m1_swin_k5_cosine": knn_result}
        with final_report.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        np.savetxt(results_dir / "transformer_test_confusion.csv", transformer_cm,
                   delimiter=",", fmt="%d", header=",".join(class_names), comments="")
        print(json.dumps(report, indent=2), flush=True)
        return

    splits = load_locked_splits(splits_file)
    if args.mode == "classifier":
        trial_count = 8 if args.max_trials is None else args.max_trials
        if not 1 <= trial_count <= 8:
            raise ValueError("Classifier tuning is limited to 8 Validation trials")
    else:
        trial_count = 30 if args.max_trials is None else args.max_trials
        if not 1 <= trial_count <= 30:
            raise ValueError("Best-model random search is limited to 30 Validation trials")
    if not 1 <= args.start_trial <= trial_count:
        raise ValueError(f"--start-trial must be between 1 and {trial_count}")

    seed_everything()
    train_loader, val_loader, _, class_names = make_loaders(data_dir, splits)
    knn_val = run_knn(root, "val")
    if knn_val is not None:
        print(f"M1 Swin K-NN VAL: k=5 cosine accuracy={knn_val[0]['accuracy']:.4f} "
              f"macro_f1={knn_val[0]['macro_f1']:.4f}", flush=True)
    configs = sampled_configs(trial_count, SEED + (1000 if args.mode == "random-search" else 0))
    configs = configs[args.start_trial - 1:]
    trial_rows, histories = [], []
    global_path = results_dir / "best_transformer.pt"
    if args.start_trial > 1:
        if args.mode == "classifier":
            for previous_trial in range(1, args.start_trial):
                previous_path = results_dir / f"trial_{previous_trial:02d}_best.pt"
                if not previous_path.exists():
                    raise FileNotFoundError(f"Cannot resume; missing {previous_path}")
                previous = torch.load(previous_path, map_location="cpu", weights_only=False)
                trial_rows.append({"trial": previous_trial, **previous["config"],
                                   "best_epoch": previous.get("epoch"),
                                   "epochs_ran": previous.get("epochs_ran"),
                                   "training_time_seconds": previous.get("training_time_seconds"),
                                   **{f"val_{k}": v for k, v in previous.get("val_metrics", {}).items()}})
        else:
            prior_csv = results_dir / f"{args.mode}_trials.csv"
            if not prior_csv.exists():
                raise FileNotFoundError(f"Cannot resume random search; missing {prior_csv}")
            with prior_csv.open("r", newline="", encoding="utf-8") as stream:
                trial_rows = [row for row in csv.DictReader(stream)
                              if int(row["trial"]) < args.start_trial]
            prior_history = results_dir / f"{args.mode}_histories.csv"
            if prior_history.exists():
                with prior_history.open("r", newline="", encoding="utf-8") as stream:
                    histories = [row for row in csv.DictReader(stream)
                                 if int(row["trial"]) < args.start_trial]
        if len(trial_rows) != args.start_trial - 1:
            raise RuntimeError("Resume checkpoint/log count does not match --start-trial")
    save_csv(results_dir / f"{args.mode}_trials.csv", trial_rows)
    global_best = -1.0
    if global_path.exists():
        previous = torch.load(global_path, map_location="cpu", weights_only=False)
        global_best = float(previous.get("val_metrics", {}).get("macro_f1", -1.0))
    for trial, config in enumerate(configs, start=args.start_trial):
        result = train_trial(config, trial, train_loader, val_loader, device, results_dir)
        row = {"trial": trial, **config, "best_epoch": result["best_epoch"],
               "epochs_ran": result["epochs_ran"], "training_time_seconds": result["training_time_seconds"],
               **{f"val_{k}": v for k, v in result["val_metrics"].items()}}
        trial_rows.append(row)
        histories.extend(result["history"])
        if result["val_metrics"]["macro_f1"] > global_best:
            global_best = result["val_metrics"]["macro_f1"]
            shutil.copy2(result["checkpoint"], global_path)
            np.savetxt(results_dir / "best_transformer_val_confusion.csv",
                       result["val_confusion"], delimiter=",", fmt="%d",
                       header=",".join(class_names), comments="")
        save_csv(results_dir / f"{args.mode}_trials.csv", trial_rows)
        save_csv(results_dir / f"{args.mode}_histories.csv", histories)
    selected = torch.load(global_path, map_location="cpu", weights_only=False)
    comparison = [{"model": "Swin-Tiny fine-tuned",
                   "val_accuracy": selected["val_metrics"]["accuracy"],
                   "val_macro_f1": selected["val_metrics"]["macro_f1"]}]
    if knn_val is not None:
        comparison.append({"model": "Milestone 1 Swin K-NN (k=5, cosine)",
                           "val_accuracy": knn_val[0]["accuracy"],
                           "val_macro_f1": knn_val[0]["macro_f1"]})
        np.savetxt(results_dir / "knn_val_confusion.csv", knn_val[1], delimiter=",", fmt="%d")
    save_csv(results_dir / "val_model_comparison.csv", comparison)
    print(f"Selected checkpoint by VAL macro-F1: {global_path} ({global_best:.4f})", flush=True)
    print("TEST was not loaded or evaluated. Run --final-test once after all tuning is complete.", flush=True)


if __name__ == "__main__":
    main()
