#!/usr/bin/env python3
"""Build the clean Milestone 2 Task 2 semantic-segmentation notebook.

Run from the repository root:
    python scripts/milestone2/build_m2_semantic_notebook.py

The script writes notebooks/09_m2_semantic_segmentation.ipynb and does not
execute training. Training is performed by running the notebook cells.
"""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = REPO_ROOT / "notebooks" / "09_m2_semantic_segmentation.ipynb"
CELL_COUNTER = 0

def next_cell_id() -> str:
    global CELL_COUNTER
    CELL_COUNTER += 1
    return f"m2-semantic-{CELL_COUNTER:02d}"

def markdown(source: str) -> dict:
    return {
        "id": next_cell_id(),
        "cell_type": "markdown",
        "metadata": {},
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "id": next_cell_id(),
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
    }


cells = [
    markdown(r"""
    # Milestone 2 - Task 2: Semantic Segmentation

    **CSE480: Machine Vision | Ain Shams University | Fall 2026**  
    **Student:** Mohammed Ashraf (23P0402)  
    **Dataset:** Oxford-IIIT Pet | **Input:** 256 x 256 RGB | **Output:** 3-class trimap

    ## Notebook objectives

    1. Reuse the exact Milestone 1 TRAIN / VAL / TEST split from `src.shared.load_splits()`.
    2. Convert the Oxford-IIIT Pet trimap into three integer classes: `0=Background`, `1=Pet`, `2=Border`.
    3. Resize RGB images with bilinear interpolation and masks with nearest-neighbour interpolation.
    4. Train a U-Net with an ImageNet-pretrained ResNet-34 encoder using pixel-wise cross-entropy.
    5. Select the learning rate and effective epoch on VAL only; evaluate the selected model on TEST once.
    6. Report mIoU, per-class IoU, pixel accuracy, training time, inference latency, parameter count, and qualitative predictions.
    7. Export per-image TEST Pet IoU and the exact TEST index order for the later instance-segmentation comparison.

    > **Evaluation rule:** do not use TEST metrics to tune, select, or modify the model. The TEST section is a final report only.
    """),

    markdown(r"""
    ## 1. Environment, imports, and reproducibility

    **Purpose:** import the existing project dependencies, detect the compute device, and establish one reproducible seed. This notebook intentionally does not upgrade PyTorch or torchvision automatically; install the repository requirements in the active environment first.

    From the repository root, run `pip install -r requirements.txt` if the dependencies are not installed.
    """),
    code(r"""
    import os
    import sys
    import json
    import time
    import random
    import hashlib
    import platform
    from pathlib import Path
    from collections import OrderedDict

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import torchvision
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    from torchvision.datasets import OxfordIIITPet

    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation-models-pytorch is required. From the repository root run: "
            "pip install -r requirements.txt"
        ) from exc

    SEED = 42
    IMG_SIZE = (256, 256)
    NUM_CLASSES = 3
    CLASS_NAMES = ["Background", "Pet", "Border"]
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0 if os.name == "nt" else min(2, os.cpu_count() or 1)
    PIN_MEMORY = DEVICE.type == "cuda"

    def seed_everything(seed: int = SEED) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    seed_everything(SEED)

    print(f"Python       : {platform.python_version()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Torchvision  : {torchvision.__version__}")
    print(f"SMP          : {smp.__version__}")
    print(f"Device       : {DEVICE}")
    print(f"Workers      : {NUM_WORKERS}")
    if DEVICE.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        print(f"CUDA runtime : {torch.version.cuda}")
    """),

    markdown(r"""
    ## 2. Locate the repository and restore the canonical Milestone 1 splits

    **Purpose:** locate the repository root and call the repository's own `src.shared.load_splits()` function. This is important: independently regenerating the split can change sample membership even when the seed is still 42.

    Expected split sizes are TRAIN=2,944, VAL=736, and TEST=3,669. The first two subsets are partitions of the official `trainval` split; TEST is the official test split.
    """),
    code(r"""
    REPO_URL = "https://github.com/MohamedElkhateb05/Dog-Cat_Classification-.git"
    REPO_NAME = "Dog-Cat_Classification-"

    def locate_repo(start: Path = Path.cwd()) -> Path:
        start = start.resolve()
        for candidate in (start, *start.parents):
            if (candidate / "src" / "shared.py").is_file():
                return candidate

        clone_path = start / REPO_NAME
        if not clone_path.exists():
            import subprocess
            subprocess.check_call(["git", "clone", REPO_URL, str(clone_path)])
        if not (clone_path / "src" / "shared.py").is_file():
            raise FileNotFoundError(f"Repository clone is incomplete: {clone_path}")
        return clone_path.resolve()

    REPO_ROOT = locate_repo()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.shared import load_splits, RAW_DIR, RESULTS_DIR as RESULTS_ROOT
    RESULTS_DIR = RESULTS_ROOT / "milestone2" / "semantic"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.json"
    FIGURES_DIR = RESULTS_DIR / "figures"
    CKPT_DIR = REPO_ROOT / "checkpoints"
    for folder in (RESULTS_DIR, FIGURES_DIR, CKPT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    splits = load_splits()  # canonical project implementation; creates the file only if absent
    train_indices = [int(i) for i in splits["train_indices"]]
    val_indices = [int(i) for i in splits["val_indices"]]
    test_indices = [int(i) for i in splits["test_indices"]]

    assert splits.get("seed") == SEED, f"Expected split seed {SEED}; found {splits.get('seed')}"
    assert len(train_indices) == 2944, f"Unexpected TRAIN count: {len(train_indices)}"
    assert len(val_indices) == 736, f"Unexpected VAL count: {len(val_indices)}"
    assert len(test_indices) == 3669, f"Unexpected TEST count: {len(test_indices)}"
    assert set(train_indices).isdisjoint(val_indices), "TRAIN and VAL overlap"
    assert len(set(train_indices)) == len(train_indices), "Duplicate TRAIN indices"
    assert len(set(val_indices)) == len(val_indices), "Duplicate VAL indices"
    assert len(set(test_indices)) == len(test_indices), "Duplicate TEST indices"

    split_audit = {
        "seed": SEED,
        "train_count": len(train_indices),
        "val_count": len(val_indices),
        "test_count": len(test_indices),
        "trainval_partition_disjoint": set(train_indices).isdisjoint(val_indices),
        "test_source": "official Oxford-IIIT Pet test split",
        "splits_path": str(SPLITS_PATH.relative_to(REPO_ROOT)),
        "splits_sha256": hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(),
    }
    with open(RESULTS_DIR / "m2_semantic_split_audit.json", "w", encoding="utf-8") as f:
        json.dump(split_audit, f, indent=2)

    print("Repository:", REPO_ROOT)
    print("Split counts:", {"train": len(train_indices), "val": len(val_indices), "test": len(test_indices)})
    print("Split SHA-256:", split_audit["splits_sha256"])
    """),

    markdown(r"""
    ## 3. Load Oxford-IIIT Pet trimaps and verify the raw labels

    The torchvision dataset returns each segmentation target as a PIL trimap. The original pixel values are:

    | Raw trimap value | Meaning | Model class ID |
    |---:|---|---:|
    | 1 | Pet | 1 |
    | 2 | Background | 0 |
    | 3 | Border / outline | 2 |

    We use this explicit mapping so that PyTorch `CrossEntropyLoss` receives integer class indices in the range `[0, 2]`.
    """),
    code(r"""
    trainval_seg_base = OxfordIIITPet(
        root=str(RAW_DIR), split="trainval", target_types="segmentation", download=False
    )
    test_seg_base = OxfordIIITPet(
        root=str(RAW_DIR), split="test", target_types="segmentation", download=False
    )

    assert max(train_indices + val_indices) < len(trainval_seg_base)
    assert max(test_indices) < len(test_seg_base)

    RAW_TO_CLASS = {1: 1, 2: 0, 3: 2}
    PALETTE = np.array(
        [
            [35, 35, 45],    # Background
            [70, 170, 95],   # Pet
            [245, 185, 55],  # Border
        ],
        dtype=np.uint8,
    )

    def encode_trimap(mask_pil) -> np.ndarray:
        raw = np.asarray(mask_pil, dtype=np.uint8)
        values = set(np.unique(raw).tolist())
        unexpected = values.difference(RAW_TO_CLASS)
        if unexpected:
            raise ValueError(f"Unexpected raw trimap values: {sorted(unexpected)}")
        encoded = np.empty(raw.shape, dtype=np.uint8)
        for raw_value, class_id in RAW_TO_CLASS.items():
            encoded[raw == raw_value] = class_id
        return encoded

    # Inspect several unresized masks before constructing the full data pipeline.
    inspection_positions = [0, min(10, len(trainval_seg_base) - 1), min(100, len(trainval_seg_base) - 1)]
    for position in inspection_positions:
        image_pil, mask_pil = trainval_seg_base[position]
        print(
            f"TRAINVAL[{position}] | image={image_pil.size} | mask={mask_pil.size} | "
            f"raw labels={np.unique(np.asarray(mask_pil)).tolist()}"
        )

    print("Raw-to-model mapping:", RAW_TO_CLASS)
    """),

    markdown(r"""
    ## 4. Dataset class and synchronized preprocessing

    **Image processing:** resize to 256 x 256 using bilinear interpolation, convert to a 3-channel float tensor, then apply ImageNet mean and standard-deviation normalization.

    **Mask processing:** resize using nearest-neighbour interpolation, map labels to `{0,1,2}`, and return a `torch.long` tensor of shape `(256,256)`. Nearest-neighbour interpolation is mandatory for categorical labels because it does not create artificial intermediate class IDs.

    **Augmentation:** random horizontal flip is applied to TRAIN images and masks together. VAL and TEST are deterministic and receive no augmentation.
    """),
    code(r"""
    class PetSemanticDataset(Dataset):
        def __init__(self, base_dataset, indices, img_size=IMG_SIZE, augment=False):
            self.base_dataset = base_dataset
            self.indices = list(indices)
            self.img_size = tuple(img_size)
            self.augment = bool(augment)

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, position):
            image_pil, mask_pil = self.base_dataset[self.indices[position]]
            image_pil = image_pil.convert("RGB")

            image_pil = TF.resize(
                image_pil,
                list(self.img_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask_pil = TF.resize(
                mask_pil,
                list(self.img_size),
                interpolation=InterpolationMode.NEAREST,
            )

            if self.augment and torch.rand(()) < 0.5:
                image_pil = TF.hflip(image_pil)
                mask_pil = TF.hflip(mask_pil)

            image = TF.to_tensor(image_pil)
            image = TF.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
            mask = torch.from_numpy(encode_trimap(mask_pil).astype(np.int64, copy=False))

            if image.shape != (3, IMG_SIZE[0], IMG_SIZE[1]):
                raise RuntimeError(f"Unexpected image tensor shape: {tuple(image.shape)}")
            if mask.shape != IMG_SIZE:
                raise RuntimeError(f"Unexpected mask shape: {tuple(mask.shape)}")
            if mask.dtype != torch.long:
                raise RuntimeError(f"Mask dtype must be torch.long, got {mask.dtype}")
            if int(mask.min()) < 0 or int(mask.max()) >= NUM_CLASSES:
                raise RuntimeError("Encoded mask contains an invalid class ID")
            return image, mask

    train_dataset = PetSemanticDataset(trainval_seg_base, train_indices, augment=True)
    val_dataset = PetSemanticDataset(trainval_seg_base, val_indices, augment=False)
    test_dataset = PetSemanticDataset(test_seg_base, test_indices, augment=False)

    sample_image, sample_mask = train_dataset[0]
    print("Image tensor:", tuple(sample_image.shape), sample_image.dtype)
    print("Mask tensor :", tuple(sample_mask.shape), sample_mask.dtype)
    print("Mask classes:", torch.unique(sample_mask).tolist())
    """),

    markdown(r"""
    ## 5. Visual inspection and pixel-class distribution

    This quality-control step confirms that resizing and label conversion preserve the trimap structure. TRAIN and VAL pixel distributions are recorded because a dominant background class can make pixel accuracy appear stronger than the overlap quality of the smaller pet and border regions. TEST labels are not inspected in this diagnostic step.
    """),
    code(r"""
    def denormalize_image(image_tensor):
        mean = torch.tensor(IMAGENET_MEAN, dtype=image_tensor.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=image_tensor.dtype).view(3, 1, 1)
        return (image_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for col, position in enumerate([0, min(25, len(train_dataset)-1), min(100, len(train_dataset)-1)]):
        image_tensor, mask_tensor = train_dataset[position]
        axes[0, col].imshow(denormalize_image(image_tensor))
        axes[0, col].set_title(f"TRAIN image #{position}")
        axes[0, col].axis("off")
        axes[1, col].imshow(PALETTE[mask_tensor.numpy()])
        axes[1, col].set_title("Encoded trimap")
        axes[1, col].axis("off")
    fig.legend(
        handles=[mpatches.Patch(color=PALETTE[i] / 255.0, label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)],
        loc="lower center", ncol=3, frameon=False,
    )
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.show()

    def pixel_counts(dataset, max_images=None):
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        n = len(dataset) if max_images is None else min(len(dataset), max_images)
        for i in range(n):
            _, mask = dataset[i]
            counts += np.bincount(mask.numpy().ravel(), minlength=NUM_CLASSES)
        return counts

    pixel_distribution = []
    for split_name, dataset in (("TRAIN", train_dataset), ("VAL", val_dataset)):
        counts = pixel_counts(dataset)
        total = int(counts.sum())
        for class_id, class_name in enumerate(CLASS_NAMES):
            pixel_distribution.append({
                "Split": split_name,
                "Class ID": class_id,
                "Class": class_name,
                "Pixels": int(counts[class_id]),
                "Pixel Share (%)": 100.0 * counts[class_id] / max(total, 1),
            })

    pixel_distribution_df = pd.DataFrame(pixel_distribution)
    display(pixel_distribution_df)
    pixel_distribution_df.to_csv(RESULTS_DIR / "m2_semantic_pixel_distribution.csv", index=False)
    """),

    markdown(r"""
    ## 6. DataLoaders

    TRAIN is shuffled and augmented. VAL and TEST are not shuffled and are not augmented. A dedicated generator and worker seeding make the data order reproducible. The TEST loader retains the canonical official-test order so its per-image outputs can be aligned with Task 3.
    """),
    code(r"""
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    BATCH_SIZE = 8  # conservative default for 256x256 U-Net training; increase only after checking GPU memory
    loader_common = {
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "worker_init_fn": seed_worker,
        "persistent_workers": NUM_WORKERS > 0,
    }

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=train_generator,
        drop_last=False, **loader_common,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, **loader_common,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, **loader_common,
    )

    print(f"Batches: TRAIN={len(train_loader)}, VAL={len(val_loader)}, TEST={len(test_loader)}")
    """),

    markdown(r"""
    ## 7. U-Net with ImageNet-pretrained ResNet-34 encoder

    **Architecture:** the ResNet-34 encoder extracts hierarchical features. U-Net decoder stages progressively upsample deep features and concatenate corresponding encoder skip features to recover spatial detail. A final convolution produces three logits per pixel.

    - Input: `(B, 3, 256, 256)`
    - Output logits: `(B, 3, 256, 256)`
    - Encoder: ResNet-34 initialized with ImageNet weights
    - Decoder: U-Net decoder, trained from its default initialization
    - Trainability: encoder and decoder are fine-tuned end-to-end
    - Activation: none in the model head; cross-entropy consumes raw logits
    """),
    code(r"""
    ARCHITECTURE_NAME = "U-Net (ResNet-34 ImageNet-pretrained encoder)"
    ENCODER_NAME = "resnet34"

    def build_segmentation_model():
        return smp.Unet(
            encoder_name=ENCODER_NAME,
            encoder_weights="imagenet",
            in_channels=3,
            classes=NUM_CLASSES,
            activation=None,
        )

    model = build_segmentation_model().to(DEVICE)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    parameter_size_mib = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    ) / (1024 ** 2)

    with torch.no_grad():
        dummy_logits = model(sample_image.unsqueeze(0).to(DEVICE))
    assert tuple(dummy_logits.shape) == (1, NUM_CLASSES, IMG_SIZE[0], IMG_SIZE[1]), (
        f"Expected (1,3,256,256) logits, got {tuple(dummy_logits.shape)}"
    )

    print("Architecture      :", ARCHITECTURE_NAME)
    print(f"Total parameters  : {total_params:,}")
    print(f"Trainable params  : {trainable_params:,}")
    print(f"Parameter memory  : {parameter_size_mib:.2f} MiB (float storage only)")
    print("Input / output    :", tuple(sample_image.unsqueeze(0).shape), "->", tuple(dummy_logits.shape))
    del dummy_logits, model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    """),

    markdown(r"""
    ## 8. Segmentation metrics

    The confusion matrix is accumulated over **all pixels in the complete split** before calculating metrics. This avoids bias from averaging batch-level IoUs.

    For class `c`:

    `IoU_c = TP_c / (TP_c + FP_c + FN_c)`

    `mIoU = (IoU_background + IoU_pet + IoU_border) / 3`

    `Pixel accuracy = (sum of diagonal confusion-matrix entries) / (total number of pixels)`

    All reported overlap metrics and pixel accuracy are expressed as percentages. If a class has zero union in a split, its IoU is reported as zero and remains part of the three-class mean; this convention is explicit and reproducible.
    """),
    code(r"""
    @torch.no_grad()
    def evaluate_segmentation(model, loader, criterion, device, return_per_image_pet_iou=False):
        model.eval()
        confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        total_loss = 0.0
        total_images = 0
        per_image_pet_iou = []

        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)

            if logits.shape[-2:] != masks.shape[-2:]:
                raise RuntimeError(f"Logit/mask spatial mismatch: {logits.shape} vs {masks.shape}")
            loss = criterion(logits, masks)
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_images += batch_size

            predictions = torch.argmax(logits, dim=1)
            encoded = (NUM_CLASSES * masks + predictions).reshape(-1)
            batch_confusion = torch.bincount(
                encoded, minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES)
            confusion += batch_confusion.cpu().numpy()

            if return_per_image_pet_iou:
                pred_np = predictions.cpu().numpy()
                mask_np = masks.cpu().numpy()
                for pred_mask, true_mask in zip(pred_np, mask_np):
                    intersection = np.logical_and(pred_mask == 1, true_mask == 1).sum()
                    union = np.logical_or(pred_mask == 1, true_mask == 1).sum()
                    per_image_pet_iou.append(float(intersection / union) if union else 0.0)

        true_positive = np.diag(confusion).astype(np.float64)
        false_positive = confusion.sum(axis=0) - true_positive
        false_negative = confusion.sum(axis=1) - true_positive
        union = true_positive + false_positive + false_negative
        class_iou = np.divide(
            true_positive, union,
            out=np.zeros(NUM_CLASSES, dtype=np.float64),
            where=union > 0,
        )
        pixel_accuracy = true_positive.sum() / max(confusion.sum(), 1)

        metrics = {
            "loss": total_loss / max(total_images, 1),
            "miou": float(class_iou.mean() * 100.0),
            "iou_background": float(class_iou[0] * 100.0),
            "iou_pet": float(class_iou[1] * 100.0),
            "iou_border": float(class_iou[2] * 100.0),
            "pixel_accuracy": float(pixel_accuracy * 100.0),
            "confusion_matrix": confusion,
        }
        if return_per_image_pet_iou:
            metrics["per_image_pet_iou"] = np.asarray(per_image_pet_iou, dtype=np.float32)
        return metrics

    criterion = nn.CrossEntropyLoss()
    """),

    markdown(r"""
    ## 9. Empirical learning-rate range test and VAL-based selection

    The learning rate is **not hard-coded as a single guessed value**. First, a short learning-rate range test increases AdamW's learning rate exponentially over 100 TRAIN mini-batches. It records smoothed training cross-entropy and stops if the loss becomes non-finite or rises sharply. The rate associated with the steepest loss reduction is used as an anchor, capped at half the last stable tested rate.

    We then run three controlled VAL trials at **0.5x, 1x, and 2x the anchor rate**. All trials use the same initialization seed, architecture, optimizer, weight decay, batch size, maximum epochs, scheduler, and early-stopping rule. The doubled rate is therefore explicitly tested, not assumed to be safe. The final choice is the trial with the highest best-checkpoint VAL mIoU, provided the run remains numerically stable.

    Important: a learning rate cannot be guaranteed to converge merely by doubling it. The range test supplies a data-driven starting bracket; VAL performance and the loss curves decide the selected value. If 2x is unstable or performs worse, the lower rate is selected. The LR range test uses TRAIN only; model selection uses VAL only; TEST remains untouched until the final evaluation.

    - Range test: `1e-6` to `3e-3`, at most 100 TRAIN updates
    - Optimizer: AdamW, weight decay `1e-4`
    - Candidate rates: `0.5x`, `1x`, `2x` the estimated safe anchor
    - Maximum epochs per candidate: 15
    - Early-stopping patience: 4 epochs without VAL mIoU improvement
    - Scheduler: cosine annealing to `1e-6`
    - Gradient clipping: global norm `5.0`
    - Selection criterion: best VAL mIoU
    """),
    code(r"""
    WEIGHT_DECAY = 1e-4
    MAX_EPOCHS = 15
    EARLY_STOPPING_PATIENCE = 4
    LR_RANGE_START = 1e-6
    LR_RANGE_END = 3e-3
    LR_RANGE_STEPS = 100
    DEFAULT_LR_IF_RANGE_TEST_IS_UNINFORMATIVE = 3e-4
    GRAD_CLIP_NORM = 5.0

    def run_learning_rate_range_test(
        start_lr=LR_RANGE_START, end_lr=LR_RANGE_END, num_steps=LR_RANGE_STEPS
    ):
        # Estimate a useful LR region using a disposable model and TRAIN batches.
        seed_everything(SEED)
        probe_model = build_segmentation_model().to(DEVICE)
        probe_optimizer = torch.optim.AdamW(
            probe_model.parameters(), lr=start_lr, weight_decay=WEIGHT_DECAY
        )
        probe_criterion = nn.CrossEntropyLoss()
        train_iterator = iter(train_loader)
        beta = 0.98
        moving_loss = 0.0
        best_smoothed_loss = float("inf")
        lr_values, raw_losses, smoothed_losses = [], [], []
        diverged = False
        last_stable_lr = start_lr

        for step in range(num_steps):
            exponent = step / max(num_steps - 1, 1)
            current_lr = start_lr * (end_lr / start_lr) ** exponent
            for group in probe_optimizer.param_groups:
                group["lr"] = current_lr

            try:
                images, masks = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                images, masks = next(train_iterator)

            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            probe_optimizer.zero_grad(set_to_none=True)
            logits = probe_model(images)
            loss = probe_criterion(logits, masks)

            if not torch.isfinite(loss):
                diverged = True
                print(f"LR range test stopped: non-finite loss at lr={current_lr:.3e}")
                break

            raw_value = float(loss.detach().item())
            moving_loss = beta * moving_loss + (1.0 - beta) * raw_value
            smoothed = moving_loss / (1.0 - beta ** (step + 1))
            if smoothed > 4.0 * best_smoothed_loss and step > 10:
                diverged = True
                print(f"LR range test stopped: loss rose sharply near lr={current_lr:.3e}")
                break

            lr_values.append(current_lr)
            raw_losses.append(raw_value)
            smoothed_losses.append(smoothed)
            last_stable_lr = current_lr
            best_smoothed_loss = min(best_smoothed_loss, smoothed)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe_model.parameters(), GRAD_CLIP_NORM)
            probe_optimizer.step()

        del probe_model, probe_optimizer
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if len(lr_values) < 12:
            anchor_lr = min(DEFAULT_LR_IF_RANGE_TEST_IS_UNINFORMATIVE, last_stable_lr / 2.0)
            anchor_lr = float(max(anchor_lr, start_lr))
            steepest_lr = None
            print(
                "Warning: fewer than 12 stable LR-range observations. "
                f"Using a conservative fallback capped by the observed stable range: {anchor_lr:.3e}."
            )
        else:
            x = np.log(np.asarray(lr_values, dtype=np.float64))
            y = np.asarray(smoothed_losses, dtype=np.float64)
            slopes = np.gradient(y, x)
            left = min(5, len(slopes) - 1)
            right = max(left + 1, len(slopes) - 3)
            local_index = int(np.argmin(slopes[left:right])) + left
            steepest_lr = float(lr_values[local_index])
            # Stay at least 2x below the last empirically stable LR.
            anchor_lr = min(steepest_lr, last_stable_lr / 2.0)
            anchor_lr = float(np.clip(anchor_lr, 1e-6, end_lr / 2.0))

        proposed = [anchor_lr / 2.0, anchor_lr, min(anchor_lr * 2.0, last_stable_lr)]
        learning_rates = []
        for value in proposed:
            value = float(max(value, 1e-6))
            if not any(np.isclose(value, old, rtol=1e-6, atol=1e-12) for old in learning_rates):
                learning_rates.append(value)

        range_df = pd.DataFrame({
            "Step": np.arange(1, len(lr_values) + 1),
            "Learning Rate": lr_values,
            "Train CE": raw_losses,
            "Smoothed Train CE": smoothed_losses,
        })
        range_df.to_csv(RESULTS_DIR / "m2_semantic_lr_range_test.csv", index=False)

        plt.figure(figsize=(8, 5))
        if len(lr_values):
            plt.plot(lr_values, smoothed_losses, marker=".", linewidth=1.5, label="Smoothed TRAIN CE")
            for candidate in learning_rates:
                plt.axvline(candidate, linestyle="--", alpha=0.7, label=f"Candidate {candidate:.2e}")
            plt.xscale("log")
            plt.xlabel("Learning rate (log scale)")
            plt.ylabel("Smoothed training cross-entropy")
            plt.title("Learning-rate range test")
            plt.grid(True, which="both", alpha=0.25)
            plt.legend()
        else:
            plt.text(0.5, 0.5, "No valid LR-range observations", ha="center", va="center")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "fig_m2_semantic_lr_range_test.png", dpi=200)
        plt.show()

        info = {
            "anchor_learning_rate": anchor_lr,
            "steepest_descent_learning_rate": steepest_lr,
            "last_stable_learning_rate": last_stable_lr,
            "divergence_detected": diverged,
            "updates_completed": len(lr_values),
            "candidate_learning_rates": learning_rates,
        }
        print("LR range-test summary:", info)
        return learning_rates, info, range_df

    LEARNING_RATES, lr_range_info, lr_range_df = run_learning_rate_range_test()

    def run_trial(learning_rate, trial_number):
        seed_everything(SEED)
        generator = torch.Generator().manual_seed(SEED)
        trial_train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
            drop_last=False, **loader_common,
        )

        trial_model = build_segmentation_model().to(DEVICE)
        trial_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            trial_model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
        )

        history = {
            "train_loss": [], "val_loss": [], "val_miou": [],
            "val_iou_background": [], "val_iou_pet": [], "val_iou_border": [],
            "learning_rate": [],
        }
        best_val_miou = -float("inf")
        best_state = None
        best_metrics = None
        best_epoch = 0
        epochs_without_improvement = 0
        training_seconds = 0.0
        validation_seconds = 0.0
        diverged = False
        total_start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            trial_model.train()
            epoch_loss_sum = 0.0
            images_seen = 0
            current_lr = float(optimizer.param_groups[0]["lr"])

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            train_start = time.perf_counter()
            for images, masks in trial_train_loader:
                images = images.to(DEVICE, non_blocking=True)
                masks = masks.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = trial_model(images)
                loss = trial_criterion(logits, masks)
                if not torch.isfinite(loss):
                    diverged = True
                    print(f"Trial {trial_number} diverged: non-finite loss at epoch {epoch}.")
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trial_model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
                epoch_loss_sum += float(loss.item()) * images.size(0)
                images_seen += images.size(0)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            training_seconds += time.perf_counter() - train_start
            if diverged:
                break

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            val_start = time.perf_counter()
            val_metrics = evaluate_segmentation(trial_model, val_loader, trial_criterion, DEVICE)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            validation_seconds += time.perf_counter() - val_start

            train_loss = epoch_loss_sum / max(images_seen, 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["val_miou"].append(val_metrics["miou"])
            history["val_iou_background"].append(val_metrics["iou_background"])
            history["val_iou_pet"].append(val_metrics["iou_pet"])
            history["val_iou_border"].append(val_metrics["iou_border"])
            history["learning_rate"].append(current_lr)

            print(
                f"Trial {trial_number} | Epoch {epoch:02d}/{MAX_EPOCHS} | "
                f"LR={current_lr:.2e} | Train CE={train_loss:.4f} | "
                f"VAL CE={val_metrics['loss']:.4f} | VAL mIoU={val_metrics['miou']:.2f}%"
            )

            if val_metrics["miou"] > best_val_miou + 1e-8:
                best_val_miou = val_metrics["miou"]
                best_epoch = epoch
                best_metrics = {key: value for key, value in val_metrics.items() if key != "confusion_matrix"}
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in trial_model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            scheduler.step()
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping: no VAL mIoU improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                break

        total_seconds = time.perf_counter() - total_start
        result = {
            "trial": trial_number,
            "learning_rate": learning_rate,
            "lr_multiplier_vs_anchor": learning_rate / lr_range_info["anchor_learning_rate"],
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "epochs_run": len(history["train_loss"]),
            "best_epoch": best_epoch,
            "best_val_metrics": best_metrics,
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "total_seconds": total_seconds,
            "diverged": diverged or best_state is None,
        }
        if result["diverged"]:
            result["best_val_metrics"] = {
                "loss": float("nan"), "miou": -1.0,
                "iou_background": float("nan"), "iou_pet": float("nan"),
                "iou_border": float("nan"), "pixel_accuracy": float("nan"),
            }
        return best_state, result, history

    trial_results = []
    trial_histories = OrderedDict()
    trial_states = []

    for trial_number, learning_rate in enumerate(LEARNING_RATES, start=1):
        print("\n" + "=" * 78)
        print(f"Starting VAL trial {trial_number}/{len(LEARNING_RATES)}: learning_rate={learning_rate:.3e}")
        state, result, history = run_trial(learning_rate, trial_number)
        trial_states.append(state)
        trial_results.append(result)
        trial_histories[f"Trial {trial_number} (lr={learning_rate:.2e})"] = history

    valid_trials = [i for i, result in enumerate(trial_results) if not result["diverged"]]
    if not valid_trials:
        raise RuntimeError(
            "All tested learning rates diverged or failed to produce a valid checkpoint. "
            "Lower LR_RANGE_END or DEFAULT_LR_IF_RANGE_TEST_IS_UNINFORMATIVE and rerun."
        )
    """),

    markdown(r"""
    ## 10. Select the best VAL checkpoint and create the tuning table

    The selected trial is the one with the highest best-checkpoint VAL mIoU. If two trials tie exactly, the first trial in the declared search order is retained. TEST is not accessed during this selection.
    """),
    code(r"""
    best_trial_position = max(
        valid_trials, key=lambda i: trial_results[i]["best_val_metrics"]["miou"]
    )
    best_trial = trial_results[best_trial_position]
    best_state = trial_states[best_trial_position]
    best_history = trial_histories[f"Trial {best_trial['trial']} (lr={best_trial['learning_rate']:.2e})"]

    def trial_row(result):
        m = result["best_val_metrics"]
        return {
            "Trial": result["trial"],
            "Status": "DIVERGED" if result["diverged"] else "OK",
            "Split": "VAL",
            "Architecture": ARCHITECTURE_NAME,
            "Encoder": ENCODER_NAME,
            "Learning Rate": result["learning_rate"],
            "LR Multiplier vs Anchor": result["lr_multiplier_vs_anchor"],
            "Weight Decay": result["weight_decay"],
            "Batch Size": result["batch_size"],
            "Max Epochs": result["max_epochs"],
            "Epochs Run": result["epochs_run"],
            "Best Epoch": result["best_epoch"],
            "Loss": m["loss"],
            "mIoU (%)": m["miou"],
            "IoU Background (%)": m["iou_background"],
            "IoU Pet (%)": m["iou_pet"],
            "IoU Border (%)": m["iou_border"],
            "Pixel Accuracy (%)": m["pixel_accuracy"],
            "Parameters": total_params,
            "Parameter Size (MiB)": parameter_size_mib,
            "Training Time (s)": result["training_seconds"],
            "Validation Time (s)": result["validation_seconds"],
            "Trial Wall Time (s)": result["total_seconds"],
        }

    val_trials_df = pd.DataFrame([trial_row(result) for result in trial_results])
    display(val_trials_df.round(4))
    val_trials_df.to_csv(RESULTS_DIR / "m2_semantic_val_trials.csv", index=False)

    print("\nSelected trial:")
    print({key: best_trial[key] for key in ("trial", "learning_rate", "best_epoch", "epochs_run")})
    print(f"Best VAL mIoU: {best_trial['best_val_metrics']['miou']:.2f}%")
    """),

    markdown(r"""
    ## 11. Restore the selected model and benchmark inference latency

    Inference latency is measured as model-forward time per image on VAL batches after warm-up. Data loading and host-to-device transfer are excluded, so this is a model inference measurement rather than full input-pipeline throughput.
    """),
    code(r"""
    best_model = build_segmentation_model().to(DEVICE)
    best_model.load_state_dict(best_state)
    best_model.eval()
    # Recompute the selected checkpoint's VAL confusion matrix for reporting only.
    best_val_final_metrics = evaluate_segmentation(best_model, val_loader, criterion, DEVICE)
    assert abs(best_val_final_metrics["miou"] - best_trial["best_val_metrics"]["miou"]) < 1e-4

    @torch.no_grad()
    def benchmark_inference_ms_per_image(model, loader, device, max_batches=30, warmup_steps=5):
        iterator = iter(loader)
        try:
            first_images, _ = next(iterator)
        except StopIteration:
            return float("nan")
        first_images = first_images.to(device, non_blocking=True)

        for _ in range(warmup_steps):
            _ = model(first_images)
        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = 0.0
        image_count = 0
        batches_seen = 0

        def timed_forward(images):
            nonlocal elapsed, image_count, batches_seen
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            image_count += images.size(0)
            batches_seen += 1

        timed_forward(first_images)
        for images, _ in iterator:
            if batches_seen >= max_batches:
                break
            timed_forward(images)

        return (elapsed / max(image_count, 1)) * 1000.0

    inference_ms_per_image = benchmark_inference_ms_per_image(best_model, val_loader, DEVICE)
    print(f"Model-forward inference latency: {inference_ms_per_image:.3f} ms/image")
    """),

    markdown(r"""
    ## 12. Final TEST evaluation (one metric pass)

    This is the only cell that computes the final aggregate TEST metrics. The selected checkpoint and its hyperparameters are already fixed using VAL. The resulting per-image Pet IoU array follows the canonical TEST index order.
    """),
    code(r"""
    test_metrics = evaluate_segmentation(
        best_model, test_loader, criterion, DEVICE, return_per_image_pet_iou=True
    )

    test_row = {
        "Trial": "Selected",
        "Split": "TEST",
        "Architecture": ARCHITECTURE_NAME,
        "Encoder": ENCODER_NAME,
        "Learning Rate": best_trial["learning_rate"],
        "LR Multiplier vs Anchor": best_trial["lr_multiplier_vs_anchor"],
        "Weight Decay": best_trial["weight_decay"],
        "Batch Size": best_trial["batch_size"],
        "Max Epochs": best_trial["max_epochs"],
        "Epochs Run": best_trial["epochs_run"],
        "Best Epoch": best_trial["best_epoch"],
        "Loss": test_metrics["loss"],
        "mIoU (%)": test_metrics["miou"],
        "IoU Background (%)": test_metrics["iou_background"],
        "IoU Pet (%)": test_metrics["iou_pet"],
        "IoU Border (%)": test_metrics["iou_border"],
        "Pixel Accuracy (%)": test_metrics["pixel_accuracy"],
        "Parameters": total_params,
        "Parameter Size (MiB)": parameter_size_mib,
        "Training Time (s)": best_trial["training_seconds"],
        "Validation Time (s)": best_trial["validation_seconds"],
        "Trial Wall Time (s)": best_trial["total_seconds"],
        "Inference (ms/image)": inference_ms_per_image,
    }

    # Inference latency is benchmarked for the selected architecture/checkpoint only;
    # do not duplicate that one measurement across unselected trial rows.
    table_2_2 = pd.concat([val_trials_df, pd.DataFrame([test_row])], ignore_index=True)
    table_2_2.to_csv(RESULTS_DIR / "table_2_2_semantic_segmentation.csv", index=False)
    display(table_2_2.round(4))

    # Per-image TEST Pet IoU for a same-image comparison with Task 3 Mask R-CNN.
    test_pet_iou = test_metrics["per_image_pet_iou"]
    if len(test_pet_iou) != len(test_indices):
        raise RuntimeError("Per-image TEST IoU count does not match the canonical TEST index count")
    np.save(RESULTS_DIR / "m2_semantic_test_pet_iou.npy", test_pet_iou)
    np.save(RESULTS_DIR / "m2_semantic_test_indices.npy", np.asarray(test_indices, dtype=np.int64))
    pd.DataFrame({
        "test_position": np.arange(len(test_indices)),
        "dataset_index": np.asarray(test_indices, dtype=np.int64),
        "semantic_pet_iou": test_pet_iou,
    }).to_csv(RESULTS_DIR / "m2_semantic_test_pet_iou.csv", index=False)

    np.savetxt(RESULTS_DIR / "m2_semantic_test_confusion_matrix.csv", test_metrics["confusion_matrix"],
               delimiter=",", fmt="%d")
    np.savetxt(RESULTS_DIR / "m2_semantic_val_confusion_matrix.csv", best_val_final_metrics["confusion_matrix"],
               delimiter=",", fmt="%d")
    """),

    markdown(r"""
    ## 13. Save checkpoint and run metadata

    The checkpoint stores the selected model weights and the VAL-selected configuration. The metadata records software versions, hardware, split hash, model complexity, and timing values so the result can be audited and reproduced.
    """),
    code(r"""
    checkpoint_path = CKPT_DIR / "m2_semantic_unet_resnet34_best.pth"
    checkpoint = {
        "state_dict": best_state,
        "architecture": ARCHITECTURE_NAME,
        "encoder": ENCODER_NAME,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "image_size": IMG_SIZE,
        "normalization_mean": IMAGENET_MEAN,
        "normalization_std": IMAGENET_STD,
        "selected_trial": best_trial,
        "learning_rate_range_test": lr_range_info,
        "best_val_metrics": best_trial["best_val_metrics"],
        "seed": SEED,
        "split_sha256": split_audit["splits_sha256"],
    }
    torch.save(checkpoint, checkpoint_path)

    run_metadata = {
        "task": "Milestone 2 - Task 2: Semantic Segmentation",
        "architecture": ARCHITECTURE_NAME,
        "encoder": ENCODER_NAME,
        "learning_rate_range_test": lr_range_info,
        "num_classes": NUM_CLASSES,
        "class_mapping": {"0": "Background", "1": "Pet", "2": "Border"},
        "image_size": list(IMG_SIZE),
        "seed": SEED,
        "split": split_audit,
        "selected_trial": best_trial,
        "test_metrics": {key: value for key, value in test_metrics.items() if key not in ("confusion_matrix", "per_image_pet_iou")},
        "inference_ms_per_image": inference_ms_per_image,
        "parameter_count": total_params,
        "parameter_size_mib": parameter_size_mib,
        "checkpoint": str(checkpoint_path.relative_to(REPO_ROOT)),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "segmentation_models_pytorch": smp.__version__,
        },
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    }
    with open(RESULTS_DIR / "m2_semantic_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2, default=float)

    print("Saved checkpoint:", checkpoint_path)
    print("Saved table:", RESULTS_DIR / "table_2_2_semantic_segmentation.csv")
    print("Saved metadata:", RESULTS_DIR / "m2_semantic_run_metadata.json")
    """),

    markdown(r"""
    ## 14. Required figures: learning curves

    The plots below show training cross-entropy, validation cross-entropy, and validation mIoU for every learning-rate trial. They support the selection discussion and help identify underfitting or overfitting.
    """),
    code(r"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for label, history in trial_histories.items():
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], linestyle="--", marker="o", markersize=3, label=f"Train {label}")
        axes[0].plot(epochs, history["val_loss"], linestyle="-", marker=".", markersize=4, label=f"VAL {label}")
        axes[1].plot(epochs, history["val_miou"], marker="o", markersize=3, label=label)

    axes[0].set_title("Pixel-wise Cross-Entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7)

    axes[1].set_title("Validation Mean IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_m2_semantic_training_curves.png", dpi=220, bbox_inches="tight")
    plt.show()
    """),

    markdown(r"""
    ## 15. Required figures: TEST confusion matrix and qualitative predictions

    The confusion matrix is computed from the final aggregate TEST confusion counts. The selected qualitative examples use fixed TEST positions rather than choosing images based on model performance.
    """),
    code(r"""
    def plot_confusion_matrix(confusion, title, save_path):
        row_totals = confusion.sum(axis=1, keepdims=True)
        normalized = np.divide(
            confusion, row_totals,
            out=np.zeros_like(confusion, dtype=np.float64),
            where=row_totals > 0,
        )
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=20, ha="right")
        ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Ground-truth class")
        ax.set_title(title + " (row-normalized)")
        for row in range(NUM_CLASSES):
            for col in range(NUM_CLASSES):
                ax.text(col, row, f"{normalized[row, col]:.2f}\n(n={confusion[row, col]:,})",
                        ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        plt.show()

    plot_confusion_matrix(
        best_val_final_metrics["confusion_matrix"],
        "Semantic segmentation VAL confusion matrix",
        FIGURES_DIR / "fig_m2_semantic_val_confusion_matrix.png",
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        "Semantic segmentation TEST confusion matrix",
        FIGURES_DIR / "fig_m2_semantic_test_confusion_matrix.png",
    )

    qualitative_positions = [p for p in (0, 25, 110, 240) if p < len(test_dataset)]
    fig, axes = plt.subplots(len(qualitative_positions), 3, figsize=(11, 3.4 * len(qualitative_positions)))
    if len(qualitative_positions) == 1:
        axes = np.expand_dims(axes, axis=0)

    best_model.eval()
    with torch.no_grad():
        for row, position in enumerate(qualitative_positions):
            image_tensor, true_mask = test_dataset[position]
            logits = best_model(image_tensor.unsqueeze(0).to(DEVICE))
            predicted_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            true_mask_np = true_mask.numpy()
            intersection = np.logical_and(predicted_mask == 1, true_mask_np == 1).sum()
            union = np.logical_or(predicted_mask == 1, true_mask_np == 1).sum()
            pet_iou = 100.0 * intersection / union if union else 0.0

            axes[row, 0].imshow(denormalize_image(image_tensor))
            axes[row, 0].set_title(f"TEST position {position}: input")
            axes[row, 1].imshow(PALETTE[true_mask_np])
            axes[row, 1].set_title("Ground truth trimap")
            axes[row, 2].imshow(PALETTE[predicted_mask])
            axes[row, 2].set_title(f"Prediction | Pet IoU={pet_iou:.1f}%")
            for col in range(3):
                axes[row, col].axis("off")

    fig.legend(
        handles=[mpatches.Patch(color=PALETTE[i] / 255.0, label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)],
        loc="upper center", ncol=3, frameon=False,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(FIGURES_DIR / "fig_m2_semantic_predictions.png", dpi=220, bbox_inches="tight")
    plt.show()
    """),

    markdown(r"""
    ## 16. Final audit and exported files

    The notebook should finish with all required deliverables present. Review the table, curves, confusion matrix, and qualitative masks before committing the milestone.
    """),
    code(r"""
    required_outputs = [
        RESULTS_DIR / "table_2_2_semantic_segmentation.csv",
        RESULTS_DIR / "m2_semantic_val_trials.csv",
        RESULTS_DIR / "m2_semantic_test_pet_iou.npy",
        RESULTS_DIR / "m2_semantic_test_indices.npy",
        RESULTS_DIR / "m2_semantic_test_pet_iou.csv",
        RESULTS_DIR / "m2_semantic_test_confusion_matrix.csv",
        RESULTS_DIR / "m2_semantic_val_confusion_matrix.csv",
        RESULTS_DIR / "m2_semantic_split_audit.json",
        RESULTS_DIR / "m2_semantic_run_metadata.json",
        FIGURES_DIR / "fig_m2_semantic_training_curves.png",
        FIGURES_DIR / "fig_m2_semantic_test_confusion_matrix.png",
        FIGURES_DIR / "fig_m2_semantic_val_confusion_matrix.png",
        FIGURES_DIR / "fig_m2_semantic_predictions.png",
        CKPT_DIR / "m2_semantic_unet_resnet34_best.pth",
    ]

    output_audit = pd.DataFrame([
        {"File": str(path.relative_to(REPO_ROOT)), "Exists": path.exists(),
         "Size (KiB)": round(path.stat().st_size / 1024, 2) if path.exists() else np.nan}
        for path in required_outputs
    ])
    display(output_audit)
    if not output_audit["Exists"].all():
        missing = output_audit.loc[~output_audit["Exists"], "File"].tolist()
        raise FileNotFoundError(f"Missing expected outputs: {missing}")

    print("\nTask 2 semantic-segmentation pipeline completed.")
    print("Selected VAL mIoU : {:.2f}%".format(best_trial["best_val_metrics"]["miou"]))
    print("Final TEST mIoU  : {:.2f}%".format(test_metrics["miou"]))
    print("Final TEST pixel accuracy: {:.2f}%".format(test_metrics["pixel_accuracy"]))
    """),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Built notebook: {OUTPUT}")
print(f"Cells: {len(cells)} (markdown={sum(c['cell_type']=='markdown' for c in cells)}, code={sum(c['cell_type']=='code' for c in cells)})")
