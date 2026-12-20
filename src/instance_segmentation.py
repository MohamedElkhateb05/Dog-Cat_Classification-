"""Mask R-CNN training and evaluation for Oxford-IIIT Pet."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.instance_targets import pet_instance_from_trimap
from src.shared import RAW_DIR, ROOT_DIR, get_datasets

RESULTS_DIR = ROOT_DIR / "results" / "milestone2" / "instance"


SEED = 42
CLASS_NAME = "pet"
SEMANTIC_IMAGE_SIZE = (256, 256)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PetInstanceDataset(Dataset):
    """Detection dataset backed by the project's canonical split indices."""

    def __init__(self, base_dataset, indices, augment=False):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.augment = bool(augment)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        dataset_index = int(self.indices[position])
        image_pil, trimap_pil = self.base_dataset[dataset_index]
        image = TF.to_tensor(image_pil.convert("RGB"))
        target_arrays = pet_instance_from_trimap(trimap_pil, dataset_index)

        if self.augment and torch.rand(()) < 0.5:
            image = image.flip(-1)
            target_arrays["masks"] = target_arrays["masks"][:, :, ::-1].copy()
            height, width = image.shape[-2:]
            boxes = target_arrays["boxes"]
            if len(boxes):
                old_x_min = boxes[:, 0].copy()
                old_x_max = boxes[:, 2].copy()
                boxes[:, 0] = width - old_x_max
                boxes[:, 2] = width - old_x_min

        target = {
            "boxes": torch.as_tensor(target_arrays["boxes"], dtype=torch.float32),
            "labels": torch.as_tensor(target_arrays["labels"], dtype=torch.int64),
            "masks": torch.as_tensor(target_arrays["masks"], dtype=torch.uint8),
            "image_id": torch.as_tensor(target_arrays["image_id"], dtype=torch.int64),
            "area": torch.as_tensor(target_arrays["area"], dtype=torch.float32),
            "iscrowd": torch.as_tensor(target_arrays["iscrowd"], dtype=torch.int64),
        }
        return image, target


def detection_collate_fn(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True):
    """Load COCO Mask R-CNN weights and replace both heads with background + pet."""
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, 2)

    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_features = model.roi_heads.mask_predictor.conv5_mask.out_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, hidden_features, 2)
    return model


def _mask_to_rle(mask, mask_utils):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _coco_ground_truth(images, annotations):
    from pycocotools.coco import COCO

    coco = COCO()
    coco.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": CLASS_NAME}],
    }
    coco.createIndex()
    return coco


def _append_coco_predictions(
    prediction,
    image_id,
    mask_utils,
    box_results,
    mask_results,
    prediction_masks_by_id,
    score_threshold=0.0,
):
    scores = prediction["scores"].numpy()
    labels = prediction["labels"].numpy()
    boxes = prediction["boxes"].numpy()
    masks = prediction["masks"].numpy()
    retained = np.flatnonzero((labels == 1) & (scores >= score_threshold))

    if len(retained):
        best_index = retained[np.argmax(scores[retained])]
        best_mask = (masks[best_index, 0] >= 0.5).astype(np.uint8)
        resized_mask = np.asarray(
            Image.fromarray(best_mask * 255).resize(
                (SEMANTIC_IMAGE_SIZE[1], SEMANTIC_IMAGE_SIZE[0]),
                resample=Image.Resampling.NEAREST,
            )
        ) > 0
        prediction_masks_by_id[int(image_id)] = np.packbits(resized_mask.reshape(-1))
    else:
        prediction_masks_by_id[int(image_id)] = None

    for index in retained:
        x_min, y_min, x_max, y_max = boxes[index].tolist()
        box_results.append({
            "image_id": int(image_id),
            "category_id": 1,
            "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
            "score": float(scores[index]),
        })
        binary_mask = masks[index, 0] >= 0.5
        mask_results.append({
            "image_id": int(image_id),
            "category_id": 1,
            "segmentation": _mask_to_rle(binary_mask, mask_utils),
            "score": float(scores[index]),
        })


def _evaluate_coco_type(coco_ground_truth, results, iou_type):
    from pycocotools.cocoeval import COCOeval

    if not results:
        return {"ap": 0.0, "ap50": 0.0}
    coco_detections = coco_ground_truth.loadRes(results)
    evaluator = COCOeval(coco_ground_truth, coco_detections, iou_type)
    evaluator.params.imgIds = sorted(image["id"] for image in coco_ground_truth.dataset["images"])
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "ap": float(evaluator.stats[0] * 100.0),
        "ap50": float(evaluator.stats[1] * 100.0),
    }


@torch.no_grad()
def evaluate_model(model, loader, device, score_threshold=0.0):
    """Evaluate COCO box/mask AP and retain top-scored masks for paired IoU."""
    from pycocotools import mask as mask_utils

    model.eval()
    images_for_coco = []
    annotations_for_coco = []
    box_results = []
    mask_results = []
    predicted_masks = {}

    for images, targets in loader:
        predictions = model([image.to(device) for image in images])
        for target, prediction in zip(targets, predictions):
            detached_target = {
                key: value.detach().cpu()
                for key, value in target.items()
            }
            detached_prediction = {
                key: value.detach().cpu()
                for key, value in prediction.items()
            }
            image_id = int(detached_target["image_id"].reshape(-1)[0])
            target_masks = detached_target["masks"].numpy()
            height, width = target_masks.shape[-2:]
            images_for_coco.append({
                "id": image_id,
                "height": int(height),
                "width": int(width),
            })
            for instance_index, mask in enumerate(target_masks):
                x_min, y_min, x_max, y_max = detached_target["boxes"][instance_index].tolist()
                annotations_for_coco.append({
                    "id": len(annotations_for_coco) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                    "area": float(detached_target["area"][instance_index]),
                    "iscrowd": int(detached_target["iscrowd"][instance_index]),
                    "segmentation": _mask_to_rle(mask, mask_utils),
                })
            _append_coco_predictions(
                detached_prediction,
                image_id,
                mask_utils,
                box_results,
                mask_results,
                predicted_masks,
                score_threshold,
            )

    coco_ground_truth = _coco_ground_truth(images_for_coco, annotations_for_coco)
    box_metrics = _evaluate_coco_type(coco_ground_truth, box_results, "bbox")
    mask_metrics = _evaluate_coco_type(coco_ground_truth, mask_results, "segm")
    metrics = {
        "box_ap": box_metrics["ap"],
        "box_ap50": box_metrics["ap50"],
        "mask_ap": mask_metrics["ap"],
        "mask_ap50": mask_metrics["ap50"],
    }
    metrics["predicted_masks_by_id"] = predicted_masks
    return metrics


def train_trial(model, train_loader, val_loader, device, learning_rate, max_epochs, patience):
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        momentum=0.9,
        weight_decay=1e-4,
    )
    best_ap = -float("inf")
    best_state = None
    best_val_metrics = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    training_seconds = 0.0
    trial_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches_seen = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_start = time.perf_counter()
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            total_loss = sum(losses.values())
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite Mask R-CNN loss at epoch {epoch}: {total_loss.item()}")
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += float(total_loss.detach().item())
            batches_seen += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        training_seconds += time.perf_counter() - train_start

        val_metrics = evaluate_model(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss / max(batches_seen, 1),
            "val_box_ap": val_metrics["box_ap"],
            "val_box_ap50": val_metrics["box_ap50"],
            "val_mask_ap": val_metrics["mask_ap"],
            "val_mask_ap50": val_metrics["mask_ap50"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"train loss={history[-1]['train_loss']:.4f} | "
            f"VAL mask AP={val_metrics['mask_ap']:.2f} | "
            f"VAL mask AP50={val_metrics['mask_ap50']:.2f}"
        )

        if val_metrics["mask_ap"] > best_ap + 1e-8:
            best_ap = val_metrics["mask_ap"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_val_metrics = {
                key: val_metrics[key]
                for key in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {patience} epochs without VAL mask AP improvement.")
            break

    return {
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "history": history,
        "training_seconds": training_seconds,
        "trial_seconds": time.perf_counter() - trial_start,
    }


@torch.no_grad()
def benchmark_inference_ms_per_image(model, loader, device, warmup_batches=2, max_batches=20):
    model.eval()
    elapsed = 0.0
    images_seen = 0
    batches_seen = 0
    for images, _ in loader:
        image_batch = [image.to(device) for image in images]
        if batches_seen < warmup_batches:
            model(image_batch)
            batches_seen += 1
            continue
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model(image_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - started
        images_seen += len(image_batch)
        batches_seen += 1
        if batches_seen >= warmup_batches + max_batches:
            break
    return elapsed * 1000.0 / max(images_seen, 1)


def compare_with_semantic_model(
    test_base_dataset,
    test_indices,
    test_dataset,
    instance_predictions,
    semantic_checkpoint,
    device,
):
    """Compute pet IoU for both models on identical official TEST examples."""
    import segmentation_models_pytorch as smp

    semantic_checkpoint = Path(semantic_checkpoint)
    if not semantic_checkpoint.is_file():
        raise FileNotFoundError(
            f"Task 2 semantic checkpoint not found at {semantic_checkpoint}. "
            "Run the Task 2 semantic-segmentation notebook before this comparison."
        )
    checkpoint = torch.load(semantic_checkpoint, map_location="cpu")
    semantic_model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=3,
        activation=None,
    )
    semantic_model.load_state_dict(checkpoint["state_dict"])
    semantic_model.to(device).eval()

    rows = []
    qualitative = []
    batch_size = 8
    for batch_start in range(0, len(test_indices), batch_size):
        batch_indices = test_indices[batch_start:batch_start + batch_size]
        resized_images = []
        ground_truth_masks = []
        image_tensors = []
        for dataset_index in batch_indices:
            image_pil, trimap_pil = test_base_dataset[int(dataset_index)]
            image_resized = TF.resize(
                image_pil.convert("RGB"),
                list(SEMANTIC_IMAGE_SIZE),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            trimap_resized = TF.resize(
                trimap_pil,
                list(SEMANTIC_IMAGE_SIZE),
                interpolation=InterpolationMode.NEAREST,
            )
            image_tensor = TF.normalize(
                TF.to_tensor(image_resized), mean=IMAGENET_MEAN, std=IMAGENET_STD
            )
            resized_images.append(image_resized)
            ground_truth_masks.append(np.isin(np.asarray(trimap_resized, dtype=np.uint8), (1, 3)))
            image_tensors.append(image_tensor)

        with torch.no_grad():
            semantic_logits = semantic_model(torch.stack(image_tensors).to(device))
        semantic_masks = (semantic_logits.argmax(dim=1) == 1).cpu().numpy()

        for batch_offset, dataset_index in enumerate(batch_indices):
            position = batch_start + batch_offset
            image_id = int(dataset_index)
            ground_truth_pet = ground_truth_masks[batch_offset]
            semantic_pet = semantic_masks[batch_offset]
            packed_mask = instance_predictions.get(image_id)
            instance_pet = (
                np.unpackbits(packed_mask)[:np.prod(SEMANTIC_IMAGE_SIZE)]
                .reshape(SEMANTIC_IMAGE_SIZE).astype(bool)
                if packed_mask is not None
                else np.zeros(SEMANTIC_IMAGE_SIZE, dtype=bool)
            )

            def pet_iou(prediction):
                union = np.logical_or(prediction, ground_truth_pet).sum()
                intersection = np.logical_and(prediction, ground_truth_pet).sum()
                return float(intersection / union) if union else 0.0

            row = {
                "test_position": position,
                "dataset_index": image_id,
                "instance_pet_iou": pet_iou(instance_pet),
                "semantic_pet_iou": pet_iou(semantic_pet),
            }
            rows.append(row)
            if position in (0, 25, 110, 240):
                qualitative.append({
                    "image": resized_images[batch_offset],
                    "ground_truth": ground_truth_pet,
                    "instance": instance_pet,
                    "semantic": semantic_pet,
                    "position": position,
                    "instance_iou": row["instance_pet_iou"],
                    "semantic_iou": row["semantic_pet_iou"],
                })

    if len(rows) != len(test_dataset) or len(rows) != len(test_indices):
        raise RuntimeError("The paired semantic comparison did not cover the complete TEST split.")
    del semantic_model
    return pd.DataFrame(rows), qualitative


def plot_results(results_dir, trial_histories, qualitative):
    import matplotlib.pyplot as plt

    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, history in trial_histories.items():
        epochs = [item["epoch"] for item in history]
        axes[0].plot(epochs, [item["train_loss"] for item in history], marker="o", label=label)
        axes[1].plot(epochs, [item["val_mask_ap"] for item in history], marker="o", label=label)
    axes[0].set(title="Mask R-CNN training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="VAL mask AP", xlabel="Epoch", ylabel="AP (%)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_m2_instance_training_curves.png", dpi=200)
    plt.close(fig)

    if qualitative:
        fig, axes = plt.subplots(len(qualitative), 4, figsize=(13, 3.2 * len(qualitative)))
        if len(qualitative) == 1:
            axes = np.expand_dims(axes, axis=0)
        for row_index, sample in enumerate(qualitative):
            panels = (
                (np.asarray(sample["image"]), "Input"),
                (sample["ground_truth"], "Ground truth pet"),
                (sample["instance"], f"Mask R-CNN IoU={sample['instance_iou']:.3f}"),
                (sample["semantic"], f"Semantic IoU={sample['semantic_iou']:.3f}"),
            )
            for column, (array, title) in enumerate(panels):
                axes[row_index, column].imshow(array, cmap="gray" if array.ndim == 2 else None)
                axes[row_index, column].set_title(f"TEST {sample['position']}: {title}")
                axes[row_index, column].axis("off")
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_m2_instance_semantic_comparison.png", dpi=200)
        plt.close(fig)


def _loader(dataset, batch_size, shuffle, seed):
    workers = 0 if os.name == "nt" else min(2, os.cpu_count() or 1)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=detection_collate_fn,
    )


def run(
    learning_rates=(0.001, 0.005),
    max_epochs=10,
    patience=3,
    batch_size=2,
    semantic_checkpoint=None,
):
    if not learning_rates or any(rate <= 0 for rate in learning_rates):
        raise ValueError("Provide one or more positive learning rates.")
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("max_epochs, patience, and batch_size must be positive.")
    semantic_checkpoint = Path(semantic_checkpoint or (
        ROOT_DIR / "checkpoints" / "m2_semantic_unet_resnet34_best.pth"
    ))
    if not semantic_checkpoint.is_file():
        raise FileNotFoundError(
            f"Task 2 semantic checkpoint not found at {semantic_checkpoint}. "
            "Run the Task 2 semantic-segmentation notebook before Task 3."
        )

    seed_everything()
    _, _, splits = get_datasets()
    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]
    test_indices = splits["test_indices"]
    if len(set(train_indices).intersection(val_indices)):
        raise ValueError("The shared TRAIN and VAL indices overlap.")

    train_base = OxfordIIITPet(
        root=str(RAW_DIR), split="trainval", target_types="segmentation", download=False
    )
    test_base = OxfordIIITPet(
        root=str(RAW_DIR), split="test", target_types="segmentation", download=False
    )
    train_dataset = PetInstanceDataset(train_base, train_indices, augment=True)
    val_dataset = PetInstanceDataset(train_base, val_indices, augment=False)
    test_dataset = PetInstanceDataset(test_base, test_indices, augment=False)
    val_loader = _loader(val_dataset, batch_size, False, SEED)
    test_loader = _loader(test_dataset, batch_size, False, SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ROOT_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    trial_results = []
    trial_histories = {}
    trial_states = []
    for trial_number, learning_rate in enumerate(learning_rates, start=1):
        seed_everything(SEED)
        model = build_model(pretrained=True).to(device)
        trial_train_loader = _loader(train_dataset, batch_size, True, SEED)
        print(f"\nTrial {trial_number}/{len(learning_rates)}: lr={learning_rate:g}")
        result = train_trial(
            model, trial_train_loader, val_loader, device,
            float(learning_rate), max_epochs, patience,
        )
        result["trial"] = trial_number
        result["learning_rate"] = float(learning_rate)
        trial_results.append(result)
        trial_histories[f"Trial {trial_number} (lr={learning_rate:g})"] = result["history"]
        trial_states.append(result["state_dict"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    valid_trials = [index for index, result in enumerate(trial_results) if result["state_dict"]]
    if not valid_trials:
        raise RuntimeError("No learning-rate trial produced a valid VAL checkpoint.")
    best_position = max(
        valid_trials,
        key=lambda index: trial_results[index]["best_val_metrics"]["mask_ap"],
    )
    best_trial = trial_results[best_position]
    best_model = build_model(pretrained=False).to(device)
    best_model.load_state_dict(trial_states[best_position])
    best_model.eval()
    parameter_count = sum(parameter.numel() for parameter in best_model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in best_model.parameters() if parameter.requires_grad
    )

    val_inference_ms = benchmark_inference_ms_per_image(best_model, val_loader, device)
    # This is the single aggregate TEST evaluation, after all choices are fixed on VAL.
    test_metrics = evaluate_model(best_model, test_loader, device)
    table_rows = []
    for result in trial_results:
        val = result["best_val_metrics"]
        table_rows.append({
            "Trial": result["trial"],
            "Split": "VAL",
            "Learning Rate": result["learning_rate"],
            "Best Epoch": result["best_epoch"],
            "Epochs Run": len(result["history"]),
            "Box AP (0.5:0.95) (%)": val["box_ap"],
            "Box AP50 (%)": val["box_ap50"],
            "Mask AP (0.5:0.95) (%)": val["mask_ap"],
            "Mask AP50 (%)": val["mask_ap50"],
            "Parameters": parameter_count,
            "Trainable Parameters": trainable_parameter_count,
            "Training Time (s)": result["training_seconds"],
            "Trial Wall Time (s)": result["trial_seconds"],
        })
    table_rows.append({
        "Trial": "Selected",
        "Split": "TEST",
        "Learning Rate": best_trial["learning_rate"],
        "Best Epoch": best_trial["best_epoch"],
        "Epochs Run": len(best_trial["history"]),
        "Box AP (0.5:0.95) (%)": test_metrics["box_ap"],
        "Box AP50 (%)": test_metrics["box_ap50"],
        "Mask AP (0.5:0.95) (%)": test_metrics["mask_ap"],
        "Mask AP50 (%)": test_metrics["mask_ap50"],
        "Parameters": parameter_count,
        "Trainable Parameters": trainable_parameter_count,
        "Training Time (s)": best_trial["training_seconds"],
        "Inference (ms/image)": val_inference_ms,
    })
    table = pd.DataFrame(table_rows)
    table.to_csv(RESULTS_DIR / "table_2_3_instance_segmentation.csv", index=False)
    pd.DataFrame([
        {
            "trial": result["trial"],
            "learning_rate": result["learning_rate"],
            **item,
        }
        for result in trial_results
        for item in result["history"]
    ]).to_csv(RESULTS_DIR / "m2_instance_val_trials.csv", index=False)

    checkpoint_path = checkpoint_dir / "m2_mask_rcnn_resnet50_fpn_pet_best.pth"
    torch.save({
        "state_dict": trial_states[best_position],
        "architecture": "Mask R-CNN ResNet-50 FPN",
        "weights": "torchvision COCO_V1",
        "num_classes_including_background": 2,
        "trimap_border_merged_into_pet": True,
        "selected_trial": best_trial["trial"],
        "learning_rate": best_trial["learning_rate"],
        "best_epoch": best_trial["best_epoch"],
        "best_val_metrics": best_trial["best_val_metrics"],
        "seed": SEED,
    }, checkpoint_path)

    comparison, qualitative = compare_with_semantic_model(
        test_base,
        test_indices,
        test_dataset,
        test_metrics["predicted_masks_by_id"],
        semantic_checkpoint,
        device,
    )
    comparison.to_csv(RESULTS_DIR / "m2_instance_semantic_comparison.csv", index=False)
    comparison[["test_position", "dataset_index", "instance_pet_iou"]].to_csv(
        RESULTS_DIR / "m2_instance_test_pet_iou.csv", index=False
    )
    plot_results(RESULTS_DIR, trial_histories, qualitative)

    metadata = {
        "task": "Milestone 2 - Task 3: Instance Segmentation",
        "architecture": "torchvision Mask R-CNN ResNet-50 FPN",
        "pretrained_weights": "COCO_V1",
        "num_foreground_classes": 1,
        "class": CLASS_NAME,
        "trimap_mapping": {"1": "pet", "2": "background", "3": "pet (border merged)"},
        "split_counts": {
            "train": len(train_indices),
            "val": len(val_indices),
            "test": len(test_indices),
        },
        "selected_trial": best_trial["trial"],
        "learning_rate": best_trial["learning_rate"],
        "best_epoch": best_trial["best_epoch"],
        "test_metrics": {
            key: test_metrics[key]
            for key in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")
        },
        "semantic_comparison_mean_iou": {
            "instance": float(comparison["instance_pet_iou"].mean()),
            "semantic": float(comparison["semantic_pet_iou"].mean()),
        },
        "inference_ms_per_image": val_inference_ms,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
    }
    with open(RESULTS_DIR / "m2_instance_run_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("\nSaved:", RESULTS_DIR / "table_2_3_instance_segmentation.csv")
    print("Selected VAL mask AP: {:.2f}%".format(best_trial["best_val_metrics"]["mask_ap"]))
    print("Final TEST mask AP: {:.2f}%".format(test_metrics["mask_ap"]))
    print("Mean TEST pet IoU — Mask R-CNN: {:.4f}; semantic: {:.4f}".format(
        metadata["semantic_comparison_mean_iou"]["instance"],
        metadata["semantic_comparison_mean_iou"]["semantic"],
    ))
    return table, comparison
