# Mask R-CNN and U-Net

## Table 2.3

| Split | LR | Best epoch | Box AP | Box AP50 | Mask AP | Mask AP50 |
|---|---:|---:|---:|---:|---:|---:|
| VAL | 0.001 | 2 | 62.93% | 96.71% | 74.02% | 98.26% |
| VAL | 0.005 | 2 | 58.76% | 96.14% | 73.41% | 98.33% |
| TEST | 0.001 | 2 | 70.97% | 97.38% | 75.84% | 98.40% |

AP averages IoU thresholds from 0.50 to 0.95. The highest VAL mask AP determined the selected checkpoint. The runner measured 102.21 ms/image on VAL.

![Training curves](figures/fig_m2_instance_training_curves.png)

![Box and mask AP](figures/table_2_3_ap.png)

## Paired TEST comparison

On 3,669 images with border included for both masks, Mask R-CNN averaged 87.26% pet IoU and U-Net averaged 90.71%. The paired difference was -3.45 percentage points.

![Paired IoU](figures/paired_pet_iou.png)

The original comparison below excludes predicted U-Net borders while including ground-truth borders. This gives U-Net 66.55%. The additional calculation includes predicted borders and uses identical ground truth and resolution. Both calculations average individual image IoUs.

![Original predictions](figures/fig_m2_instance_semantic_comparison.png)

![Border-aligned predictions](figures/paired_border_merged_examples.png)

## Reproduction

We trained the COCO-pretrained torchvision Mask R-CNN ResNet-50 FPN on all 2,944 TRAIN images with a frozen backbone and FPN. The RPN and prediction heads used the built-in multitask loss, SGD and batches of two. Each learning rate ran for two epochs. Image resizing used the short-side target of 128 px and a long-side limit of 160 px. Reducing resolution can remove fine details. The foreground target includes the pet and trimap border, with a tight enclosing box.

The validation benchmark times the detector on 20 batches after two warm-up batches, excluding disk loading. The original COCO evaluator uses up to three predictions per image. Paired IoU uses the highest-scoring pet mask at threshold 0.5 or an empty mask when no pet is detected.

From the repository root, run these commands in order. Completed trials and saved TEST predictions are reused when available.

```powershell
python -m scripts.milestone2.train_instance_b
python -m scripts.milestone2.evaluate_instance_b
```

[Table 2.3 CSV](table_2_3_instance_segmentation.csv) · [Epoch log](m2_instance_val_trials.csv) · [Configuration](option_b_protocol.json) · [Paired scores](paired_border_merged.csv)
