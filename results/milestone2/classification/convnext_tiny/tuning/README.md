# Table 2.4 · ConvNeXt-Tiny random search

Trial **9** won by validation macro-F1 (96.37%) at epoch 7. Validation accuracy was 96.33%. On TEST, 3,388 of 3,669 images were classified correctly (92.34% accuracy, 92.32% macro-F1).

The team’s original eight-trial comparison selected ConvNeXt-Tiny as the architecture. The search used its CPU-friendly trial 4 freeze policy (28,453 trainable head parameters). The original trial 5 also trained stage 4. This measures a different fine-tuning scope.

The runner loads the original notebook's dataset, augmentation, trial 4 model, training, validation and metric code. It caches four seeded TRAIN views per image with the frozen features in evaluation mode and cycles them by epoch. VAL uses a single deterministic center crop. The added search varies five settings together. Loss uses smoothing only during training. The original notebook used fresh augmentations on each pass.

Feature caching took 707.1 s. Head training and validation across all trials took 29.4 s. The selected model was evaluated once for this search. The original team had already evaluated other checkpoints on TEST.

| Trial | LR | Weight decay | Batch | Dropout | Smoothing | Epoch | VAL accuracy | VAL macro-F1 | TEST accuracy | TEST macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.002 | 0.03 | 16 | 0.2 | 0 | 7 | 96.06% | 96.09% | — | — |
| 2 | 0.0001 | 0.05 | 16 | 0.2 | 0 | 19 | 95.52% | 95.54% | — | — |
| 3 | 0.0001 | 0.001 | 64 | 0 | 0.05 | 15 | 95.24% | 95.24% | — | — |
| 4 | 0.0003 | 0.05 | 64 | 0.1 | 0.1 | 9 | 95.38% | 95.39% | — | — |
| 5 | 0.0003 | 0.03 | 64 | 0.3 | 0.05 | 10 | 95.65% | 95.65% | — | — |
| 6 | 0.0003 | 0.03 | 32 | 0 | 0 | 8 | 95.65% | 95.66% | — | — |
| 7 | 0.0001 | 0.05 | 64 | 0.3 | 0.05 | 19 | 95.11% | 95.09% | — | — |
| 8 | 0.0001 | 0.03 | 64 | 0.2 | 0.1 | 16 | 95.11% | 95.11% | — | — |
| 9 | 0.002 | 0.05 | 16 | 0.2 | 0.1 | 7 | 96.33% | 96.37% | 92.34% | 92.32% |
| 10 | 0.001 | 0.05 | 32 | 0.2 | 0 | 8 | 96.06% | 96.07% | — | — |
| 11 | 0.0001 | 0.03 | 32 | 0.1 | 0.1 | 11 | 95.11% | 95.09% | — | — |
| 12 | 0.002 | 0.001 | 64 | 0.1 | 0.05 | 8 | 96.33% | 96.35% | — | — |

Relative to original ConvNeXt trial 5, the head search changed VAL macro-F1 by -0.00 percentage points and TEST accuracy by -1.72 points. The two runs also differ in the number of trainable layers and augmentation schedule, so the difference cannot be attributed solely to hyperparameter tuning.

[Evaluated configurations](evaluated_models.csv)

![Models](figures/evaluated_models.png)

[Machine-readable table](table_2_4_convnext_tuning.csv) · [Change from earlier results](tuned_minus_previous.csv)

![Search](figures/val_accuracy_by_hyperparameter.png)

![Curves](figures/selected_training_curves.png)

![TEST confusion matrix](figures/test_confusion_matrix.png)
