# Task 1 — Swin-Tiny Transformer Classifier

## Setup
- Oxford-IIIT Pet, 37 classes, input size 224×224
- Original Milestone 1 splits, seed 42
- Shared training setup: batch size 16, AdamW, weight decay 0.01, cross-entropy
- Early stopping patience 4; best checkpoint selected using validation macro-F1
- Test set evaluated once after tuning

## Architecture
See [Swin-Tiny architecture diagram](swin_tiny_architecture.svg).

## Validation search
- Classifier search: 8 trials; best validation macro-F1: 0.9516
- Best-model random search: 24 completed trials (maximum allowed: 30)
- Best random-search trial: 12
- Best validation macro-F1: 0.957074
- Best configuration: learning rate 2e-5, backbone dropout 0.05, stochastic depth 0.0, last-stage fine-tuning, MLP head, head dropout 0.25
- Search used validation data only. The test set was not used for model selection.

## One-time test evaluation
| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Swin-Tiny Transformer | 0.9398 | 0.9393 |
| Milestone 1 Swin K-NN (k=5, cosine) | 0.9076 | 0.9062 |

The detailed metrics, confusion matrices, and search logs are in [the Swin-Tiny results folder](../../results/milestone2/classification/swin_tiny/).

## Checkpoints
Checkpoint files are retained in Google Drive. They are omitted from this Git commit because each is larger than GitHub's 100 MiB regular-file limit.
