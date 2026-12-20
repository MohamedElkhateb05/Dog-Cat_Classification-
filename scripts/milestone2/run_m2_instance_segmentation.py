#!/usr/bin/env python3
"""Train and evaluate the Milestone 2 Task 3 Mask R-CNN pipeline."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.instance_segmentation import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=[0.001, 0.005],
        help="Learning-rate candidates selected on VAL (default: 0.001 0.005).",
    )
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--semantic-checkpoint",
        help="Task 2 checkpoint; defaults to checkpoints/m2_semantic_unet_resnet34_best.pth.",
    )
    args = parser.parse_args()
    run(
        learning_rates=args.learning_rates,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        semantic_checkpoint=args.semantic_checkpoint,
    )


if __name__ == "__main__":
    main()
