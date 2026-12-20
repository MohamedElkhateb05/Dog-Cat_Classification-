# Mask R-CNN CPU benchmark

The original default run was stopped by request during its first epoch. No official TEST images were evaluated here. These short timing runs are not Table 2.3.

The [measured runs](measured_runs.csv) and [batch timings](measured_batches.csv) cover 4 runs of 32 TRAIN and 32 VAL examples. Each uses the original training loop, COCO evaluator and COCO-pretrained model. The benchmark freezes the backbone and FPN, sets the shorter side to 128 px and the longer side to at most 160 px, limits RPN proposals and keeps up to three detections. Batch size 2, six CPU threads. The U-Net comparison ran twice on the same 32 VAL images.

## Estimated minutes

| Option | Training | VAL | TEST | U-Net | Total with original comparison | With second border-aligned pass |
|---|---:|---:|---:|---:|---:|---:|
| B | 34.1 | 2.5 | 3.1 | 3.6 | 43.4 | 47.0 |
| C | 8.6 | 2.5 | 3.1 | 3.6 | 17.9 | 21.5 |

The [projection](projected_runtime.csv) pools measured throughput because the two options use identical settings except for TRAIN set size. Both use two epochs at each of 0.001 and 0.005, four full VAL passes and a single full TEST pass. B uses all 2,944 TRAIN examples. C uses 20 per breed, sampled only from TRAIN. Times exclude plotting and may change under sustained CPU load.
