# Table 2.1 · Breed classification

Run `python scripts/milestone2/compare_classifiers.py` from the repository root with NumPy, pandas and Matplotlib installed.
The script loads TRAIN and VAL embeddings only. It verifies the published TEST scores using three saved confusion matrices and the ConvNeXt classification report. It never trains or calls a network.

![Validation and recorded test results](classifier_comparison.png)

## Which classifier should be tuned?

[The 24 initial trials](initial_24_trials.csv) give eight attempts per network. ConvNeXt-Tiny trial 5 leads on both VAL accuracy (96.33%) and macro-F1 (96.38%). Its macro-F1 lead is 1.21 percentage points over Swin trial 7 and 1.61 over ResNet trial 3. The additional 24 Swin trials were excluded from model selection. Their best result was 95.71% VAL macro-F1.

[Table 2.1](table_2_1_classifiers.csv) keeps the initial VAL columns separate from the settings used for TEST. Costs belong to the evaluated setting. The Swin TEST result is from random-search trial 12. There is no archived TEST score for initial trial 7. The ConvNeXt notebook contains an earlier TEST evaluation as well as the selected run. Disclose this exposure when reporting the protocol.

[Pairwise differences](pairwise_a_minus_b.csv) subtract B from A in percentage points. ConvNeXt classified 121 more images correctly than K-NN, 87 more than ResNet and three more than tuned Swin. The last difference alone cannot establish a reliable advantage. [Breed-level F1](test_f1_by_breed.csv) shows that American Pit Bull Terrier was the lowest-scoring breed for both ConvNeXt and Swin.

## Baseline and costs

The best of the 72 M1 grid settings used frozen Swin features, cosine distance and five neighbors. [Replaying VAL](knn_validation_check.csv) reproduced 691/736 with M1 TRAIN standardization and 692/736 with the raw embeddings used in the Swin branch. Table 2.1 pairs the official standardized M1 result with its original TEST score.

![Recorded costs](validation_accuracy_vs_cost.png)

The [cost data](validation_accuracy_vs_cost.csv) include 72 K-NN configurations, three mRMR feature counts, nine 1-NN baselines, 24 initial classifier trials and 24 supplementary Swin trials. Missing values are blank. The nine 1-NN timings and the training duration of initial Swin trial 5 are unavailable. The two panels measure different operations.

Table 2.1 uses archived size and timing fields. K-NN has no fitted network weights and uses 8.65 MiB of cached training references. Its 0.227 ms per image excludes the frozen Swin extractor, which separately averaged 82.97 ms on CPU. ResNet used a mixed-precision batch, ConvNeXt used synthetic single-image inputs and Swin reported TEST evaluation timing. Do not compare these as deployment latencies.

## Experiment status

1. The [ConvNeXt head search](../convnext_tiny/tuning/README.md) is complete. Table 2.1 retains the original selected configurations. Table 2.4 reports the additional 12 trials.
2. Obtain the actual selected classifier weights and benchmark all pipelines on the same device, precision, batch sizes and image set using VAL. Include preprocessing and the frozen encoder for K-NN. Recover missing timing logs where possible.
3. [Table 2.3 and the paired segmentation results](../../instance/README.md) cover Mask R-CNN and U-Net on 3,669 TEST images.

## Extended figures

The [expanded plot](extended_cost.png) and [CSV](extended_cost.csv) supersede the timing coverage above. They include 149 configurations with 148 recorded costs. The nine 1-NN baselines were timed locally after reproducing their saved validation scores. Initial Swin-Tiny trial 5 still lacks training time. Compare timings cautiously across hardware and measurement methods. The figure script is [extra_figures.py](../../../../scripts/milestone2/extra_figures.py).
