<p align="center"><img src="app/assets/logo.svg" width="62" alt="PetScope paw logo"></p>

<h1 align="center">PetScope 🐾</h1>
<p align="center"><strong>Dog and cat breed classification · Semantic and instance segmentation</strong><br>
CSE480 Machine Vision · Ain Shams University · Faculty of Engineering · Mechatronics Engineering · Fall 2026</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#breed-classification">Results</a> ·
  <a href="#dashboard-tour">Dashboard</a> ·
  <a href="#reproduce-the-experiments">Reproduce</a> ·
  <a href="#team-responsibilities">Team</a>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-163747?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU-007C68?logo=pytorch&logoColor=white">
  <img alt="Dash and Plotly" src="https://img.shields.io/badge/Dash-Plotly-365EA5?logo=plotly&logoColor=white">
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-163747">
</p>

## One photo, three predictions

Drop a photo into **Live Lab** to see the five most likely breeds, trace the pet’s outline and locate it with a bounding box. PetScope runs all three models locally on CPU.

<p align="center">
  <a href="docs/demo/petscope.mp4"><img src="docs/demo/petscope.gif" width="840" alt="Live Lab compares a Bengal and a Samoyed, showing breed rankings and adjustable masks"></a>
  <br>
  <a href="docs/demo/petscope.mp4">Watch the 16-second demo</a> ·
  <a href="docs/screenshots/live.png">Open a full-size prediction</a> ·
  <a href="report/Milestone1_Report.pdf">Read the Milestone 1 report</a>
</p>

## Breed classification

We compared four classifiers on the same **3,669 Oxford-IIIT Pet test photos**. ConvNeXt-Tiny identified **121 more pets** than the strongest Milestone 1 baseline. Only **three photos** separated the two leading models by total correct predictions.

| Model | Selected setting | VAL accuracy | TEST accuracy | TEST macro-F1 | Correct |
|---|---|---:|---:|---:|---:|
| **ConvNeXt-Tiny** | Stage 4 · trial 5 | 96.33% | **94.06%** | **94.00%** | **3,451** |
| Swin-Tiny | Random search · trial 12 | 95.65% | 93.98% | 93.93% | 3,448 |
| ResNet-50 | Initial trial 3 | 94.70% | 91.69% | 91.63% | 3,364 |
| Frozen Swin-Tiny + K-NN | 5 neighbours · cosine | 93.89% | 90.76% | 90.62% | 3,330 |

**Why does Live Lab show 92.34%?** The app uses ConvNeXt-Tiny trial 9 from a separate search that trained only the classification head. It got 3,388 photos right. Trial 5 also fine-tuned the backbone’s fourth stage. Both reached 96.33% validation accuracy.

[Table 2.1 · Classifiers](results/milestone2/classification/comparison/table_2_1_classifiers.csv) · [F1 by breed](results/milestone2/classification/comparison/test_f1_by_breed.csv) · [All five settings](results/milestone2/classification/convnext_tiny/tuning/evaluated_models.csv)

## Segmentation

**How closely do the masks follow the pet?** We counted the border as part of the pet for both models and averaged the overlap score (IoU) across all 3,669 test photos. U-Net scored **90.71%** and Mask R-CNN scored **87.26%**, a difference of **3.45 percentage points**.

![Ground truth and predicted pet masks with border pixels included](results/milestone2/instance/figures/paired_border_merged_examples.png)

Each model also has a separate task. U-Net labels every pixel as pet, background or border. Mask R-CNN predicts a box and a mask for each detected pet.

| Model | TEST metric | Result |
|---|---|---:|
| U-Net · ResNet-34 | Mean IoU across three classes | 80.57% |
| | Background / pet / border IoU | 93.71% / 88.29% / 59.69% |
| | Pixel accuracy | 93.31% |
| Mask R-CNN · ResNet-50 FPN | Box AP / AP50 | 70.97% / 97.38% |
| | Mask AP / AP50 | 75.84% / 98.40% |

The border was U-Net’s hardest class. Its **59.69% IoU** explains why checking the outline matters even when overall pixel accuracy exceeds 93%. AP averages precision over IoU thresholds from 0.50 to 0.95. AP50 uses only 0.50.

[Table 2.2 · Semantic](results/milestone2/semantic/table_2_2_semantic_segmentation.csv) · [Table 2.3 · Instance](results/milestone2/instance/table_2_3_instance_segmentation.csv) · [Paired comparison](results/milestone2/instance/README.md)

## Quick start

Use **Python 3.11**, Git and [Git LFS](https://git-lfs.com/). The PowerShell commands below download only the three live checkpoints. No training is required.

### 1. Clone the repository

Skip this step if you already have a checkout.

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
try {
    git clone --branch main https://github.com/MohamedElkhateb05/Dog-Cat_Classification-.git
} finally {
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue
}
Set-Location .\Dog-Cat_Classification-
```

### 2. Fetch the live weights

Run these commands from the repository root. The three files total about 386 MB.

```powershell
git lfs install
git lfs pull --include="checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt,checkpoints/m2_semantic_unet_resnet34_best.pth,checkpoints/instance/option_b_trial_1.pt" --exclude=""
git lfs ls-files
```

An asterisk beside each file in `git lfs ls-files` means the weights are present. Archived trials can stay as pointers.

| Output | Required file relative to the repository root |
| --- | --- |
| Breed ranking | `checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt` |
| Semantic trimap | `checkpoints/m2_semantic_unet_resnet34_best.pth` |
| Instance mask and box | `checkpoints/instance/option_b_trial_1.pt` |

### 3. Install dependencies and load the dataset

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -c "from src.shared import load_splits; print(load_splits()['counts'])"
```

The first download needs about 800 MB. Check that the counts match the [fixed splits](data/splits/splits.json) below.

### 4. Start PetScope

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Open [PetScope on this computer](http://127.0.0.1:8050/). Keep the terminal open and press **Ctrl+C** there to stop the server. Restart after replacing results or weights because the app caches them.

## Dashboard tour

1. Open **Live Lab** and select the Bengal sample, drop in a JPEG, PNG or WebP (up to 12 MB and 24 megapixels), or choose **Use camera** and **Capture photo**.
2. When the status reads **Ready**, click **Predict All Models**. The first prediction may take longer while the weights load.
3. Drag **Mask opacity** to inspect the orange border around the Bengal’s tail. Switch to the Samoyed, run the models again and compare the fur boundaries.

![Live Lab showing the top five breeds and both mask overlays](docs/screenshots/live.png)

The classifier always chooses among 37 breeds, even for a photo without a pet. Mask coverage measures image area. A detection score tells you how confident the detector is, while IoU requires a reference mask.

<details>
<summary>Explore the five dashboard views</summary>

**Overview** toggles between TEST accuracy and macro-F1. Use **Next** to change the featured pet. Macro-F1 gives every breed equal weight.

**Dataset** filters photos by species, split and breed. Reset to **All breeds** if a species filter leaves no matches. Select a thumbnail to send it straight to Live lab.

![Dataset explorer and image gallery](docs/screenshots/data.png)

**Models** compares the best Milestone 1 K-NN baseline with the neural networks. Select a training history, inspect breed-level F1 and hover over confusion matrix cells to investigate mistakes. Download Table 2.1 for the recorded measurements.

![Model comparison and training history](docs/screenshots/models.png)

**Experiments** lets you switch the K-NN feature set and inspect the 12 ConvNeXt trials by learning rate, weight decay, batch size, dropout or label smoothing. Several settings varied together. The plots show associations, not isolated effects.

![K-NN and ConvNeXt validation experiments](docs/screenshots/experiments.png)

The [expanded cost figure](results/milestone2/classification/comparison/extended_cost.png) covers 148 timed configurations. The [CSV](results/milestone2/classification/comparison/extended_cost.csv) retains all 149, including initial Swin-Tiny trial 5 with missing training time. Check the units and hardware before comparing costs.

**Segmentation** pairs the same 3,669 TEST images. Each dot compares pet IoU with border pixels included. Points above the diagonal favor Mask R-CNN and those below favor U-Net. Scroll to Tables 2.2 and 2.3 for the separate metrics.

![Paired semantic and instance segmentation results](docs/screenshots/masks.png)

</details>

<details>
<summary>Troubleshooting</summary>

| Symptom | What to check |
| --- | --- |
| Missing Python module | Run the installation command with the same virtual environment used to launch the app. |
| Missing photo or empty gallery | Run the dataset command in step 3 and verify `data/raw/oxford-iiit-pet/images` and `annotations`. Restart the app. |
| Missing checkpoint | Check the exact path and file size. A Git LFS pointer cannot be used as trained weights. |
| Camera unavailable | Allow access for the local address, close other camera apps or upload a photo. |
| Port 8050 already in use | Check whether PetScope is already running and stop the older instance before restarting. |

</details>

## Dataset and evaluation

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) contains **7,349 photos** of **12 cat breeds** and **25 dog breeds**. Both milestones use the same breed-stratified split with seed 42.

| Split | Images | Source | Purpose |
|---|---:|---|---|
| TRAIN | 2,944 | 80% of official trainval | Fit models, scalers, visual vocabulary and feature selection |
| VAL | 736 | 20% of official trainval | Choose preprocessing, hyperparameters and checkpoints |
| TEST | 3,669 | Official test set | Report final performance for each selected setting |

![Oxford-IIIT Pet photos and corresponding trimap annotations](results/milestone1/eda/eda_samples_and_trimaps.png)

## Milestone 1 · Feature extraction and K-NN

Frozen Swin-Tiny features gave the best K-NN result. Combining all 3,096 features reduced test accuracy to **80.5%**. Selecting just 100 features with mRMR brought it back to **89.5%**. All 100 came from Swin-Tiny.

![Milestone 1 test accuracy by feature set](results/milestone1/knn/fig_m1_test_accuracy_summary.png)

<details>
<summary>Compare all ten feature sets and selected K-NN settings</summary>

| Feature set | Features | K-NN setting (chosen on VAL) | VAL acc. | TEST acc. | TEST macro-F1 |
|---|---:|---|---:|---:|---:|
| **Backbone (Swin-Tiny, frozen)** | 768 | K=5, cosine | 93.9% | **90.8%** | 90.6% |
| ALL + mRMR (k = 100) | 100 | K=15, cosine | 89.9% | 89.5% | 89.2% |
| ALL (handcrafted + backbone + BoVW) | 3,096 | K=15, cosine | 82.5% | 80.5% | 80.1% |
| All handcrafted | 2,228 | K=15, cosine | 15.4% | 12.1% | 11.9% |
| HOG | 1,764 | K=15, cosine | 12.4% | 9.5% | 9.2% |
| LBP | 170 | K=5, Euclidean | 12.9% | 7.4% | 7.4% |
| BoVW (k = 100) | 100 | K=5, cosine | 10.7% | 7.4% | 7.1% |
| Pooled HOG | 144 | K=5, Euclidean | 10.1% | 6.4% | 6.4% |
| GLCM | 60 | K=5, cosine | 8.4% | 6.4% | 6.2% |
| Colour | 90 | K=3, cosine | 10.6% | 6.2% | 6.2% |

[Full metrics](results/milestone1/knn/task7_final_metrics.csv) · [Confusion matrices](results/milestone1/knn/task7_confusion_matrices_knn.png) · [Timing and memory](results/milestone1/cost/table_1_5_cost.csv)

</details>

<details>
<summary>See the eight Milestone 1 tasks and feature dimensions</summary>

### Task 1 · Preprocessing (from scratch)
One change at a time, with a fixed 96-D colour-moment descriptor and 1-NN on VAL.

| Step | Variants tested | Chosen |
|---|---|---|
| Filter | none, mean, Gaussian, median (3×3) | **none** |
| Contrast | none, histogram equalisation, contrast stretching | **contrast stretching** |
| Normalisation | none, min-max, z-score | **none** |
| Resize | 128², 96², 64² | **128 × 128** |

Winner: `05_contrast_stretch`, **12.36%** VAL 1-NN (baseline 11.41%).

### Task 2 · Handcrafted descriptors (from scratch, `src/handcrafted.py`)

| Family | Descriptor | Features |
|---|---|---:|
| Colour | mean, std, skewness, kurtosis per R,G,B,H,S,V + 16-bin RGB histograms + 18-bin hue histogram | 90 |
| LBP | uniform LBP (P=8, R=1), whole image + 4×4 grid | 170 |
| GLCM | 32 levels, d ∈ {1,2,4}, θ ∈ {0°,45°,90°,135°}; contrast, homogeneity, energy, correlation, entropy | 60 |
| HOG | 16-px cells, 2×2-cell blocks, 9 unsigned bins, L2-Hys | 1,764 |
| Pooled HOG | HOG blocks averaged over a 2×2 grid | 144 |
| **All handcrafted** | concatenation | **2,228** |

Extraction: 14.7 ms per image. Verified against scikit-image during Milestone 1.

### Task 3 · Frozen transformer backbone
`swin_tiny_patch4_window7_224` (timm, `ms_in1k` ImageNet-1K weights), `num_classes=0`, all layers frozen. Input 224×224 + ImageNet normalisation, output a **768-D** global-average-pooled vector. About 27.5 M parameters, 83 ms per image on CPU.

### Task 4 · Bag of Visual Words (`src/bovw.py`)
OpenCV SIFT on grey 224×224 images. MiniBatchKMeans vocabulary on ≤ 200 random TRAIN descriptors per image (seed 42), nearest-word assignment, L1-normalised histogram.

| Vocabulary size k | VAL 1-NN acc. | Chosen |
|---|---:|:---:|
| **100** | **7.47%** | ✅ |
| 200 | 7.20% | |
| 500 | 5.57% | |

### Task 5 · Feature matrix and dictionary
ALL = handcrafted (cols 0–2,227) + backbone (2,228–2,995) + BoVW (2,996–3,095) = **3,096** columns. Every JSON dictionary entry has `index, name, method, family, computation, preprocessing, resolution`.

### Task 6 · mRMR (`src/mrmr_selection.py`)
`mrmr_classif` from **mrmr-selection 0.2.8**. Relevance is the **ANOVA F-statistic**, redundancy is the **mean absolute Pearson correlation**, combined as a **ratio**. Fitted on TRAIN, k ∈ {20, 50, 100} chosen on VAL with K=15 / cosine. **k = 100** is chosen (VAL 89.95%, TEST 89.51%). All selected features come from the backbone.

### Task 7 · 1-NN and K-NN from scratch (`src/knn.py`)
NumPy only. TRAIN-statistics standardisation, vectorised Euclidean and cosine distances, majority vote with ties broken by the nearest neighbour. Grid search on VAL over K ∈ {3, 5, 9, 15} × {Euclidean, cosine} per feature set; the chosen setting is evaluated once on TEST.

### Task 8 · Results and cost
Tables 1.2–1.5, confusion matrices, VAL-vs-K and mRMR curves, and the cost table (extraction time, memory, selection time, prediction time per K, hardware).

</details>

## Reproduce the experiments

Complete the installation and dataset steps in [Quick start](#quick-start). Use the project environment for the scripts and notebook kernel.

### Milestone 1

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/prepare_original_inputs.py
python -m jupyter notebook notebooks/demo_table_1_3.ipynb
```

The preparation script copies missing inputs into the paths used by the original notebooks. Run all cells in the [Table 1.3 demo](notebooks/demo_table_1_3.ipynb) to check 72 validation settings and compare the selected results with the saved metrics.

<details>
<summary>Rebuild Milestone 1 from scratch</summary>

| Step | Command | Output |
|---|---|---|
| Task 1 | run `notebooks/01_preprocessing.ipynb` | Table 1.1, `best_preprocessing.json` |
| Task 2 | `python scripts/run_task2.py` | `features/handcrafted/` |
| Task 3 | run `notebooks/03_transformer_backbone.ipynb` | `features/backbone/` |
| Task 4 | `python scripts/run_task4.py --recompute` | `features/bovw/` |
| Task 5 | `python scripts/run_task5.py` | `features/all/X_all_*` |
| Task 6 | `python scripts/run_task6.py` | Table 1.4, `features/all/X_mrmr_*` |
| Task 7/8 | run `notebooks/07_nearest_neighbors.ipynb` | Tables 1.2, 1.3, confusion matrices, timing |
| Table 1.5 | `python scripts/make_table_1_5.py` | `results/milestone1/cost/table_1_5_cost.csv` |

</details>

### Milestone 2

| Model | Implementation | Saved experiments |
|---|---|---|
| ResNet-50 | [Colab notebook](notebooks/milestone2/resnet50.ipynb) | [Eight trials and test metrics](results/milestone2/classification/resnet50/) |
| ConvNeXt-Tiny | [Colab notebook](notebooks/milestone2/convnext_tiny.ipynb) | [Selected trial 5](results/milestone2/classification/convnext_tiny/Final/) |
| Swin-Tiny | [Training script](src/task1_transformer.py) and [architecture](docs/task1_transformer/README.md) | [Initial trials and random search](results/milestone2/classification/swin_tiny/) |

The initial comparison covered eight trials per classifier. ConvNeXt-Tiny led with **96.38% validation macro-F1**, which gives every breed equal weight. The team then tested 12 head configurations for ConvNeXt-Tiny. Swin-Tiny had a separate 24-trial search.

[Table 2.4 · ConvNeXt search](results/milestone2/classification/convnext_tiny/tuning/README.md) · [Classifier comparison notes](results/milestone2/classification/comparison/README.md)

Rebuild the comparison and tuning figures from the saved results.

```powershell
python scripts/milestone2/compare_classifiers.py
python scripts/milestone2/report_convnext_tuning.py
```

### Task 2 · semantic segmentation

The [U-Net notebook](notebooks/09_m2_semantic_segmentation.ipynb) trains a ResNet-34 encoder
and predicts pet, background and border at 256 × 256.
[Table 2.2](results/milestone2/semantic/table_2_2_semantic_segmentation.csv) records the three validation trials and test metrics.

### Task 3 · instance segmentation

[Table 2.3](results/milestone2/instance/table_2_3_instance_segmentation.csv) and the
[segmentation comparison](results/milestone2/instance/README.md) use the full Milestone 1 splits.
The CPU run froze the COCO-pretrained ResNet-50 backbone and FPN, trained the RPN
and detection and mask heads, and limited image resizing to 128–160 px. It ran
two epochs per learning rate. The best VAL mask AP selected trial 1, epoch 2
(LR 0.001). TEST box AP was 70.97% and mask AP was 75.84% at IoU 0.50–0.95.

The following commands use the Option B configuration and reuse completed trials
and cached predictions. Evaluation requires the local U-Net checkpoint
`checkpoints/m2_semantic_unet_resnet34_best.pth`.

```bash
python -m scripts.milestone2.train_instance_b
python -m scripts.milestone2.evaluate_instance_b
```

The original runner `python -m scripts.run_m2_instance_segmentation` uses different
resolution, freezing and epoch settings. Its defaults were not used for Table 2.3.

## Team responsibilities

| Member | Student code | Milestone 1 | Milestone 2 |
|---|---|---|---|
| Mohammed Ashraf | 23P0402 | Task 1 (preprocessing), Task 3 (transformer backbone), repository setup and shared splits | Task 2 (U-Net semantic segmentation, trimap preparation, per-class IoU and pixel accuracy) |
| Mohammed Hisham | 23P0429 | Task 2 (handcrafted descriptors), Task 4 (Bag of Visual Words) | Task 1 (ResNet-50 fine-tuning and architecture diagram) |
| Mariam Nabil | 23P0372 | Task 2 (handcrafted descriptors), Task 4 (Bag of Visual Words) | Task 1 (ConvNeXt-Tiny fine-tuning and architecture diagram) |
| Yousef Ahmed | 24P0183 | Task 5 (feature matrix and dictionary), Task 6 (mRMR) | Task 3 (instance targets, Mask R-CNN fine-tuning, box and mask AP, pet IoU comparison with U-Net) |
| Yousef Soliman | 23P0421 | Task 7 (1-NN and K-NN), Task 8 (results and cost) | Task 1 (Swin-Tiny fine-tuning and architecture diagram, classifier comparison with K-NN, random search) |

## Submission checklist

- [x] [Milestone 1 report](report/Milestone1_Report.pdf) and `m1-final` tag
- [x] [Table 1.3 demo](notebooks/demo_table_1_3.ipynb) and [PetScope walkthrough](docs/demo/petscope.mp4)
- [ ] Add the Milestone 2 report
- [ ] Tag the final submission as `m2-final`
- [ ] Prepare each team member to explain and modify the code

## Resources

[Source code](src/) · [Dashboard](app/) · [Notebooks](notebooks/) · [Scripts](scripts/) · [Milestone 1 results](results/milestone1/) · [Milestone 2 results](results/milestone2/)

The project uses `torchvision.datasets.OxfordIIITPet`, [timm](https://github.com/huggingface/pytorch-image-models) and [mrmr-selection](https://github.com/smazzanti/mrmr). The code is available under the [MIT License](LICENSE).
