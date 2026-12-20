<p align="center"><img src="app/assets/logo.svg" width="62" alt="PetScope paw logo"></p>

<h1 align="center">PetScope 🐾</h1>
<p align="center"><strong>Dog and cat breed classification · Semantic and instance segmentation</strong><br>
CSE480 Machine Vision · Ain Shams University · Faculty of Engineering · Mechatronics Engineering · Fall 2026</p>

<p align="center">
  <a href="#get-the-dashboard-and-weights">Get started</a> ·
  <a href="docs/demo/petscope.mp4">▶ Full demo (16 s)</a> ·
  <a href="#live-lab">Try a photo</a> ·
  <a href="#dashboard-tour">Dashboard tour</a> ·
  <a href="#milestone-2-responsibilities">Meet the team</a>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-163747?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU-007C68?logo=pytorch&logoColor=white">
  <img alt="Dash and Plotly" src="https://img.shields.io/badge/Dash-Plotly-365EA5?logo=plotly&logoColor=white">
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-163747">
</p>

## 🎬 One photo, three predictions

Watch a Bengal and a Samoyed go through **Live Lab**. ConvNeXt-Tiny ranks the breeds, U-Net traces the pet and its border, and Mask R-CNN draws the instance mask and bounding box. Watch the orange outline as the opacity changes around the Bengal’s tail.

<p align="center">
  <a href="docs/demo/petscope.mp4"><img src="docs/demo/petscope.gif" width="840" alt="Live Lab runs three models on Bengal and Samoyed photos and adjusts the semantic mask opacity"></a>
</p>

[Download the full-resolution MP4](https://raw.githubusercontent.com/MohamedElkhateb05/Dog-Cat_Classification-/main/docs/demo/petscope.mp4) · [View a still image](docs/screenshots/live.png)

## 📊 Oxford-IIIT Pet at a glance

| Photos | Breeds | Best K-NN | Best ConvNeXt-Tiny | Live Lab classifier |
|:--:|:--:|:--:|:--:|:--:|
| **7,349** | **37** | **90.76%** | **94.06%** | **92.34%** |
| TRAIN + VAL + TEST | 12 cat · 25 dog | 3,330 correct | 3,451 correct | 3,388 correct |

On the same 3,669 TEST photos, the best ConvNeXt-Tiny classified **121 more pets correctly** than the best K-NN. Live Lab uses the separate head-search trial 9. [Compare the five evaluated settings](results/milestone2/classification/convnext_tiny/tuning/evaluated_models.csv).

📄 [Milestone 1 report](report/Milestone1_Report.pdf) · [Classifiers](results/milestone2/classification/comparison/table_2_1_classifiers.csv) · [Semantic segmentation](results/milestone2/semantic/table_2_2_semantic_segmentation.csv) · [Instance segmentation](results/milestone2/instance/table_2_3_instance_segmentation.csv) · [Tuning trials](results/milestone2/classification/convnext_tiny/tuning/table_2_4_convnext_tuning.csv)

---

## PetScope dashboard

PetScope is a local Dash and Plotly app for exploring both milestones and running PyTorch inference on CPU. [Jump to setup](#run-petscope) · [Try a photo](#live-lab) · [Explore results](#dashboard-tour)

<details>
<summary>📸 Preview the dashboard overview</summary>

![PetScope overview with TEST scores, split counts and a Samoyed sample](docs/screenshots/overview.png)

</details>

### Get the dashboard and weights

Install Git, [Git LFS](https://git-lfs.com/) and Python 3.11. For a fresh PowerShell checkout of the main branch, use the following commands. The temporary setting skips older experiment weights during checkout.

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

If you already have the updated branch checked out, start here. Run this from the repository root to fetch only the three live checkpoints (about 386 MB total).

```powershell
git lfs install
git lfs pull --include="checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt,checkpoints/m2_semantic_unet_resnet34_best.pth,checkpoints/instance/option_b_trial_1.pt" --exclude=""
git lfs ls-files
```

Look for an asterisk next to each of the three files listed below. A dash indicates a pointer. Older trial files can remain pointers. If the transfer fails, check GitHub connectivity, repository access and LFS quota, then retry the selective pull. The GUI uses the saved models directly and requires no retraining.


### Run PetScope

From the repository root in PowerShell, use Python 3.11, the version tested for the demo. Skip environment creation if you already have a project environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -c "from src.shared import load_splits; print(load_splits()['counts'])"
```

The first dataset download needs internet access and about 800 MB. Expect 2,944 TRAIN, 736 VAL and 3,669 TEST images. Keep the original split file and both milestone results directories in place. The charts read saved experiment artifacts.

**Live model files.** Git LFS manages the following files. Missing weights are reported individually so the other available models can still run.

| Output | Required file relative to the repository root |
| --- | --- |
| Breed ranking | `checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt` |
| Semantic trimap | `checkpoints/m2_semantic_unet_resnet34_best.pth` |
| Instance mask and box | `checkpoints/instance/option_b_trial_1.pt` |

Start the server from the repository root each time you want to use it.

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Open [PetScope on this computer](http://127.0.0.1:8050/). Keep the terminal open and press **Ctrl+C** there to stop the server. Restart after replacing results or weights because the app caches them.

### Live lab

1. Open **Live lab** and click a sample, or select a photo in **Dataset**. You can also drop a JPEG, PNG or WebP into the input area (up to 12 MB and 24 megapixels).
2. For a snapshot, click **Use camera**, allow camera access and click **Capture photo**. The camera stops after capture. Images are processed locally.
3. Wait for **Ready**, then click **Predict All Models**. Selecting a new photo clears the previous results and waits for another click. The progress bar shows the active model and elapsed time, then the total duration. PetScope preloads weights in the background when the server starts. Selecting a photo immediately may include the remaining startup time. After preloading, the first photo took about 0.5 seconds and subsequent photos about 0.2 seconds on the demo laptop. Times vary by hardware and image size. Drag each **Mask opacity** slider independently to check the outline against the original image.

![Live lab showing a Bengal photo, top five breeds and both mask overlays](docs/screenshots/live.png)

**Reading the output**

- **ConvNeXt-Tiny** ranks five of 37 breeds. It always chooses among those breeds, even for a photo without a pet. Live inference uses head-search trial 9 (92.34% TEST accuracy). The comparison also shows the separate stage-four trial 5 (94.06% TEST accuracy).
- **U-Net** highlights pet pixels in teal and the trimap border in orange. The percentages show how much of the image each covers.
- **Mask R-CNN** shows the detected pet, bounding box, mask coverage and detection score. Coverage describes area. Detection confidence does not measure mask overlap with ground truth.
- The per-model CPU time includes preprocessing and inference. For a demonstration, switch from the Bengal sample to the Samoyed and compare how both models handle the fur boundary.

### Dashboard tour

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

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing Python module | Run the installation command with the same virtual environment used to launch the app. |
| Missing photo or empty gallery | Run the split command above and verify `data/raw/oxford-iiit-pet/images` and `annotations`. Restart the app. |
| Missing checkpoint | Check the exact path and file size. A Git LFS pointer cannot be used as trained weights. |
| Camera unavailable | Allow access for the local address, close other camera apps or upload a photo. |
| Port 8050 already in use | Check whether PetScope is already running and stop the older instance before restarting. |

---

## 📋 Project overview

Two milestones of reproducible image-recognition pipelines on **Oxford-IIIT Pet** (7,349 images, 37 cat and dog breeds, about 200 per breed, with trimap masks).

| Milestone | Focus | Status |
|-----------|-------|--------|
| **M1** | 3 feature methods, mRMR selection, from-scratch 1-NN / K-NN | ✅ complete (`m1-final`) |
| **M2** | Fine-tuned classifiers, semantic and instance segmentation | ⏳ in progress |

### How the pipeline runs

```mermaid
flowchart LR
    subgraph Splits["1. Dataset and Locked Splits (seed 42)"]
        A["Oxford-IIIT Pet<br/>7,349 images, 37 breeds"] --> B["Stratified Split<br/>TRAIN 2,944 and VAL 736"]
        A --> C["Official Test Set<br/>TEST 3,669, held out"]
    end

    subgraph M1Extract["2. Milestone 1 Feature Extraction"]
        B --> D["Task 1 and 2: Scratch Preproc<br/>Colour, LBP, GLCM, HOG<br/>2,228 dims"]
        B --> E["Task 3: Frozen Swin-Tiny<br/>224x224, num_classes=0<br/>768 dims"]
        B --> F["Task 4: SIFT + K-Means BoVW<br/>TRAIN-only vocab, k=100<br/>100 dims"]
    end

    subgraph M1SelectEval["3. Selection and Scratch K-NN"]
        D --> G["Task 5: ALL Matrix<br/>3,096 dims + JSON dict"]
        E --> G
        F --> G
        G --> H["Task 6: mRMR on TRAIN<br/>k=100, 89.5% TEST"]
        E --> I["Task 7 and 8: Scratch K-NN<br/>K=5, cosine, 90.8% TEST"]
    end

    subgraph M2Plan["4. Milestone 2 (In progress)"]
        B --> J["Fine-Tune 3 Classifiers<br/>and Random Search"]
        B --> K["Semantic Seg 256x256<br/>and Mask R-CNN"]
    end
```

### Fixed splits (`data/splits/splits.json`, seed 42, stratified by breed)

| Split | Source | Images |
|-------|--------|--------|
| TRAIN | official trainval, 80 % | **2,944** |
| VAL | official trainval, 20 % | **736** |
| TEST | official test set | **3,669** |

Everything (scalers, vocabularies, mRMR, classifiers) is **fitted on TRAIN**, every choice is made on **VAL**, and **TEST is never used for a decision**.

---

## 🏆 Milestone 1 results (TEST, tuned K-NN)

| Feature set | Features | K-NN setting (chosen on VAL) | VAL acc. | TEST acc. | TEST macro-F1 |
|---|---:|---|---:|---:|---:|
| **Backbone (Swin-Tiny, frozen)** | 768 | K=5, cosine | 93.9 % | **90.8 %** | 90.6 % |
| ALL + mRMR (k = 100) | 100 | K=15, cosine | 89.9 % | 89.5 % | 89.2 % |
| ALL (handcrafted + backbone + BoVW) | 3,096 | K=15, cosine | 82.5 % | 80.5 % | 80.1 % |
| All handcrafted | 2,228 | K=15, cosine | 15.4 % | 12.1 % | 11.9 % |
| HOG | 1,764 | K=15, cosine | 12.4 % | 9.5 % | 9.2 % |
| LBP | 170 | K=5, Euclidean | 12.9 % | 7.4 % | 7.4 % |
| BoVW (k = 100) | 100 | K=5, cosine | 10.7 % | 7.4 % | 7.1 % |
| Pooled HOG | 144 | K=5, Euclidean | 10.1 % | 6.4 % | 6.4 % |
| GLCM | 60 | K=5, cosine | 8.4 % | 6.4 % | 6.2 % |
| Colour | 90 | K=3, cosine | 10.6 % | 6.2 % | 6.2 % |

**Main finding:** global handcrafted statistics and BoVW stay near chance (2.7 %) on this fine-grained task, while a frozen ImageNet transformer reaches 90.8 % with no training. Concatenating everything (ALL) dilutes the backbone; mRMR fixes most of this by keeping 100 backbone dimensions.

---

## 🗂 Repository structure

```
Dog-Cat_Classification-/
├── data/
│   ├── raw/                       # dataset, downloaded automatically (not in git)
│   └── splits/splits.json         # fixed TRAIN/VAL/TEST indices, seed, counts, class names
├── features/                      # cached float32 matrices + labels + JSON dictionaries
│   ├── handcrafted/               # Task 2: {colour,lbp,glcm,hog,hogpool,all}_{split}_X.npy, {split}_y.npy
│   ├── backbone/                  # Task 3: X_backbone_{split}.npy, y_{split}.npy
│   ├── bovw/                      # Task 4: bovw_{split}_X.npy (k=100), bovw_k{100,200,500}_*, vocab_k*.npy
│   └── all/                       # Task 5/6: X_all_{split}.npy (3,096 cols), X_mrmr_k{20,50,100}_{split}.npy
├── checkpoints/                   # Git LFS weights for the three live models and archived trials
├── docs/task1_transformer/        # Swin architecture and experiment notes
├── notebooks/
│   ├── milestone2/                # ResNet-50 and ConvNeXt-Tiny Colab notebooks
│   ├── 09_m2_semantic_segmentation.ipynb
│   ├── 01_preprocessing.ipynb     # Task 1
│   ├── 03_transformer_backbone.ipynb  # Task 3
│   ├── 07_nearest_neighbors.ipynb # Task 7/8
│   └── demo_table_1_3.ipynb       # demo: reproduces Table 1.3 in ~11 s
├── report/
│   ├── Milestone1_Report.pdf      # full Milestone 1 report (+ .docx source)
│   └── Tasks_5_and_6_Report.pdf
├── results/
│   ├── milestone1/
│   │   ├── eda/                   # dataset distributions, sizes, samples and PCA
│   │   ├── preprocessing/         # Table 1.1 and Figures 1.1, 1.1b and 1.2
│   │   ├── handcrafted/           # Task 2 descriptors
│   │   ├── backbone/              # Task 3 metadata, validation, PCA and diagram
│   │   ├── bovw/                  # Task 4 vocabulary experiments
│   │   ├── feature_selection/     # mRMR scores and plots
│   │   ├── knn/                   # validation grid, test metrics and confusion matrices
│   │   └── cost/                  # Task 8 timing and Table 1.5
│   └── milestone2/
│       ├── classification/        # resnet50, convnext_tiny, swin_tiny
│       ├── semantic/              # Table 2.2, trial histories, mask metrics and figures
│       └── instance/              # Table 2.3, paired IoU scores, figures and logs
├── scripts/
│   ├── prepare_original_inputs.py # restore missing legacy paths for the original scripts
│   └── milestone2/                # classifier comparisons, tuning and segmentation
├── src/
│   ├── task1_transformer.py       # fine-tuned Swin-Tiny
│   ├── shared.py                  # dataset download, fixed splits, constants
│   ├── preprocessing.py           # Task 1: filters, contrast, normalisation, resize (from scratch)
│   ├── data_utils.py              # iterate over splits
│   ├── handcrafted.py             # Task 2: colour, LBP, GLCM, HOG, pooled HOG (from scratch)
│   ├── bovw.py                    # Task 4: SIFT, k-means vocabulary, histograms
│   ├── feature_matrix.py          # Task 5: ALL matrix + merged dictionary
│   ├── mrmr_selection.py          # Task 6: mRMR
│   └── knn.py                     # Task 7: from-scratch 1-NN / K-NN, metrics
├── requirements.txt
└── LICENSE
```

---

## ⚡ Quick start

```bash
git clone https://github.com/MohamedElkhateb05/Dog-Cat_Classification-.git
cd Dog-Cat_Classification-
pip install -r requirements.txt

# check the splits (first run downloads the dataset, about 800 MB)
python -c "from src.shared import load_splits; print(load_splits()['counts'])"
# {'train': 2944, 'val': 736, 'test': 3669}

```

### ▶️ Demo (under a minute)
The original scripts and notebooks still use the flat `results/` paths. Before rerunning them, run `python scripts/prepare_original_inputs.py` once. It copies only missing inputs from the milestone folders and preserves existing files. New comparisons and tuning read the organized folders directly.

Open **`notebooks/demo_table_1_3.ipynb`** and run all cells: it recomputes Table 1.3 (72 VAL settings, chosen K and distance, TEST accuracy) from the cached features with `src/knn.py` in about 11 s and checks every value against `results/` (all differences are 0).

### Reproduce Milestone 1 (in order)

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

---

## 🎯 Milestone 1: methods

### Task 1: Preprocessing (from scratch)
One change at a time, with a fixed 96-D colour-moment descriptor and 1-NN on VAL.

| Step | Variants tested | Chosen |
|---|---|---|
| Filter | none, mean, Gaussian, median (3×3) | **none** |
| Contrast | none, histogram equalisation, contrast stretching | **contrast stretching** |
| Normalisation | none, min-max, z-score | **none** |
| Resize | 128², 96², 64² | **128 × 128** |

Winner: `05_contrast_stretch`, **12.36 %** VAL 1-NN (baseline 11.41 %).

### Task 2: Handcrafted descriptors (from scratch, `src/handcrafted.py`)

| Family | Descriptor | Features |
|---|---|---:|
| Colour | mean, std, skewness, kurtosis per R,G,B,H,S,V + 16-bin RGB histograms + 18-bin hue histogram | 90 |
| LBP | uniform LBP (P=8, R=1), whole image + 4×4 grid | 170 |
| GLCM | 32 levels, d ∈ {1,2,4}, θ ∈ {0°,45°,90°,135°}; contrast, homogeneity, energy, correlation, entropy | 60 |
| HOG | 16-px cells, 2×2-cell blocks, 9 unsigned bins, L2-Hys | 1,764 |
| Pooled HOG | HOG blocks averaged over a 2×2 grid | 144 |
| **All handcrafted** | concatenation | **2,228** |

Extraction: 14.7 ms per image. Verified against scikit-image during Milestone 1.

### Task 3: Frozen transformer backbone
`swin_tiny_patch4_window7_224` (timm, `ms_in1k` ImageNet-1K weights), `num_classes=0`, all layers frozen. Input 224×224 + ImageNet normalisation, output a **768-D** global-average-pooled vector. About 27.5 M parameters, 83 ms per image on CPU.

### Task 4: Bag of Visual Words (`src/bovw.py`)
OpenCV SIFT on grey 224×224 images. MiniBatchKMeans vocabulary on ≤ 200 random TRAIN descriptors per image (seed 42), nearest-word assignment, L1-normalised histogram.

| Vocabulary size k | VAL 1-NN acc. | Chosen |
|---|---:|:---:|
| **100** | **7.47 %** | ✅ |
| 200 | 7.20 % | |
| 500 | 5.57 % | |

### Task 5: Feature matrix and dictionary
ALL = handcrafted (cols 0–2,227) + backbone (2,228–2,995) + BoVW (2,996–3,095) = **3,096** columns. Every JSON dictionary entry has `index, name, method, family, computation, preprocessing, resolution`.

### Task 6: mRMR (`src/mrmr_selection.py`)
`mrmr_classif` from **mrmr-selection 0.2.8**. Relevance is the **ANOVA F-statistic**, redundancy is the **mean absolute Pearson correlation**, combined as a **ratio**. Fitted on TRAIN, k ∈ {20, 50, 100} chosen on VAL with K=15 / cosine. **k = 100** is chosen (VAL 89.95 %, TEST 89.51 %). All selected features come from the backbone.

### Task 7: 1-NN and K-NN from scratch (`src/knn.py`)
NumPy only. TRAIN-statistics standardisation, vectorised Euclidean and cosine distances, majority vote with ties broken by the nearest neighbour. Grid search on VAL over K ∈ {3, 5, 9, 15} × {Euclidean, cosine} per feature set; the chosen setting is evaluated once on TEST.

### Task 8: Results and cost
Tables 1.2–1.5, confusion matrices, VAL-vs-K and mRMR curves, and the cost table (extraction time, memory, selection time, prediction time per K, hardware).

---

## 🏷️ Milestone 1 tables and figures

| Table | Content | File |
|---|---|---|
| **1.1** | Preprocessing ablation | `results/milestone1/preprocessing/table_1_1_preprocessing.csv` |
| **1.2** | Feature sets: 1-NN and K-NN acc. / macro-F1 on VAL and TEST | `results/milestone1/knn/task7_final_metrics.csv`, `results/milestone1/knn/task7_1nn_val.csv` |
| | Confusion matrices (every set, 1-NN and K-NN) | `results/milestone1/knn/task7_confusion_{set}_{1nn,knn}.csv` |
| **1.3** | K-NN grid (K × distance) per feature set | `results/milestone1/knn/task7_knn_val_grid.csv`, `results/milestone1/knn/task7_best_val_settings.csv` |
| **1.4** | mRMR for k = 20, 50, 100 | `results/milestone1/feature_selection/task1_4_feature_selection.csv` (+ `.json` with selected features) |
| **1.5** | Cost | `results/milestone1/cost/table_1_5_cost.csv` (built by `scripts/make_table_1_5.py`), `results/milestone1/cost/task8_cost_table.csv` |
| | BoVW vocabulary choice / extraction times | `results/milestone1/bovw/task4_vocab_selection.csv`, `results/milestone1/handcrafted/task2_extraction_time.csv`, `results/milestone1/bovw/task4_extraction_time.csv`, `results/milestone1/backbone/backbone_metadata.json` |

**Figures:** preprocessing examples (`results/milestone1/preprocessing/fig_1_1_*` filters/contrast, `results/milestone1/preprocessing/fig_1_1b_*` normalisation/resizing) and VAL accuracy (`fig_1_2_*`), colour/LBP/GLCM by breed and HOG/LBP maps (`results/milestone1/handcrafted/task2_*`), SIFT keypoints and vocabulary size (`results/milestone1/bovw/task4_*`), backbone PCA (`results/milestone1/backbone/fig_task3_backbone_pca.png`), Swin-Tiny block diagram and TEST summary (`results/milestone1/backbone/fig_m1_swin_tiny_diagram.png` and `results/milestone1/knn/fig_m1_test_accuracy_summary.png`), VAL accuracy vs K (`results/milestone1/knn/task7_val_accuracy_vs_k.png`), confusion matrices (`results/milestone1/knn/task7_confusion_matrices_knn.png`), mRMR VAL accuracy vs k (`results/milestone1/feature_selection/task8_mrmr_val_accuracy_vs_k.png`).

---

## 🚀 Milestone 2: advanced classification and segmentation

### Task 1: breed classification

| Model | Implementation | Saved experiments |
|---|---|---|
| ResNet-50 | [Colab notebook](notebooks/milestone2/resnet50.ipynb) | [Eight trials and test metrics](results/milestone2/classification/resnet50/) |
| ConvNeXt-Tiny | [Colab notebook](notebooks/milestone2/convnext_tiny.ipynb) | [Selected trial 5](results/milestone2/classification/convnext_tiny/Final/) |
| Swin-Tiny | [Training script](src/task1_transformer.py) and [architecture](docs/task1_transformer/README.md) | [Initial trials and random search](results/milestone2/classification/swin_tiny/) |

The Colab notebooks use Google Drive for training outputs. The repository holds exported results.
The original Swin script writes new runs to `results/task1_transformer/`.
ConvNeXt checkpoints use Git LFS under `checkpoints/classification/convnext_tiny/`.

ConvNeXt-Tiny led the initial validation comparison with 96.38% macro-F1. The 24-trial
Swin search is a separate experiment.

[Table 2.4 and figures](results/milestone2/classification/convnext_tiny/tuning/README.md) cover 12 additional ConvNeXt trials with the original notebook's trial 4 frozen backbone. Search trial 9 reached 96.33% VAL accuracy and 92.34% TEST accuracy. Original trial 5, which also trained stage 4, reached 94.06% TEST accuracy. Keep these two runs separate.

Run `python scripts/milestone2/report_convnext_tuning.py` to verify the archived search and rebuild the figures without retraining. The separate CPU search runner is `scripts/milestone2/tune_convnext.py`. Its local checkpoint is `checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt`. The runner reuses existing trial logs and the recorded TEST result on repeat runs.

[Table 2.1](results/milestone2/classification/comparison/table_2_1_classifiers.csv) and the [comparison notes and figures](results/milestone2/classification/comparison/README.md) cover the three classifiers and the best Milestone 1 K-NN. Regenerate them with `python scripts/milestone2/compare_classifiers.py`.

### Task 2: semantic segmentation

The [U-Net notebook](notebooks/09_m2_semantic_segmentation.ipynb) trains a ResNet-34 encoder
and predicts pet, background and border at 256 × 256.
[Table 2.2](results/milestone2/semantic/table_2_2_semantic_segmentation.csv) records the three validation trials and test metrics.

### Task 3: instance segmentation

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


---

## 🧪 Reproducibility and protocol

| Aspect | Rule |
|---|---|
| Splits | fixed indices in `data/splits/splits.json` (seed 42, stratified) |
| Fitting | scalers, vocabularies, mRMR, classifiers: **TRAIN only** |
| Decisions | preprocessing, vocabulary size, K, distance, mRMR k: **VAL only** |
| TEST | never used for a decision; evaluated once per chosen setting |
| Seeds | 42 (split, descriptor sampling, k-means, NumPy) |
| Hardware | CPU only in Milestone 1; logged per row in `results/milestone1/cost/table_1_5_cost.csv` |

---

## 📝 Submission checklist

- [ ] Restore the required `tests/` directory before submission.
- [x] Repository with `src/`, `features/`, `results/`, `notebooks/`, `report/`
- [x] Tag `m1-final`
- [ ] Tag `m2-final`
- [x] Milestone 1 report (PDF in `report/`)
- [ ] Milestone 2 report
- [x] Demonstration notebook that reproduces one table in a few minutes (`notebooks/demo_table_1_3.ipynb`)
- [ ] Oral assessment: every member can explain and modify any part of the code

---

## 👥 Team

| Member | Student code | Milestone 1 tasks |
|---|---|---|
| Mohammed Ashraf | 23P0402 | Task 1 (preprocessing), Task 3 (transformer backbone), repo setup and shared splits |
| Mohammed Hisham | 23P0429 | Task 2 (handcrafted descriptors), Task 4 (Bag of Visual Words) |
| Mariam Nabil | 23P0372 | Task 2 (handcrafted descriptors), Task 4 (Bag of Visual Words) |
| Yousef Ahmed | 24P0183 | Task 5 (feature matrix and dictionary), Task 6 (mRMR) |
| Yousef Soliman | 23P0421 | Task 7 (1-NN / K-NN), Task 8 (results and cost) |

### Milestone 2 responsibilities

| Task | Member | Assigned work |
|---|---|---|
| 1 · Advanced classifiers | Mohammed Hisham | Fine-tune ResNet-50 as the CNN classifier and draw its architecture diagram. |
| 1 · Advanced classifiers | Mariam Nabil | Fine-tune ConvNeXt-Tiny as the third classifier and draw its architecture diagram. |
| 1 · Advanced classifiers | Yousef Soliman | Fine-tune Swin-Tiny and draw its architecture diagram. Compare all three classifiers with the best Milestone 1 K-NN. Run a random search on the best classifier by VAL performance, varying at least five hyperparameters across at most 30 trials. |
| 2 · Semantic segmentation | Mohammed Ashraf | Train U-Net on 256 × 256 images with three trimap classes, nearest-neighbor mask resizing and pixel-wise cross-entropy. Report mean IoU, per-class IoU and pixel accuracy on VAL and TEST. |
| 3 · Instance segmentation | Yousef Ahmed | Convert trimaps to instance targets and fine-tune COCO-pretrained Mask R-CNN. Report box and mask AP at IoU 0.50 and averaged over 0.50–0.95 on VAL and TEST. Compare pet IoU with Task 2 on the same TEST images. |

**Shared classifier protocol.** Use 224 × 224 inputs and the same augmentation, loss, optimizer, epoch budget and early stopping rule. Limit the initial comparison to eight trials per model.

**Evaluation protocol.** Keep the original [Milestone 1 splits](data/splits/splits.json) with seed 42. Tune and select settings on VAL only. Evaluate each final selection once on TEST.

---

## 📜 License

MIT License, see `LICENSE`.

## 🔗 References

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- `torchvision.datasets.OxfordIIITPet`
- timm pretrained models: https://github.com/huggingface/pytorch-image-models
- mrmr-selection: https://github.com/smazzanti/mrmr
