<p align="center"><img src="app/assets/logo.svg" width="62" alt="PetScope paw logo"></p>

<h1 align="center">PetScope 🐾</h1>
<p align="center"><strong>Dog and cat breed classification · Semantic and instance segmentation</strong><br>
CSE480 Machine Vision · Ain Shams University · Faculty of Engineering · Mechatronics Engineering · Fall 2026</p>

<p align="center">
  <a href="#-get-started">Get started</a> ·
  <a href="docs/demo/petscope.mp4">▶ Full demo (16 s)</a> ·
  <a href="#live-lab">Try a photo</a> ·
  <a href="#dashboard-tour">Dashboard tour</a> ·
  <a href="#-team">Meet the team</a>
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

## 📑 Contents

- [Project overview](#-project-overview)
- [Get started](#-get-started)
- [PetScope dashboard](#-petscope-dashboard): [Live Lab](#live-lab) · [Dashboard tour](#dashboard-tour) · [Troubleshooting](#troubleshooting)
- [Milestone 1: handcrafted features and K-NN](#-milestone-1-handcrafted-features-and-k-nn)
- [Milestone 2: deep classification and segmentation](#-milestone-2-deep-classification-and-segmentation)
- [Metrics used](#-metrics-used)
- [Reproducibility and protocol](#-reproducibility-and-protocol)
- [Repository structure](#-repository-structure)
- [Submission checklist](#-submission-checklist)
- [Team](#-team)

---

## 📋 Project overview

Two milestones of reproducible image-recognition pipelines on **Oxford-IIIT Pet** (7,349 images, 37 cat and dog breeds, about 200 per breed, with trimap masks), plus a local dashboard that runs the final models.

| Milestone | Focus | Status |
|-----------|-------|--------|
| **M1** | 3 feature methods, mRMR selection, from-scratch 1-NN / K-NN | ✅ complete (tag `m1-final`) |
| **M2** | Fine-tuned classifiers, U-Net semantic segmentation, Mask R-CNN instance segmentation | ✅ experiments complete · 📝 report and `m2-final` tag pending |
| **PetScope** | Dash app that explores both milestones and runs the three live models on CPU | ✅ working |

### How the pipeline runs

```mermaid
flowchart LR
    subgraph Splits["1 · Dataset and locked splits (seed 42)"]
        A["Oxford-IIIT Pet<br/>7,349 images, 37 breeds"] --> B["Stratified split<br/>TRAIN 2,944 · VAL 736"]
        A --> C["Official test set<br/>TEST 3,669, held out"]
    end

    subgraph M1["2 · Milestone 1"]
        B --> D["Handcrafted from scratch<br/>Colour, LBP, GLCM, HOG<br/>2,228 dims"]
        B --> E["Frozen Swin-Tiny<br/>768 dims"]
        B --> F["SIFT + K-Means BoVW<br/>k = 100"]
        D --> G["ALL matrix · 3,096 dims"]
        E --> G
        F --> G
        G --> H["mRMR k = 100<br/>89.5% TEST"]
        E --> I["Scratch K-NN, K = 5 cosine<br/>90.8% TEST"]
    end

    subgraph M2["3 · Milestone 2"]
        B --> J["ResNet-50 · Swin-Tiny · ConvNeXt-Tiny<br/>best 94.1% TEST"]
        B --> K["U-Net ResNet-34<br/>80.6% TEST mIoU"]
        B --> L["Mask R-CNN<br/>75.8% TEST mask AP"]
    end

    J --> P["PetScope Live Lab"]
    K --> P
    L --> P
```

### Fixed splits (`data/splits/splits.json`, seed 42, stratified by breed)

| Split | Source | Images |
|-------|--------|--------|
| TRAIN | official trainval, 80 % | **2,944** |
| VAL | official trainval, 20 % | **736** |
| TEST | official test set | **3,669** |

> [!IMPORTANT]
> Everything (scalers, vocabularies, mRMR, classifiers, segmentation models) is **fitted on TRAIN**, every choice is made on **VAL**, and **TEST is never used for a decision**. Each final selection is evaluated once on TEST.

---

## 🚀 Get started

Install Git, [Git LFS](https://git-lfs.com/) and Python 3.11.

### 1. Clone without the old experiment weights

For a fresh PowerShell checkout of the main branch, use the following commands. The temporary setting skips older experiment weights during checkout.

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

### 2. Fetch only the three live checkpoints

If you already have the branch checked out, start here. Run this from the repository root to fetch only the three live checkpoints (about 386 MB total).

```powershell
git lfs install
git lfs pull --include="checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt,checkpoints/m2_semantic_unet_resnet34_best.pth,checkpoints/instance/option_b_trial_1.pt" --exclude=""
git lfs ls-files
```

> [!WARNING]
> Look for an asterisk (`*`) next to each of the three files. A dash (`-`) means the file is still a Git LFS pointer, which cannot be loaded as weights. Older trial files can stay as pointers. If the transfer fails, check GitHub connectivity, repository access and LFS quota, then retry the selective pull.

| Output | Required file relative to the repository root |
| --- | --- |
| Breed ranking | `checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt` |
| Semantic trimap | `checkpoints/m2_semantic_unet_resnet34_best.pth` |
| Instance mask and box | `checkpoints/instance/option_b_trial_1.pt` |

### 3. Create the environment and download the dataset

Skip environment creation if you already have a project environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -c "from src.shared import load_splits; print(load_splits()['counts'])"
# {'train': 2944, 'val': 736, 'test': 3669}
```

> [!NOTE]
> The first run downloads the dataset to `data/raw/` (internet access, about 800 MB). `requirements-gui.txt` installs `requirements.txt` plus Dash and Plotly. If you only want to rerun the experiments, `pip install -r requirements.txt` is enough.

### 4. Start PetScope

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Open [PetScope on this computer](http://127.0.0.1:8050/). Keep the terminal open and press **Ctrl+C** there to stop the server.

> [!TIP]
> The app caches results and weights. Restart it after replacing either. Missing weights are reported one by one, so the other models still run.

---

## 🖥 PetScope dashboard

PetScope is a local Dash and Plotly app (`app/main.py`, models in `app/models.py`) for exploring both milestones and running PyTorch inference on CPU. The GUI uses the saved models directly and requires no retraining. The charts read the saved experiment artifacts, so keep `data/splits/splits.json` and both `results/milestone*` folders in place.

<details>
<summary>📸 Preview the dashboard overview</summary>

![PetScope overview with TEST scores, split counts and a Samoyed sample](docs/screenshots/overview.png)

</details>

### Live Lab

1. Open **Live lab** and click a sample, or select a photo in **Dataset**. You can also drop a JPEG, PNG or WebP into the input area (up to 12 MB and 24 megapixels).
2. For a snapshot, click **Use camera**, allow camera access and click **Capture photo**. The camera stops after capture. Images are processed locally.
3. Wait for **Ready**, then click **Predict All Models**. Selecting a new photo clears the previous results. The progress bar shows the active model and elapsed time, then the total duration.
4. Drag each **Mask opacity** slider independently to check the outline against the original image.

PetScope preloads weights in the background when the server starts, so a photo selected right away may include the remaining startup time. After preloading, the first photo took about 0.5 s and later photos about 0.2 s on the demo laptop. Times vary by hardware and image size.

![Live lab showing a Bengal photo, top five breeds and both mask overlays](docs/screenshots/live.png)

```mermaid
sequenceDiagram
    actor U as You
    participant B as Browser
    participant D as Dash server (app/main.py)
    participant M as Models (app/models.py)
    U->>B: Pick sample, upload or capture photo
    B->>D: Image (checked: type, 12 MB, 24 MP)
    U->>B: Predict All Models
    D->>M: ConvNeXt-Tiny
    M-->>D: Top-5 breeds
    D->>M: U-Net ResNet-34
    M-->>D: Pet / border trimap
    D->>M: Mask R-CNN
    M-->>D: Mask, box, score
    D-->>B: Overlays, rankings, CPU time per model
```

**Reading the output**

- **ConvNeXt-Tiny** ranks five of 37 breeds. It always chooses among those breeds, even for a photo without a pet. Live inference uses head-search trial 9 (92.34% TEST accuracy). The comparison also shows the separate stage-four trial 5 (94.06% TEST accuracy).
- **U-Net** highlights pet pixels in teal and the trimap border in orange. The percentages show how much of the image each covers.
- **Mask R-CNN** shows the detected pet, bounding box, mask coverage and detection score. Coverage describes area. Detection confidence does not measure mask overlap with ground truth.
- The per-model CPU time includes preprocessing and inference. Try switching from the Bengal sample to the Samoyed and compare how both segmentation models handle the fur boundary.

### Dashboard tour

**Overview** toggles between TEST accuracy and macro-F1. Use **Next** to change the featured pet.

**Dataset** filters photos by species, split and breed. Reset to **All breeds** if a species filter leaves no matches. Select a thumbnail to send it straight to Live lab.

![Dataset explorer and image gallery](docs/screenshots/data.png)

**Models** compares the best Milestone 1 K-NN baseline with the neural networks. Select a training history, inspect breed-level F1 and hover over confusion matrix cells to investigate mistakes. Download Table 2.1 for the recorded measurements.

![Model comparison and training history](docs/screenshots/models.png)

**Experiments** lets you switch the K-NN feature set and inspect the 12 ConvNeXt trials by learning rate, weight decay, batch size, dropout or label smoothing. Several settings varied together, so the plots show associations, not isolated effects.

![K-NN and ConvNeXt validation experiments](docs/screenshots/experiments.png)

The [expanded cost figure](results/milestone2/classification/comparison/extended_cost.png) covers 148 timed configurations. The [CSV](results/milestone2/classification/comparison/extended_cost.csv) keeps all 149, including initial Swin-Tiny trial 5, whose training time is missing. Check the units and hardware before comparing costs.

**Segmentation** pairs the same 3,669 TEST images. Each dot compares pet IoU with border pixels included. Points above the diagonal favor Mask R-CNN and those below favor U-Net. Scroll down for Tables 2.2 and 2.3.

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

## 🏆 Milestone 1: handcrafted features and K-NN

### Results (TEST, tuned K-NN)

| Feature set | Features | K-NN setting (chosen on VAL) | VAL acc. | TEST acc. | TEST macro-F1 |
|---|---:|---|---:|---:|---:|
| **Backbone (Swin-Tiny, frozen)** | 768 | K=5, cosine | 93.9 % | **90.8 %** | 90.6 % |
| ALL + mRMR (k = 100) | 100 | K=15, cosine | 89.9 % | 89.5 % | 89.2 % |
| ALL (handcrafted + backbone + BoVW) | 3,096 | K=15, cosine | 82.5 % | 80.5 % | 80.1 % |
| All handcrafted | 2,228 | K=15, cosine | 15.4 % | 12.1 % | 11.9 % |

<details>
<summary>Show the individual handcrafted and BoVW feature sets</summary>

| Feature set | Features | K-NN setting (chosen on VAL) | VAL acc. | TEST acc. | TEST macro-F1 |
|---|---:|---|---:|---:|---:|
| HOG | 1,764 | K=15, cosine | 12.4 % | 9.5 % | 9.2 % |
| LBP | 170 | K=5, Euclidean | 12.9 % | 7.4 % | 7.4 % |
| BoVW (k = 100) | 100 | K=5, cosine | 10.7 % | 7.4 % | 7.1 % |
| Pooled HOG | 144 | K=5, Euclidean | 10.1 % | 6.4 % | 6.4 % |
| GLCM | 60 | K=5, cosine | 8.4 % | 6.4 % | 6.2 % |
| Colour | 90 | K=3, cosine | 10.6 % | 6.2 % | 6.2 % |

</details>

**Main finding:** global handcrafted statistics and BoVW stay near chance ($1/37 \approx 2.7\%$) on this fine-grained task, while a frozen ImageNet transformer reaches 90.8 % with no training. Concatenating everything (ALL) dilutes the backbone. mRMR fixes most of this by keeping 100 backbone dimensions.

### ▶️ Demo (about 11 seconds)

Open **`notebooks/demo_table_1_3.ipynb`** and run all cells. It recomputes Table 1.3 (72 VAL settings, chosen K and distance, TEST accuracy) from the cached features with `src/knn.py` and checks every value against `results/` (all differences are 0).

> [!NOTE]
> The original Milestone 1 scripts and notebooks still read the flat `results/` paths. Before rerunning them, run `python scripts/prepare_original_inputs.py` once. It copies only missing inputs from the milestone folders and leaves existing files alone. The Milestone 2 comparisons and tuning read the organized folders directly.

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

### Methods

<details>
<summary><b>Task 1 · Preprocessing (from scratch)</b></summary>

One change at a time, with a fixed 96-D colour-moment descriptor and 1-NN on VAL.

| Step | Variants tested | Chosen |
|---|---|---|
| Filter | none, mean, Gaussian, median (3×3) | **none** |
| Contrast | none, histogram equalisation, contrast stretching | **contrast stretching** |
| Normalisation | none, min-max, z-score | **none** |
| Resize | 128², 96², 64² | **128 × 128** |

Winner: `05_contrast_stretch`, **12.36 %** VAL 1-NN (baseline 11.41 %).

</details>

<details>
<summary><b>Task 2 · Handcrafted descriptors (from scratch, <code>src/handcrafted.py</code>)</b></summary>

| Family | Descriptor | Features |
|---|---|---:|
| Colour | mean, std, skewness, kurtosis per R,G,B,H,S,V + 16-bin RGB histograms + 18-bin hue histogram | 90 |
| LBP | uniform LBP (P=8, R=1), whole image + 4×4 grid | 170 |
| GLCM | 32 levels, d ∈ {1,2,4}, θ ∈ {0°,45°,90°,135°}; contrast, homogeneity, energy, correlation, entropy | 60 |
| HOG | 16-px cells, 2×2-cell blocks, 9 unsigned bins, L2-Hys | 1,764 |
| Pooled HOG | HOG blocks averaged over a 2×2 grid | 144 |
| **All handcrafted** | concatenation | **2,228** |

Extraction: 14.7 ms per image. Verified against scikit-image during Milestone 1.

</details>

<details>
<summary><b>Task 3 · Frozen transformer backbone</b></summary>

`swin_tiny_patch4_window7_224` (timm, ImageNet-1K weights), `num_classes=0`, all layers frozen. Input 224×224 with ImageNet normalisation, output a **768-D** global-average-pooled vector. About 27.5 M parameters, 83 ms per image on CPU.

</details>

<details>
<summary><b>Task 4 · Bag of Visual Words (<code>src/bovw.py</code>)</b></summary>

OpenCV SIFT on grey 224×224 images. MiniBatchKMeans vocabulary on ≤ 200 random TRAIN descriptors per image (seed 42), nearest-word assignment, L1-normalised histogram.

| Vocabulary size k | VAL 1-NN acc. | Chosen |
|---|---:|:---:|
| **100** | **7.47 %** | ✅ |
| 200 | 7.20 % | |
| 500 | 5.57 % | |

</details>

<details>
<summary><b>Task 5 · Feature matrix and dictionary (<code>src/feature_matrix.py</code>)</b></summary>

ALL = handcrafted (cols 0–2,227) + backbone (2,228–2,995) + BoVW (2,996–3,095) = **3,096** columns. Every JSON dictionary entry has `index, name, method, family, computation, preprocessing, resolution`.

</details>

<details>
<summary><b>Task 6 · mRMR (<code>src/mrmr_selection.py</code>)</b></summary>

`mrmr_classif` from **mrmr-selection 0.2.8**. Relevance is the **ANOVA F-statistic**, redundancy is the **mean absolute Pearson correlation**, combined as a **ratio**. At each step the next feature $f$ is chosen from the unselected ones to maximise

$$
\text{score}(f) = \frac{F(f, y)}{\frac{1}{|S|}\sum_{s \in S} \lvert \rho(f, s) \rvert}
$$

where $S$ is the set already selected. Fitted on TRAIN, with k ∈ {20, 50, 100} chosen on VAL using K=15 / cosine.

| k | VAL acc. | TEST acc. |
|---:|---:|---:|
| 20 | 82.74 % | 82.61 % |
| 50 | 89.13 % | 88.06 % |
| **100** | **89.95 %** | **89.51 %** |

All selected features come from the backbone.

</details>

<details>
<summary><b>Task 7 · 1-NN and K-NN from scratch (<code>src/knn.py</code>)</b></summary>

NumPy only. TRAIN-statistics standardisation, vectorised Euclidean and cosine distances, majority vote with ties broken by the nearest neighbour:

$$
d_{\text{euc}}(\mathbf{a},\mathbf{b}) = \lVert \mathbf{a}-\mathbf{b} \rVert_2,
\qquad
d_{\text{cos}}(\mathbf{a},\mathbf{b}) = 1 - \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert \mathbf{a} \rVert_2 \, \lVert \mathbf{b} \rVert_2}
$$

Grid search on VAL over K ∈ {3, 5, 9, 15} × {Euclidean, cosine} per feature set. The chosen setting is evaluated once on TEST.

</details>

<details>
<summary><b>Task 8 · Results and cost</b></summary>

Tables 1.2–1.5, confusion matrices, VAL-vs-K and mRMR curves, and the cost table (extraction time, memory, selection time, prediction time per K, hardware).

</details>

### Milestone 1 tables and figures

<details>
<summary>Show where every table and figure lives</summary>

| Table | Content | File |
|---|---|---|
| **1.1** | Preprocessing ablation | `results/milestone1/preprocessing/table_1_1_preprocessing.csv` |
| **1.2** | Feature sets: 1-NN and K-NN acc. / macro-F1 on VAL and TEST | `results/milestone1/knn/task7_final_metrics.csv`, `results/milestone1/knn/task7_1nn_val.csv` |
| | Confusion matrices (every set, 1-NN and K-NN) | `results/milestone1/knn/task7_confusion_{set}_{1nn,knn}.csv` |
| **1.3** | K-NN grid (K × distance) per feature set | `results/milestone1/knn/task7_knn_val_grid.csv`, `results/milestone1/knn/task7_best_val_settings.csv` |
| **1.4** | mRMR for k = 20, 50, 100 | `results/milestone1/feature_selection/task1_4_feature_selection.csv` (+ `.json` with selected features) |
| **1.5** | Cost | `results/milestone1/cost/table_1_5_cost.csv` (built by `scripts/make_table_1_5.py`), `results/milestone1/cost/task8_cost_table.csv` |
| | BoVW vocabulary choice / extraction times | `results/milestone1/bovw/task4_vocab_selection.csv`, `results/milestone1/handcrafted/task2_extraction_time.csv`, `results/milestone1/bovw/task4_extraction_time.csv`, `results/milestone1/backbone/backbone_metadata.json` |

**Figures:** preprocessing examples (`results/milestone1/preprocessing/fig_1_1_*` filters/contrast, `fig_1_1b_*` normalisation/resizing) and VAL accuracy (`fig_1_2_*`), colour/LBP/GLCM by breed and HOG/LBP maps (`results/milestone1/handcrafted/task2_*`), SIFT keypoints and vocabulary size (`results/milestone1/bovw/task4_*`), backbone PCA (`results/milestone1/backbone/fig_task3_backbone_pca.png`), Swin-Tiny block diagram (`results/milestone1/backbone/fig_m1_swin_tiny_diagram.png`), TEST summary (`results/milestone1/knn/fig_m1_test_accuracy_summary.png`), VAL accuracy vs K (`results/milestone1/knn/task7_val_accuracy_vs_k.png`), confusion matrices (`results/milestone1/knn/task7_confusion_matrices_knn.png`), mRMR VAL accuracy vs k (`results/milestone1/feature_selection/task8_mrmr_val_accuracy_vs_k.png`).

</details>

---

## 🧠 Milestone 2: deep classification and segmentation

### Task 1 · Breed classification

All three classifiers use 224 × 224 inputs and the same augmentation, loss, optimizer, epoch budget and early stopping rule, with up to eight initial trials each.

**Table 2.1 · Classifiers vs the best Milestone 1 K-NN**

| Model | Evaluated setting | VAL macro-F1 | TEST acc. | TEST macro-F1 | TEST correct | Parameters |
|---|---|---:|---:|---:|---:|---:|
| M1 K-NN (frozen Swin features) | K=5, cosine | 93.89 % | 90.76 % | 90.62 % | 3,330 | n/a |
| ResNet-50 | initial trial 3 | 94.77 % | 91.69 % | 91.63 % | 3,364 | 23.6 M |
| Swin-Tiny | random-search trial 12 | 95.71 % | 93.98 % | 93.93 % | 3,448 | 27.9 M |
| **ConvNeXt-Tiny** | **initial trial 5** | **96.38 %** | **94.06 %** | **94.00 %** | **3,451** | 27.8 M |
| ConvNeXt-Tiny (head search, Live Lab) | random-search trial 9 | 96.37 % | 92.34 % | 92.32 % | 3,388 | 27.8 M |

Source: [`table_2_1_classifiers.csv`](results/milestone2/classification/comparison/table_2_1_classifiers.csv) and [`evaluated_models.csv`](results/milestone2/classification/convnext_tiny/tuning/evaluated_models.csv). Regenerate the table, notes and figures with `python scripts/milestone2/compare_classifiers.py` ([comparison notes](results/milestone2/classification/comparison/README.md)).

| Model | Implementation | Saved experiments |
|---|---|---|
| ResNet-50 | [Colab notebook](notebooks/milestone2/resnet50.ipynb) | [Eight trials and test metrics](results/milestone2/classification/resnet50/) |
| ConvNeXt-Tiny | [Colab notebook](notebooks/milestone2/convnext_tiny.ipynb) | [Trials 2–8, selected trial 5](results/milestone2/classification/convnext_tiny/) |
| Swin-Tiny | [Training script](src/task1_transformer.py) and [architecture](docs/task1_transformer/README.md) | [8 initial trials and 24-trial random search](results/milestone2/classification/swin_tiny/) |

> [!CAUTION]
> Two ConvNeXt-Tiny runs appear in this project. Keep them separate.
> - **Original trial 5** fine-tuned stage 4 of the backbone: 94.06 % TEST accuracy. This is the comparison winner.
> - **Head-search trial 9** froze the whole backbone (the original notebook's trial 4 setting) and searched 12 head settings: 96.33 % VAL, 92.34 % TEST. This is the checkpoint Live Lab loads.

**Table 2.4 · ConvNeXt-Tiny random search.** Five hyperparameters (learning rate, weight decay, batch size, dropout, label smoothing) over 12 trials, selected by VAL macro-F1. Only the selected trial was evaluated on TEST.

<details>
<summary>Show all 12 trials</summary>

| Trial | LR | Weight decay | Batch | Dropout | Smoothing | Best epoch | VAL acc. | VAL macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.002 | 0.03 | 16 | 0.2 | 0.00 | 7 | 96.06 % | 96.09 % |
| 2 | 0.0001 | 0.05 | 16 | 0.2 | 0.00 | 19 | 95.52 % | 95.54 % |
| 3 | 0.0001 | 0.001 | 64 | 0.0 | 0.05 | 15 | 95.24 % | 95.24 % |
| 4 | 0.0003 | 0.05 | 64 | 0.1 | 0.10 | 9 | 95.38 % | 95.39 % |
| 5 | 0.0003 | 0.03 | 64 | 0.3 | 0.05 | 10 | 95.65 % | 95.65 % |
| 6 | 0.0003 | 0.03 | 32 | 0.0 | 0.00 | 8 | 95.65 % | 95.66 % |
| 7 | 0.0001 | 0.05 | 64 | 0.3 | 0.05 | 19 | 95.11 % | 95.09 % |
| 8 | 0.0001 | 0.03 | 64 | 0.2 | 0.10 | 16 | 95.11 % | 95.11 % |
| **9** ✅ | **0.002** | **0.05** | **16** | **0.2** | **0.10** | **7** | **96.33 %** | **96.37 %** |
| 10 | 0.001 | 0.05 | 32 | 0.2 | 0.00 | 8 | 96.06 % | 96.07 % |
| 11 | 0.0001 | 0.03 | 32 | 0.1 | 0.10 | 11 | 95.11 % | 95.09 % |
| 12 | 0.002 | 0.001 | 64 | 0.1 | 0.05 | 8 | 96.33 % | 96.35 % |

</details>

- Verify the archived search and rebuild its figures without retraining: `python scripts/milestone2/report_convnext_tuning.py` ([Table 2.4 notes](results/milestone2/classification/convnext_tiny/tuning/README.md)).
- The CPU search runner is `scripts/milestone2/tune_convnext.py`. It reuses existing trial logs and the recorded TEST result on repeat runs and writes `checkpoints/classification/convnext_tiny/tuning/best_convnext_tiny.pt`.
- The Colab notebooks save training outputs to Google Drive. The repository holds the exported results. The Swin script writes new runs to `results/task1_transformer/`.

### Task 2 · Semantic segmentation (U-Net)

The [U-Net notebook](notebooks/09_m2_semantic_segmentation.ipynb) trains a U-Net with an ImageNet-pretrained ResNet-34 encoder on 256 × 256 images. It predicts three trimap classes (background, pet, border) with pixel-wise cross-entropy, and masks are resized with nearest-neighbour interpolation. Three learning rates were tried on VAL (0.75×, 1.0× and 1.25× an LR-range-test anchor), 15 epochs each.

**Table 2.2 · U-Net results**

| Run | LR | mIoU | IoU background | IoU pet | IoU border | Pixel acc. |
|---|---:|---:|---:|---:|---:|---:|
| VAL trial 1 ✅ | 3.33e-4 | 80.40 % | 94.40 % | 88.81 % | 58.00 % | 93.63 % |
| VAL trial 2 | 4.44e-4 | 80.02 % | 94.14 % | 88.38 % | 57.55 % | 93.44 % |
| VAL trial 3 | 5.55e-4 | 79.76 % | 94.06 % | 88.33 % | 56.89 % | 93.38 % |
| **TEST (trial 1)** | 3.33e-4 | **80.57 %** | **93.71 %** | **88.29 %** | **59.69 %** | **93.31 %** |

The thin border class is the hardest, which pulls the mean IoU down. Source: [`table_2_2_semantic_segmentation.csv`](results/milestone2/semantic/table_2_2_semantic_segmentation.csv).

### Task 3 · Instance segmentation (Mask R-CNN)

`src/instance_targets.py` converts each trimap into an instance target (mask and box), and `src/instance_segmentation.py` fine-tunes a COCO-pretrained Mask R-CNN. The CPU run (Option B) froze the ResNet-50 backbone and FPN, trained the RPN and the box and mask heads, limited image resizing to 128–160 px and ran two epochs per learning rate. The best VAL mask AP selected trial 1, epoch 2.

**Table 2.3 · Mask R-CNN results**

| Run | LR | Box AP | Box AP50 | Mask AP | Mask AP50 |
|---|---:|---:|---:|---:|---:|
| VAL trial 1 ✅ | 0.001 | 62.93 % | 96.71 % | 74.02 % | 98.26 % |
| VAL trial 2 | 0.005 | 58.76 % | 96.14 % | 73.41 % | 98.33 % |
| **TEST (trial 1)** | 0.001 | **70.97 %** | **97.38 %** | **75.84 %** | **98.40 %** |

AP is averaged over IoU 0.50–0.95. 43.9 M parameters (17.1 M trainable), about 102 ms per TEST image. Source: [`table_2_3_instance_segmentation.csv`](results/milestone2/instance/table_2_3_instance_segmentation.csv).

**U-Net vs Mask R-CNN on the same 3,669 TEST images (pet IoU)**

| Comparison | Mean pet IoU | Images won |
|---|---:|---:|
| U-Net, border merged into pet | **90.71 %** | 2,972 |
| Mask R-CNN | 87.26 % | 690 |
| Ties | | 7 |

U-Net's pet-only IoU is 66.55 % before the border class is merged in, so the comparison counts border pixels as pet for both models. See the [segmentation comparison](results/milestone2/instance/README.md) and [`paired_summary.json`](results/milestone2/instance/paired_summary.json).

Train and evaluate Option B (reuses completed trials and cached predictions; evaluation needs the U-Net checkpoint `checkpoints/m2_semantic_unet_resnet34_best.pth`):

```bash
python -m scripts.milestone2.train_instance_b
python -m scripts.milestone2.evaluate_instance_b
```

> [!NOTE]
> The older runner `python -m scripts.run_m2_instance_segmentation` uses different resolution, freezing and epoch settings. Its defaults were not used for Table 2.3.

---

## 📐 Metrics used

For $C$ classes, with $TP_c$, $FP_c$ and $FN_c$ counted per class $c$:

$$
\text{F1}_c = \frac{2\,TP_c}{2\,TP_c + FP_c + FN_c},
\qquad
\text{macro-F1} = \frac{1}{C}\sum_{c=1}^{C} \text{F1}_c
$$

Macro-F1 gives every breed equal weight, so a rare or hard breed counts as much as an easy one.

For segmentation, with predicted mask $P$ and ground truth $G$:

$$
\text{IoU}(P, G) = \frac{\lvert P \cap G \rvert}{\lvert P \cup G \rvert},
\qquad
\text{mIoU} = \frac{1}{3}\left(\text{IoU}_{\text{bg}} + \text{IoU}_{\text{pet}} + \text{IoU}_{\text{border}}\right)
$$

**AP** (COCO style) is the area under the precision-recall curve. AP50 counts a detection as correct at $\text{IoU} \ge 0.5$. "AP" alone is the mean over thresholds $0.50, 0.55, \dots, 0.95$.

---

## 🧪 Reproducibility and protocol

| Aspect | Rule |
|---|---|
| Splits | fixed indices in `data/splits/splits.json` (seed 42, stratified) |
| Fitting | scalers, vocabularies, mRMR, classifiers, segmentation models: **TRAIN only** |
| Decisions | preprocessing, vocabulary size, K, distance, mRMR k, M2 hyperparameters: **VAL only** |
| TEST | never used for a decision; evaluated once per chosen setting |
| Seeds | 42 (split, descriptor sampling, k-means, NumPy) |
| Hardware | CPU only in Milestone 1 (logged per row in `results/milestone1/cost/table_1_5_cost.csv`); Milestone 2 hardware is recorded per model in the `cost_scope` column of Table 2.1 |

---

## 🗂 Repository structure

<details>
<summary>Show the full tree</summary>

```
Dog-Cat_Classification-/
├── app/                           # PetScope dashboard
│   ├── main.py                    # Dash layout and callbacks (python -m app.main)
│   ├── models.py                  # loads the three live checkpoints, runs CPU inference
│   └── assets/                    # logo, favicon, camera, progress bar, CSS
├── data/
│   ├── raw/                       # dataset, downloaded automatically (not in git)
│   └── splits/splits.json         # fixed TRAIN/VAL/TEST indices, seed, counts, class names
├── features/                      # cached float32 matrices + labels + JSON dictionaries
│   ├── handcrafted/               # Task 2
│   ├── backbone/                  # Task 3
│   ├── bovw/                      # Task 4
│   └── all/                       # Task 5/6: X_all_* (3,096 cols), X_mrmr_k{20,50,100}_*
├── checkpoints/                   # Git LFS weights: 3 live models + archived trials
│   ├── classification/convnext_tiny/   # Trial_2 … Trial_8, tuning/best_convnext_tiny.pt
│   ├── instance/                       # Mask R-CNN option_b_trial_*.pt
│   └── m2_semantic_unet_resnet34_best.pth
├── docs/
│   ├── demo/                      # petscope.gif, petscope.mp4
│   ├── screenshots/               # dashboard screenshots used above
│   └── task1_transformer/         # Swin-Tiny architecture and experiment notes
├── notebooks/
│   ├── 01_preprocessing.ipynb     # M1 Task 1
│   ├── 03_transformer_backbone.ipynb  # M1 Task 3
│   ├── 07_nearest_neighbors.ipynb # M1 Task 7/8
│   ├── demo_table_1_3.ipynb       # demo: reproduces Table 1.3 in ~11 s
│   ├── 09_m2_semantic_segmentation.ipynb  # M2 Task 2 (U-Net)
│   └── milestone2/                # ResNet-50 and ConvNeXt-Tiny Colab notebooks
├── report/
│   ├── Milestone1_Report.pdf      # full Milestone 1 report (+ .docx source)
│   └── Tasks_5_and_6_Report.pdf
├── results/
│   ├── milestone1/                # eda, preprocessing, handcrafted, backbone, bovw,
│   │                              # feature_selection, knn, cost
│   └── milestone2/
│       ├── classification/        # resnet50, swin_tiny, convnext_tiny (+ tuning), comparison
│       ├── semantic/              # Table 2.2, trial histories, confusion matrices, figures
│       └── instance/              # Table 2.3, paired IoU vs U-Net, figures, logs
├── scripts/
│   ├── run_task{2,4,5,6}.py       # M1 feature pipelines
│   ├── make_table_1_5.py, make_m1_figures.py, make_fig_1_1b.py
│   ├── prepare_original_inputs.py # restore legacy flat paths for the original M1 scripts
│   ├── run_m2_instance_segmentation.py  # older instance runner (not used for Table 2.3)
│   └── milestone2/                # compare_classifiers, tune_convnext, report_convnext_tuning,
│                                  # train_instance_b, evaluate_instance_b, report_instance, …
├── src/
│   ├── shared.py                  # dataset download, fixed splits, constants
│   ├── preprocessing.py           # M1 Task 1 (from scratch)
│   ├── data_utils.py              # iterate over splits
│   ├── handcrafted.py             # M1 Task 2 (from scratch)
│   ├── bovw.py                    # M1 Task 4
│   ├── feature_matrix.py          # M1 Task 5
│   ├── mrmr_selection.py          # M1 Task 6
│   ├── knn.py                     # M1 Task 7: from-scratch 1-NN / K-NN, metrics
│   ├── task1_transformer.py       # M2 Task 1: fine-tuned Swin-Tiny + random search
│   ├── instance_targets.py        # M2 Task 3: trimap → instance mask and box
│   └── instance_segmentation.py   # M2 Task 3: Mask R-CNN training and evaluation
├── tests/                         # unit tests (sources to be restored, see checklist)
├── requirements.txt               # experiments
├── requirements-gui.txt           # experiments + Dash and Plotly
└── LICENSE
```

</details>

---

## 📝 Submission checklist

- [x] Repository with `src/`, `features/`, `results/`, `notebooks/`, `report/`
- [x] Tag `m1-final`
- [x] Milestone 1 report (PDF in `report/`)
- [x] Demonstration notebook that reproduces one table in a few minutes (`notebooks/demo_table_1_3.ipynb`)
- [x] Milestone 2 experiments: three classifiers, random search, U-Net, Mask R-CNN
- [x] PetScope dashboard with live inference
- [ ] Restore the `tests/` source files (only compiled caches are in the folder now)
- [ ] Milestone 2 report
- [ ] Tag `m2-final`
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

---

## 📜 License

MIT License, see [`LICENSE`](LICENSE).

## 🔗 References

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- `torchvision.datasets.OxfordIIITPet`
- timm pretrained models: https://github.com/huggingface/pytorch-image-models
- mrmr-selection: https://github.com/smazzanti/mrmr
- segmentation_models_pytorch (U-Net): https://github.com/qubvel-org/segmentation_models.pytorch
- torchvision Mask R-CNN: https://pytorch.org/vision/stable/models/mask_rcnn.html
