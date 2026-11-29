# Dog-Cat Classification (CSE480: Machine Vision)

**Oxford-IIIT Pet 37-breed classification & segmentation**  
Ain Shams University — Faculty of Engineering — Mechatronics Dept. — Fall 2026

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-0.9+-orange?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-f7931e?logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5c3ee8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**Milestone 1 Skills:**  
`Preprocessing` · `Handcrafted Features (Colour, LBP, GLCM, HOG)` · `Frozen ViT/Swin Backbone` · `Bag-of-Visual-Words (SIFT + k-means)` · `mRMR Feature Selection` · `From-Scratch 1-NN/K-NN` · `Grid Search + Cross-Validation`

**Milestone 2 Skills:**  
`Fine-tuning (ResNet, EfficientNet, Swin, ViT, ConvNeXt)` · `Semantic Segmentation (U-Net, DeepLabV3, SegFormer)` · `Instance Segmentation (Mask R-CNN)` · `Hyperparameter Tuning (Random Search)` · `COCO Evaluation (pycocotools)`

**Reproducibility:**  
`Fixed Splits (seed=42)` · `No Data Leakage (TRAIN-only fitting)` · `Cached Features (.npy)` · `Feature Dictionaries (JSON)` · `Cost Logging (time, memory, hardware)`

---

## 📋 Project Overview

Two milestones building reproducible image-recognition pipelines on the **Oxford-IIIT Pet** dataset (7,349 images, 37 cat/dog breeds, ~200 per breed, with trimap masks).

| Milestone | Focus | Key Deliverables |
|-----------|-------|------------------|
| **M1** | Features + Nearest-Neighbour Classification | 3 feature methods, mRMR selection, from-scratch 1-NN/K-NN |
| **M2** | Advanced Classification & Segmentation | 3 fine-tuned classifiers, semantic + instance segmentation |

**Fixed splits** (seed=42, stratified by breed):  
`TRAIN` 5,879 · `VAL` 1,470 · `TEST` 3,669 — **never use TEST for decisions**.

---

## 🗂 Repository Structure

```
Dog-Cat_Classification/
├── data/
│   └── splits/
│       └── splits.json          # Locked TRAIN/VAL/TEST indices (seed=42)
├── features/                    # Cached feature matrices (.npy) + dictionaries
│   ├── handcrafted/             # Task 2: colour, LBP, GLCM, HOG, pooled HOG, ALL
│   ├── bovw/                    # Task 4: Bag-of-Visual-Words (SIFT + k-means)
│   └── backbone/                # Task 3: Frozen ViT/Swin embeddings (768-dim)
├── notebooks/                   # Reproducible demo notebooks
│   ├── 01_preprocessing.ipynb   # Task 1: preprocessing ablation
│   ├── 03_transformer_backbone.ipynb  # Task 3: frozen backbone features
│   └── ...                      # (add M2 notebooks here)
├── results/
│   ├── figures/                 # All required plots (PCA, confusion, curves, etc.)
│   ├── *.csv                    # Result tables (Task 1.1, 1.2, 1.3, 1.4, 1.5, 2.x, 3.x, 4.x)
│   └── backbone_metadata.json   # Cost/hardware metadata
├── scripts/
│   ├── run_task2.py             # Extract handcrafted features (full pipeline)
│   ├── run_task4.py             # Extract BoVW features (full pipeline)
│   └── ...                      # (add M2 scripts here)
├── src/
│   ├── shared.py                # Dataset loading, fixed splits, constants
│   ├── preprocessing.py         # Task 1: filters, contrast, norm, resize
│   ├── handcrafted.py           # Task 2: colour, LBP, GLCM, HOG from scratch
│   ├── bovw.py                  # Task 4: SIFT, k-means vocab, histograms
│   ├── data_utils.py            # Iterators, class names
│   └── ...                      # (add M2 modules here)
├── tests/
│   ├── test_handcrafted.py      # Unit tests for handcrafted features
│   └── test_bovw.py             # Unit tests for BoVW
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## ⚡ Quick Start

```bash
# 1. Clone & install
git clone https://github.com/MohamedElkhateb05/Dog-Cat_Classification-.git
cd Dog-Cat_Classification-
pip install -r requirements.txt

# 2. Verify splits & dataset download (first run downloads ~1.2 GB)
python -c "from src.shared import load_splits; print(load_splits()['counts'])"
# {'train': 5879, 'val': 1470, 'test': 3669}

# 3. Run feature extraction scripts (or open notebooks)
python scripts/run_task2.py          # Handcrafted features (colour, LBP, GLCM, HOG)
python scripts/run_task4.py          # BoVW features (SIFT + k-means)
# Task 3: open notebooks/03_transformer_backbone.ipynb and Run All
```

---

## 🎯 Milestone 1 — Features & Nearest-Neighbour Classification

### Task 1: Preprocessing Ablation
**Notebook:** `notebooks/01_preprocessing.ipynb`  
**Script:** (uses `src/preprocessing.py`)  
**Outputs:** `results/table_1_1_preprocessing.csv`, `results/best_preprocessing.json`, figures

| Step | Variants Tested | Best (VAL 1-NN) |
|------|-----------------|-----------------|
| Filter | none, mean, Gaussian, median | **none** |
| Contrast | none, histogram equalization, **contrast stretching** | **contrast stretching** |
| Normalization | none, min-max, z-score | **none** |
| Resize | 128², 96², 64² | **128×128** |

**Winner:** `05_contrast_stretch` — 128×128, no filter, contrast stretch, no norm → **12.36% 1-NN VAL Acc**

---

### Task 2: Handcrafted Descriptors (from scratch)
**Script:** `python scripts/run_task2.py`  
**Module:** `src/handcrafted.py`  
**Outputs:** `features/handcrafted/{family}_{split}_X.npy`, `feature_dictionary_handcrafted.json`, `results/task2_extraction_time.csv`, figures

| Family | Descriptor | Dim |
|--------|------------|-----|
| **Colour** | Mean, std, skew, kurtosis per RGB/HSV channel + RGB histograms + hue histogram | 96 |
| **LBP** | Uniform LBP histogram (full + grid) | 256 |
| **GLCM** | Contrast, homogeneity, energy, correlation, entropy (multi-distance/angle) | 80 |
| **HOG** | Block-normalized HOG (configurable cells/blocks/bins) | 1764 |
| **Pooled HOG** | Spatially pooled lower-dim HOG | 192 |
| **ALL** | Concatenation of above | 2228 |

---

### Task 3: Pretrained Transformer Backbone (Method 2)
**Notebook:** `notebooks/03_transformer_backbone.ipynb`  
**Outputs:** `features/backbone/X_backbone_{split}.npy`, `feature_dictionary_backbone.json`, `results/task3_backbone_knn_val.csv`, `fig_task3_backbone_pca.png`

| Setting | Value |
|---------|-------|
| **Model** | `swin_tiny_patch4_window7_224` (timm, `ms_in1k` weights) |
| **Input** | 224×224, ImageNet normalization |
| **Output** | 768-dim global pooled embedding (frozen, no fine-tuning) |
| **Extraction time** | ~83 ms/img (CPU) |

**K-NN VAL Results:**
| Metric | Best K | VAL Acc | Macro-F1 |
|--------|--------|---------|----------|
| **cosine** | **5** | **93.89%** | **93.89%** |
| euclidean | 5 | 92.26% | 92.26% |

---

### Task 4: Bag of Visual Words (Method 3)
**Script:** `python scripts/run_task4.py`  
**Module:** `src/bovw.py`  
**Outputs:** `features/bovw/bovw_{split}_X.npy`, `feature_dictionary_bovw.json`, `results/task4_vocab_selection.csv`, figures

| Vocab Size (k) | VAL 1-NN Acc | Chosen |
|----------------|--------------|--------|
| 100 | 7.47% | — |
| **200** | **7.20%** | — |
| 500 | 5.57% | — |

*Note: BoVW underperforms vs. handcrafted/backbone — expected for fine-grained breeds.*

---

### Task 5: Feature Selection with mRMR
**Applies to:** `ALL` concatenated features (2228 dim)  
**Package:** `mrmr-selection` (`mrmr_classif`, mutual information relevance/redundancy, difference)  
**k choices:** {20, 50, 100} — chosen on VAL with K-NN setting from Task 1.3  
**Outputs:** `results/task1_4_feature_selection.csv`, selected feature indices per method

---

### Task 6–7: From-Scratch 1-NN & K-NN
**Implementation:** NumPy only (vectorized distances, loop over test images)  
**Standardization:** TRAIN statistics only  
**Grid Search (VAL):** K ∈ {3,5,9,15} × {Euclidean, Cosine} per feature set  
**Tie-breaking:** nearest neighbour  
**Outputs:** `results/task1_3_knn_grid.csv`, `results/task1_2_feature_sets.csv` (VAL/TEST Acc, Macro-F1, confusion matrices)

---

## 🏷️ Milestone 1 Summary Tables (Required)

| Table | Description | Location |
|-------|-------------|----------|
| **1.1** | Preprocessing ablation (one change at a time) | `results/table_1_1_preprocessing.csv` |
| **1.2** | Feature sets comparison (Acc, Macro-F1, confusion) | `results/task1_2_feature_sets.csv` |
| **1.3** | K-NN grid search per feature set | `results/task1_3_knn_grid.csv` |
| **1.4** | mRMR selection (k=20,50,100) | `results/task1_4_feature_selection.csv` |
| **1.5** | Cost (time, memory, extraction, selection, prediction) | `results/task1_5_cost.csv` |

**Figures:** preprocessing examples, histograms, VAL Acc vs K, VAL Acc vs k (mRMR), confusion matrices, HOG/LBP/keypoint visualizations.

---

## 🚀 Milestone 2 — Advanced Classification & Segmentation

*In progress — add notebooks/scripts here as completed.*

### Task 1: Advanced Classifiers (Fine-tuned)
| Model | Type | Status |
|-------|------|--------|
| ResNet-50 / EfficientNet-B0 | Convolutional | ⏳ |
| Swin-Tiny / ViT-B/16 / DeiT-S | Transformer | ⏳ |
| ConvNeXt-Tiny (or 2nd transformer) | Choice | ⏳ |

**Protocol:** Same augmentations, loss, optimizer, epoch budget, early stopping on VAL. ≤8 HP trials/model. Report params, size, train/inference time. Compare vs. best M1 K-NN.

### Task 2: Semantic Segmentation
- **Model:** U-Net / DeepLabV3 / SegFormer (pretrained encoder)
- **Input:** 256×256 (masks: nearest-neighbour resize)
- **Loss:** Pixel-wise cross-entropy (3 classes: pet, background, border)
- **Metrics:** mIoU, per-class IoU, pixel accuracy (VAL + TEST)

### Task 3: Instance Segmentation
- **Model:** COCO-pretrained Mask R-CNN (torchvision)
- **Targets:** Pet = single class (merge border into pet), bbox from mask
- **Loss:** Built-in multi-task loss
- **Metrics:** Box AP / Mask AP @ 0.5 and 0.5:0.95 (VAL + TEST)
- **Compare:** Pet-class IoU vs. semantic model on same TEST images

### Task 4: Hyper-parameter Tuning (Best Classifier)
- **Method:** Random search, ≤30 trials, ≥5 HPs (lr, weight decay, batch size, dropout, label smoothing, aug strength, frozen layers)
- **Output:** Every trial logged, chosen setting, TEST Acc + Macro-F1 once

---

## 📊 Milestone 2 Summary Tables (Required)

| Table | Description |
|-------|-------------|
| **2.1** | Three fine-tuned classifiers + best M1 K-NN (Acc, Macro-F1, params, size, time, confusion) |
| **2.2** | Semantic segmentation (model, VAL settings, mIoU, per-class IoU, pixel Acc, time) |
| **2.3** | Instance segmentation (Mask R-CNN, VAL settings, Box/Mask AP, time) |
| **2.4** | HP tuning (best classifier, ≥5 HPs, all trials, chosen, TEST once) |

**Figures:** Training curves, VAL Acc vs HP, confusion matrices, predictions vs GT, Acc vs Cost (both milestones).

---

## 🧪 Reproducibility & Protocol

| Aspect | Rule |
|--------|------|
| **Splits** | Fixed indices in `data/splits/splits.json` (seed=42, stratified) |
| **Fitting** | Scalers, vocabularies, mRMR, classifiers → **TRAIN only** |
| **Decisions** | Hyperparameters, feature counts, model selection → **VAL only** |
| **TEST** | **Never used** for any decision; final evaluation once per table |
| **Seeds** | `SEED=42` (PyTorch, NumPy, sklearn, k-means) |
| **Hardware** | Logged in each metadata JSON (CPU/GPU, PyTorch/timm versions) |

---

## 📝 Submission Checklist

- [ ] **Repository** with `src/`, `tests/`, `features/`, `results/`, `notebooks/`, `report/`
- [ ] **Tags:** `m1-final`, `m2-final`
- [ ] **Report per milestone** (PDF in `report/`) with sections: Summary, Data & Splits, Methods, Network Architectures, Protocol, Results, Discussion, Individual Contributions
- [ ] **Demo notebook** reproducing one table in ≤5 minutes
- [ ] **Oral assessment** readiness: every member explains/modifies any part

---

## 👥 Team (5 Members)

| Member | Role / Tasks |
|--------|--------------|
| Mohamed Elkhateb | Repo setup, shared splits, preprocessing, backbone, BoVW |
| Member 2 | Handcrafted descriptors (colour, LBP, GLCM, HOG) |
| Member 3 | mRMR selection, 1-NN/K-NN implementation, grid search |
| Member 4 | M2: Classifier fine-tuning, HP tuning |
| Member 5 | M2: Semantic + Instance segmentation |

---

## 📜 License

MIT License — see `LICENSE` file.

---

## 🔗 References

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- `torchvision.datasets.OxfordIIITPet`
- `timm` pretrained models: https://github.com/huggingface/pytorch-image-models
- `mrmr-selection` package: https://github.com/BaruchGottlieb/mrmr
