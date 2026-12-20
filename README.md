# Dog-Cat Classification (CSE480: Machine Vision)

**Oxford-IIIT Pet: 37-breed classification and segmentation**
Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department, Fall 2026

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-0.9+-orange?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-f7931e?logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5c3ee8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

📄 **Milestone 1 report:** [`report/Milestone1_Report.pdf`](report/Milestone1_Report.pdf) · 🏷️ **Milestone 1 tag:** `m1-final`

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

    subgraph M2Plan["4. Milestone 2 (Planned)"]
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
├── notebooks/
│   ├── 01_preprocessing.ipynb     # Task 1
│   ├── 03_transformer_backbone.ipynb  # Task 3
│   ├── 07_nearest_neighbors.ipynb # Task 7/8
│   └── demo_table_1_3.ipynb       # demo: reproduces Table 1.3 in ~11 s
├── report/
│   ├── Milestone1_Report.pdf      # full Milestone 1 report (+ .docx source)
│   └── Tasks_5_and_6_Report.pdf
├── results/                       # tables (CSV) and figures (PNG); see the table map below
│   └── figures/
├── scripts/
│   ├── run_task2.py   run_task4.py   run_task5.py   run_task6.py
│   ├── make_table_1_5.py          # builds Table 1.5 (cost)
│   ├── make_fig_1_1b.py           # Figure 1.1b (normalisation / resizing examples)
│   ├── make_m1_figures.py         # Swin-Tiny diagram + TEST summary figure
│   └── generate_task5_6_report.py
├── src/
│   ├── shared.py                  # dataset download, fixed splits, constants
│   ├── preprocessing.py           # Task 1: filters, contrast, normalisation, resize (from scratch)
│   ├── data_utils.py              # iterate over splits
│   ├── handcrafted.py             # Task 2: colour, LBP, GLCM, HOG, pooled HOG (from scratch)
│   ├── bovw.py                    # Task 4: SIFT, k-means vocabulary, histograms
│   ├── feature_matrix.py          # Task 5: ALL matrix + merged dictionary
│   ├── mrmr_selection.py          # Task 6: mRMR
│   └── knn.py                     # Task 7: from-scratch 1-NN / K-NN, metrics
├── tests/                         # pytest: handcrafted, BoVW, feature matrix, mRMR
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

python -m pytest tests -v            # unit tests
```

### ▶️ Demo (under a minute)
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
| Table 1.5 | `python scripts/make_table_1_5.py` | `results/table_1_5_cost.csv` |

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

Extraction: 14.7 ms per image. Verified against scikit-image in `tests/test_handcrafted.py`.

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
| **1.1** | Preprocessing ablation | `results/table_1_1_preprocessing.csv` |
| **1.2** | Feature sets: 1-NN and K-NN acc. / macro-F1 on VAL and TEST | `results/task7_final_metrics.csv`, `results/task7_1nn_val.csv` |
| | Confusion matrices (every set, 1-NN and K-NN) | `results/task7_confusion_{set}_{1nn,knn}.csv` |
| **1.3** | K-NN grid (K × distance) per feature set | `results/task7_knn_val_grid.csv`, `results/task7_best_val_settings.csv` |
| **1.4** | mRMR for k = 20, 50, 100 | `results/task1_4_feature_selection.csv` (+ `.json` with selected features) |
| **1.5** | Cost | `results/table_1_5_cost.csv` (built by `scripts/make_table_1_5.py`), `results/task8_cost_table.csv` |
| | BoVW vocabulary choice / extraction times | `results/task4_vocab_selection.csv`, `results/task2_extraction_time.csv`, `results/task4_extraction_time.csv`, `results/backbone_metadata.json` |

**Figures:** preprocessing examples (`results/fig_1_1_*` filters/contrast, `results/fig_1_1b_*` normalisation/resizing) and VAL accuracy (`fig_1_2_*`), colour/LBP/GLCM by breed and HOG/LBP maps (`results/figures/task2_*`), SIFT keypoints and vocabulary size (`results/figures/task4_*`), backbone PCA (`results/fig_task3_backbone_pca.png`), Swin-Tiny block diagram and TEST summary (`results/figures/fig_m1_*`), VAL accuracy vs K (`results/task7_val_accuracy_vs_k.png`), confusion matrices (`results/task7_confusion_matrices_knn.png`), mRMR VAL accuracy vs k (`results/task8_mrmr_val_accuracy_vs_k.png`).

---

## 🚀 Milestone 2: advanced classification and segmentation (planned)

| Part | Plan |
|---|---|
| Classifiers | three fine-tuned networks (e.g. ResNet-50 / EfficientNet-B0, Swin-Tiny / ViT-B/16, ConvNeXt-Tiny) with the same augmentation, loss, optimiser, epoch budget and early stopping on VAL; compared with the best Milestone 1 K-NN |
| Semantic segmentation | U-Net / DeepLabV3 / SegFormer with a pretrained encoder, 256×256, 3 classes (pet, background, border); mIoU, per-class IoU, pixel accuracy |
| Instance segmentation | `python scripts/run_m2_instance_segmentation.py`; COCO-pretrained torchvision Mask R-CNN, with trimap border pixels merged into the single pet instance. Select learning rate and early-stopped epoch by VAL mask AP; report box/mask AP@0.5 and @0.5:0.95 on VAL and TEST, and compare per-image pet IoU against Task 2 on the same TEST images. |
| Hyper-parameter tuning | random search (≤ 30 trials, ≥ 5 hyper-parameters) on the best classifier; every trial logged, TEST once |

### Task 3: instance segmentation

Run Task 2 first so its trained semantic checkpoint exists at
`checkpoints/m2_semantic_unet_resnet34_best.pth`. Then run:

```bash
python scripts/run_m2_instance_segmentation.py
```

By default this compares learning rates `0.001` and `0.005`, trains for up to 10
epochs per trial, and early-stops after 3 epochs without VAL mask-AP improvement.
All model selection is on VAL. Results include COCO box/mask AP, the selected
checkpoint, training curves, and per-image pet IoU comparisons against the
semantic model on the fixed TEST split. Adjust `--learning-rates`,
`--max-epochs`, `--patience`, or `--batch-size` as needed for available hardware.

---

## 🧪 Reproducibility and protocol

| Aspect | Rule |
|---|---|
| Splits | fixed indices in `data/splits/splits.json` (seed 42, stratified) |
| Fitting | scalers, vocabularies, mRMR, classifiers: **TRAIN only** |
| Decisions | preprocessing, vocabulary size, K, distance, mRMR k: **VAL only** |
| TEST | never used for a decision; evaluated once per chosen setting |
| Seeds | 42 (split, descriptor sampling, k-means, NumPy) |
| Hardware | CPU only in Milestone 1; logged per row in `results/table_1_5_cost.csv` |

---

## 📝 Submission checklist

- [x] Repository with `src/`, `tests/`, `features/`, `results/`, `notebooks/`, `report/`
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

---

## 📜 License

MIT License, see `LICENSE`.

## 🔗 References

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- `torchvision.datasets.OxfordIIITPet`
- timm pretrained models: https://github.com/huggingface/pytorch-image-models
- mrmr-selection: https://github.com/smazzanti/mrmr
