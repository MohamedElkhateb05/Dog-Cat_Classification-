# Task 2 (handcrafted descriptors) and Task 4 (Bag of Visual Words)

Both tasks use the team's shared data: `src/shared.py` (dataset download + `data/splits/splits.json`)
and the winning Task-1 preprocessing in `results/best_preprocessing.json`
(currently 128×128 + contrast stretching), applied through `src/preprocessing.py`.

## Files
| File | What it does |
|---|---|
| `src/preprocessing.py` | Task-1 preprocessing functions (moved from `01_preprocessing.ipynb`) + `preprocess_uint8()` |
| `src/data_utils.py` | Iterates over TRAIN / VAL / TEST using `src/shared.py` |
| `src/handcrafted.py` | Colour stats, uniform LBP, GLCM, HOG, pooled HOG — all from scratch (NumPy) |
| `src/bovw.py` | SIFT descriptors, k-means vocabulary, word histograms, quick 1-NN |
| `scripts/run_task2.py` | Handcrafted features → `.npy`, feature dictionary JSON, timing, figures |
| `scripts/run_task4.py` | BoVW for k ∈ {100, 200, 500}, k chosen on VAL → `.npy`, JSON, timing, figures |
| `tests/` | `python -m pytest tests -v` — checks our code against skimage / brute force |

## Run (from the repo folder, venv active)
```bash
pip install -r requirements.txt
python -m pytest tests -v
python scripts/run_task2.py            # add --limit 20 for a quick check
python scripts/run_task4.py            # add --limit 20 --recompute for a quick check
```

## Task 2 settings
| Family | Setting | Features |
|---|---|---|
| Colour | mean/std/skew/kurtosis per R,G,B,H,S,V; 16-bin RGB histograms; 18-bin hue histogram | 90 |
| LBP | P=8, R=1, rotation-invariant uniform (10 codes); whole image + 4×4 grid | 170 |
| GLCM | 32 grey levels; d ∈ {1,2,4}; θ ∈ {0,45,90,135}; contrast, homogeneity, energy, correlation, entropy | 60 |
| HOG | 16-px cells, 2×2-cell blocks (stride 1 cell), 9 unsigned bins, L2-Hys | 1764 at 128×128 |
| Pooled HOG | block descriptors averaged over a 2×2 grid of regions | 144 |

## Task 4 settings
SIFT (OpenCV) on the original images converted to grey and resized to 224×224 →
at most 200 random descriptors per TRAIN image → MiniBatchKMeans (seed 42) →
nearest-word assignment → L1-normalised histogram. The vocabulary size is chosen by
1-NN accuracy on VAL (`results/task4_vocab_selection.csv`). Only TRAIN builds the vocabulary;
TEST is never used for a decision.

## Outputs for teammates (mRMR, K-NN, ALL)
- `features/handcrafted/{colour,lbp,glcm,hog,hogpool,all}_{train,val,test}_X.npy`, `{split}_y.npy`
- `features/bovw/bovw_{train,val,test}_X.npy`, `{split}_y.npy`
- `features/handcrafted/feature_dictionary_handcrafted.json`, `features/bovw/feature_dictionary_bovw.json`
  — one entry per column: `index, name, method, computation, preprocessing, resolution`
- Row order = the order of the indices in `data/splits/splits.json`.
