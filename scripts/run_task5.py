from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.feature_matrix import save_all_feature_matrices


if __name__ == "__main__":
    dictionary = save_all_feature_matrices(ROOT)
    print(f"Saved ALL matrices with {dictionary['n_features']} features")
