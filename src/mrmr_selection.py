import json
import time
from pathlib import Path

import importlib.metadata
import numpy as np
import pandas as pd
from mrmr import mrmr_classif


MRMR_K_VALUES = (20, 50, 100)


def get_mrmr_package_metadata():
    return {
        "package": "mrmr-selection",
        "version": importlib.metadata.version("mrmr-selection"),
        "relevance": "f",
        "relevance_measure": "ANOVA F-statistic",
        "redundancy": "c",
        "redundancy_measure": "absolute Pearson correlation",
        "combination": "ratio",
        "formula": "relevance / mean absolute Pearson redundancy",
        "implementation": "mrmr_classif",
    }


def select_mrmr_features(X_train, y_train, feature_names, k=100):
    frame = pd.DataFrame(
        np.asarray(X_train, dtype=np.float32),
        columns=feature_names,
    )
    target = pd.Series(np.asarray(y_train), name="label")

    start = time.perf_counter()
    selected = mrmr_classif(
        X=frame,
        y=target,
        K=k,
        relevance="f",
        redundancy="c",
        denominator="mean",
        n_jobs=-1,
        show_progress=True,
    )
    elapsed = time.perf_counter() - start

    name_to_index = {name: index for index, name in enumerate(feature_names)}
    selected_indices = [name_to_index[name] for name in selected]
    return selected_indices, selected, elapsed
