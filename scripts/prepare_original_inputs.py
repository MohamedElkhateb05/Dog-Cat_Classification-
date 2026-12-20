"""Populate the legacy paths used by the unmodified team notebooks and scripts."""
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
INPUTS = (
    "preprocessing/best_preprocessing.json",
    "handcrafted/task2_extraction_time.csv",
    "backbone/backbone_metadata.json",
    "bovw/task4_extraction_time.csv",
    "bovw/task4_vocab_selection.csv",
    "feature_selection/task1_4_feature_selection.csv",
    "feature_selection/task1_4_feature_selection.json",
    "knn/task7_final_metrics.csv",
    "knn/task7_knn_val_grid.csv",
    "knn/task7_confusion_backbone_knn.csv",
    "cost/task8_cost_table.csv",
)


def prepare(destination=RESULTS):
    (destination / "figures").mkdir(parents=True, exist_ok=True)
    for relative in INPUTS:
        source = RESULTS / "milestone1" / relative
        target = destination / source.name
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                print("Kept existing local file", target)
            continue
        with target.open("xb") as stream:
            stream.write(source.read_bytes())


if __name__ == "__main__":
    prepare()
