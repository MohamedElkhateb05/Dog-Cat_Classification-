"""Launch the team's unmodified default experiment and collect its finished files."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "milestone2/instance"
FILES = [
    "table_2_3_instance_segmentation.csv", "m2_instance_val_trials.csv",
    "m2_instance_semantic_comparison.csv", "m2_instance_test_pet_iou.csv",
    "m2_instance_run_metadata.json", "figures/fig_m2_instance_training_curves.png",
    "figures/fig_m2_instance_semantic_comparison.png",
]
CHECKPOINT = ROOT / "checkpoints/m2_mask_rcnn_resnet50_fpn_pet_best.pth"


def update(phase, **details):
    record = dict(phase=phase, updated=datetime.now().astimezone().isoformat(),
                  supervisor_pid=os.getpid(), **details)
    tmp = OUT / "status.tmp"
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(OUT / "status.json")
    print(record, flush=True)


def collect():
    for name in FILES:
        source, dest = RESULTS/name, OUT/name
        if not source.exists() and dest.exists():
            continue
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        source.rename(dest)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)


def main():
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True, parents=True)
    if "--report-only" not in sys.argv:
        for f in [CHECKPOINT, OUT/"status.json", *[base/n for base in [RESULTS,OUT] for n in FILES]]:
            if f.exists():
                raise FileExistsError(f"Preserving existing run: {f}")
        cmd = [sys.executable, "-B", "-u", "-m", "scripts.run_m2_instance_segmentation"]
        with (OUT/"training.log").open("xb") as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            update("original runner active", training_pid=process.pid, command=cmd)
            if process.wait():
                update("runner failed", returncode=process.returncode)
                raise SystemExit(process.returncode)
    try:
        update("collecting results")
        collect()
        update("validating table and computing aligned IoU")
        subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.milestone2.report_instance"],check=True)
        update("complete")
    except Exception as exc:
        update("report failed", error=str(exc))
        raise


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", MPLBACKEND="Agg",
                      PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    main()

