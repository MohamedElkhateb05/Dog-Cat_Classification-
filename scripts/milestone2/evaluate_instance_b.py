"""Evaluate the VAL-selected Option B checkpoint once and build Table 2.3."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from torchvision.datasets import OxfordIIITPet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.milestone2.train_instance_b import (
    CK, OUT, SPLITS, THREADS, DEVICE, SEED, RATES, team, build, Progress, load_data, write, log
)

METRICS = ["box_ap","box_ap50","mask_ap","mask_ap50"]
LABELS = ["Box AP (0.5:0.95) (%)","Box AP50 (%)","Mask AP (0.5:0.95) (%)","Mask AP50 (%)"]


def read(name):
    return json.loads((OUT/name).read_bytes())


def table_row(trial,metrics,split):
    return {"Trial":trial["trial"] if split=="VAL" else "Selected",
            "Split":split, "Learning Rate":trial["learning_rate"],
            "Best Epoch":trial["best_epoch"],"Epochs Run":len(trial["history"]),
            **{label:metrics[k] for label,k in zip(LABELS,METRICS)},
            "Training Time (s)":trial["training_seconds"],"Trial Wall Time (s)":trial["trial_seconds"]}


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    team.seed_everything(SEED)
    base,tr,va,te=load_data()
    proto=read("option_b_protocol.json")
    assert proto["split_sha256"]==hashlib.sha256(SPLITS.read_bytes()).hexdigest()
    trials=[read(f"option_b_trial_{i}.json") for i in (1,2)]
    assert [t["learning_rate"] for t in trials]==RATES
    assert all(len(t["history"])==2 for t in trials)
    winner=read("selected_config.json")
    assert winner==max(trials,key=lambda t:t["best_val_metrics"]["mask_ap"])
    n=winner["trial"]
    checkpoint=CK/f"option_b_trial_{n}.pt"
    state=torch.load(checkpoint,weights_only=True,map_location="cpu")
    assert state["protocol"]==proto and state["best_epoch"]==winner["best_epoch"]
    model=build()
    model.load_state_dict(state["state_dict"])
    model.eval()
    del state
    num=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    val=team._loader(team.PetInstanceDataset(base,va),2,False,SEED)
    testbase=OxfordIIITPet(team.RAW_DIR,split="test",target_types="segmentation",download=False)
    testset=team.PetInstanceDataset(testbase,te)
    testloader=team._loader(testset,2,False,SEED)
    cache=CK/"option_b_test_masks.pt"
    if not cache.exists():
        log(f"Benchmarking trial {n} on VAL")
        latency=team.benchmark_inference_ms_per_image(model,val,DEVICE)
        log("Running selected Mask R-CNN on TEST once")
        (CK/"option_b_test_started.flag").touch(exist_ok=False)
        start=time.perf_counter()
        metrics=team.evaluate_model(model,Progress(testloader,"TEST"),DEVICE)
        seconds=time.perf_counter()-start
        masks=metrics.pop("predicted_masks_by_id")
        assert set(masks)==set(te)
        write(cache,dict(masks={k:torch.from_numpy(v) if v is not None else None for k,v in masks.items()},
                         metrics=metrics,trial=n,latency=latency,test_seconds=seconds))
    saved=torch.load(cache,weights_only=True,map_location="cpu")
    assert saved["trial"]==n and set(saved["masks"])==set(te)
    masks={k:v.numpy() if v is not None else None for k,v in saved["masks"].items()}
    metrics=saved["metrics"]
    rows=[table_row(t,t["best_val_metrics"],"VAL") for t in trials]
    rows.append(table_row(winner,metrics,"TEST"))
    for row in rows:
        row.update({"Parameters":num,"Trainable Parameters":trainable})
    rows[-1]["Inference (ms/image)"]=saved["latency"]
    pd.DataFrame(rows).to_csv(OUT/"table_2_3_instance_segmentation.csv",index=False)
    log(f"Saved Table 2.3. TEST metrics {metrics}")
    del model
    semantic=ROOT/"checkpoints/m2_semantic_unet_resnet34_best.pth"
    metadata=dict(protocol=proto,architecture="Mask R-CNN ResNet50 FPN",selected_trial=n,
                  best_epoch=winner["best_epoch"],learning_rate=winner["learning_rate"],
                  test_metrics=metrics,inference_ms_per_image=saved["latency"],test_seconds=saved["test_seconds"],
                  checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                  semantic_checkpoint=semantic.relative_to(ROOT).as_posix())
    write(OUT/"m2_instance_run_metadata.json",metadata)
    comparison_path=OUT/"m2_instance_semantic_comparison.csv"
    if not (OUT/"figures/fig_m2_instance_semantic_comparison.png").exists() or not comparison_path.exists():
        log("Comparing saved masks with U-Net on all TEST images")
        comparison,examples=team.compare_with_semantic_model(testbase,te,testset,masks,semantic,DEVICE)
        comparison.to_csv(comparison_path,index=False)
        comparison[["test_position","dataset_index","instance_pet_iou"]].to_csv(
            OUT/"m2_instance_test_pet_iou.csv",index=False)
        histories={f"Trial {t['trial']} (lr={t['learning_rate']:g})":t["history"] for t in trials}
        team.plot_results(OUT,histories,examples)
    comparison=pd.read_csv(comparison_path)
    metadata["semantic_comparison_mean_iou"]={k:comparison[k+"_pet_iou"].mean() for k in ("instance","semantic")}
    write(OUT/"m2_instance_run_metadata.json",metadata)
    log("Computing border-aligned U-Net IoU and verifying Table 2.3")
    from scripts.milestone2 import report_instance
    report_instance.main()
    log("Option B complete")


if __name__=="__main__":
    os.environ["MPLBACKEND"]="Agg"
    main()

