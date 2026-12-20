"""Validate the team's Table 2.3 and add a comparison with consistent borders."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode as Mode, functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/milestone2/instance"
FIG = OUT / "figures"
IDS = json.loads((ROOT/"data/splits/splits.json").read_bytes())["test_indices"]
AP = ["Box AP (0.5:0.95) (%)", "Box AP50 (%)", "Mask AP (0.5:0.95) (%)", "Mask AP50 (%)"]


def read_table():
    table = pd.read_csv(OUT/"table_2_3_instance_segmentation.csv")
    val = table.loc[table.Split=="VAL"]
    test = table.loc[table.Split=="TEST"]
    assert len(val)==2 and len(test)==1 and len(table)==3
    assert set(val["Learning Rate"])=={0.001,0.005}
    assert table[AP].apply(lambda col: col.between(0,100)).all().all()
    best = val.loc[val[AP[2]].idxmax()]
    t = test.iloc[0]
    assert t["Learning Rate"]==best["Learning Rate"] and t["Best Epoch"]==best["Best Epoch"]
    assert t["Inference (ms/image)"]>0
    logs = pd.read_csv(OUT/"m2_instance_val_trials.csv")
    for _,row in val.iterrows():
        h=logs[logs.trial==int(row.Trial)]
        assert len(h)==row["Epochs Run"]
        peak=h[h.epoch==row["Best Epoch"]].iloc[0]
        np.testing.assert_allclose([peak.val_box_ap,peak.val_box_ap50,peak.val_mask_ap,peak.val_mask_ap50],
                                   row[AP].to_numpy(float))
    return table


def iou(a,b):
    u=np.logical_or(a,b).sum()
    return np.logical_and(a,b).sum()/u if u else 0.0


@torch.no_grad()
def merged_semantic(ids):
    ds=OxfordIIITPet(ROOT/"data/raw",split="test",target_types="segmentation",download=False)
    net=smp.Unet(encoder_name="resnet34",encoder_weights=None,in_channels=3,classes=3,activation=None)
    ckpt=torch.load(ROOT/"checkpoints/m2_semantic_unet_resnet34_best.pth",map_location="cpu",weights_only=True)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    rows=[]
    examples={}
    for start in range(0,len(ids),8):
        images,truth=[],[]
        for index in ids[start:start+8]:
            image,trimap=ds[index]
            image=F.resize(image.convert("RGB"),[256,256],interpolation=Mode.BILINEAR,antialias=True)
            images.append(F.normalize(F.to_tensor(image),(.485,.456,.406),(.229,.224,.225)))
            truth.append(np.isin(np.asarray(F.resize(trimap,[256,256],interpolation=Mode.NEAREST)),[1,3]))
        labels=net(torch.stack(images)).argmax(1).numpy()
        for mask,target in zip(labels,truth):
            merged=np.isin(mask,[1,2])
            if len(rows) in (0,25,110,240):
                examples[str(ids[len(rows)])]=merged
            rows.append((iou(mask==1,target),iou(merged,target)))
    if len(ids)==3669:
        cache=ROOT/"checkpoints/instance"
        cache.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(cache/"semantic_examples.npz",**examples)
    return np.array(rows)


def paired():
    original=pd.read_csv(OUT/"m2_instance_semantic_comparison.csv").sort_values("test_position")
    assert len(original)==len(IDS)==3669 and len(set(IDS))==3669
    np.testing.assert_array_equal(original.dataset_index,IDS)
    np.testing.assert_array_equal(original.test_position,np.arange(len(IDS)))
    path=OUT/"paired_border_merged.csv"
    if path.exists():
        data=pd.read_csv(path)
        np.testing.assert_array_equal(data.dataset_index,IDS)
        np.testing.assert_allclose(data.instance_pet_iou,original.instance_pet_iou)
    else:
        raw,aligned=merged_semantic(IDS).T
        np.testing.assert_allclose(raw,original.semantic_pet_iou,atol=1e-6)
        data=original.rename(columns={"semantic_pet_iou":"semantic_original_iou"})
        data["semantic_merged_iou"]=aligned
        data["instance_minus_semantic"]=data.instance_pet_iou-aligned
        data.to_csv(path,index=False)
    for key in ("instance_pet_iou","semantic_merged_iou","semantic_original_iou"):
        assert data[key].between(0,1).all()
    return data


def aligned_examples(data):
    """Use the same four fixed positions as the team's figure, with equal border rules."""
    directory = ROOT/"checkpoints/instance"
    path = directory/"option_b_test_masks.pt"
    if not path.exists() or not (directory/"semantic_examples.npz").exists():
        return
    masks = torch.load(path, map_location="cpu", weights_only=True)["masks"]
    ds=OxfordIIITPet(ROOT/"data/raw",split="test",target_types="segmentation",download=False)
    matrix = np.load(directory/"semantic_examples.npz")
    fig, axes = plt.subplots(4,4,figsize=(11,12))
    fig.subplots_adjust(top=.91,bottom=.025,left=.05,right=.97,wspace=.04,hspace=.23)
    fig.text(.05,.957,"Oxford-IIIT Pet    /    paired TEST examples",fontsize=18,weight="bold",color="#18334d")
    fig.text(.05,.93,"Both models and the ground truth include border pixels. Scores are per-image IoU at 256 × 256.",fontsize=11)
    for row,position in enumerate([0,25,110,240]):
        idx=IDS[position]
        im,raw=ds[idx]
        image=np.asarray(F.resize(im.convert("RGB"),[256,256],interpolation=Mode.BILINEAR,antialias=True))
        gt=np.isin(np.asarray(F.resize(raw,[256,256],interpolation=Mode.NEAREST)),[1,3])
        packed=masks[idx]
        inst=np.unpackbits(packed.numpy()).reshape(256,256).astype(bool) if packed is not None else np.zeros_like(gt)
        sem=matrix[str(idx)]
        a,b=iou(inst,gt),iou(sem,gt)
        np.testing.assert_allclose([a,b],data.loc[position,["instance_pet_iou","semantic_merged_iou"]].to_numpy(float))
        for col,(arr,title) in enumerate([(image,f"TEST {position}"),(gt,"Ground truth"),
                                          (inst,f"Mask R-CNN   {a:.1%}"),(sem,f"U-Net   {b:.1%}")]):
            ax=axes[row,col]
            ax.imshow(arr,cmap="gray",interpolation="nearest",vmin=0,vmax=1)
            ax.set_title(title,fontsize=11)
            ax.axis("off")
    fig.savefig(FIG/"paired_border_merged_examples.png",dpi=180)
    plt.close(fig)


def figures(table,data):
    FIG.mkdir(parents=True,exist_ok=True)
    navy,teal,orange="#20364d","#00766d","#bc5528"
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    x=np.arange(3)
    for j,ax in enumerate(axes):
        for shift,col,label,color in [(-.18,AP[2*j],"AP 0.50–0.95",teal),(.18,AP[2*j+1],"AP 0.50",orange)]:
            bars=ax.bar(x+shift,table[col],width=.34,label=label,color=color)
            ax.bar_label(bars,fmt="%.1f",padding=3)
        ax.set_xticks(x,[f"{row.Split}\nLR {row['Learning Rate']:g}" for _,row in table.iterrows()])
        ax.set(title=["Bounding boxes","Instance masks"][j],ylim=(0,117),ylabel="Average precision (%)")
        ax.legend(frameon=False,ncol=2,loc="upper left")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIG/"table_2_3_ap.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    a,b=data.instance_pet_iou,data.semantic_merged_iou
    axes[0].hexbin(b,a,gridsize=45,mincnt=1,bins="log",cmap="viridis")
    axes[0].plot([0,1],[0,1],ls="--",color=orange)
    axes[0].set(xlabel="U-Net IoU",ylabel="Mask R-CNN IoU",title="Paired TEST images · border included")
    axes[1].hist(100*(a-b),bins=55,color=teal)
    axes[1].axvline(0,color=navy,ls="--")
    axes[1].axvline(100*(a-b).mean(),color=orange,label=f"Mean difference {100*(a-b).mean():+.2f} pp")
    axes[1].set(xlabel="Mask R-CNN minus U-Net (percentage points)",ylabel="Images",title="Per-image difference")
    axes[1].legend(frameon=False)
    fig.savefig(FIG/"paired_pet_iou.png",dpi=180)
    plt.close(fig)


def main():
    table=read_table()
    data=paired()
    figures(table,data)
    aligned_examples(data)
    delta=data.instance_minus_semantic
    summary=dict(images=len(data),mask_rcnn_mean_iou=data.instance_pet_iou.mean(),
                 unet_original_mean_iou=data.semantic_original_iou.mean(),
                 unet_border_merged_mean_iou=data.semantic_merged_iou.mean(),
                 difference_pp=100*delta.mean(),mask_rcnn_wins=int((delta>0).sum()),
                 unet_wins=int((delta<0).sum()),ties=int((delta==0).sum()))
    (OUT/"paired_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    lines=["# Mask R-CNN and U-Net", "", "## Table 2.3", "",
           "| Split | LR | Best epoch | Box AP | Box AP50 | Mask AP | Mask AP50 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for _,row in table.iterrows():
        lines.append(f"| {row.Split} | {row['Learning Rate']:g} | {row['Best Epoch']} | "+
                     " | ".join(f"{row[k]:.2f}%" for k in AP)+" |")
    ms=table[table.Split=="TEST"]["Inference (ms/image)"].item()
    lines += ["",f"AP averages IoU thresholds from 0.50 to 0.95. The highest VAL mask AP determined the selected checkpoint. The runner measured {ms:.2f} ms/image on VAL.",
              "", "![Training curves](figures/fig_m2_instance_training_curves.png)",
              "", "![Box and mask AP](figures/table_2_3_ap.png)", "",
              "## Paired TEST comparison", "",
              f"On 3,669 images with border included for both masks, Mask R-CNN averaged {data.instance_pet_iou.mean():.2%} pet IoU and U-Net averaged {data.semantic_merged_iou.mean():.2%}. The paired difference was {100*delta.mean():+.2f} percentage points.",
              "", "![Paired IoU](figures/paired_pet_iou.png)", "",
              f"The original comparison below excludes predicted U-Net borders while including ground-truth borders. This gives U-Net {data.semantic_original_iou.mean():.2%}. The additional calculation includes predicted borders and uses identical ground truth and resolution. Both calculations average individual image IoUs.",
              "", "![Original predictions](figures/fig_m2_instance_semantic_comparison.png)",""]
    if (FIG/"paired_border_merged_examples.png").exists():
        lines += ["![Border-aligned predictions](figures/paired_border_merged_examples.png)",""]
    if (OUT/"option_b_protocol.json").exists():
        lines += ["## Reproduction", "",
                  "We trained the COCO-pretrained torchvision Mask R-CNN ResNet-50 FPN on all 2,944 TRAIN images with a frozen backbone and FPN. The RPN and prediction heads used the built-in multitask loss, SGD and batches of two. Each learning rate ran for two epochs. Image resizing used the short-side target of 128 px and a long-side limit of 160 px. Reducing resolution can remove fine details. The foreground target includes the pet and trimap border, with a tight enclosing box.",
                  "", "The validation benchmark times the detector on 20 batches after two warm-up batches, excluding disk loading. The original COCO evaluator uses up to three predictions per image. Paired IoU uses the highest-scoring pet mask at threshold 0.5 or an empty mask when no pet is detected.",
                  "", "From the repository root, run these commands in order. Completed trials and saved TEST predictions are reused when available.",
                  "", "```powershell", "python -m scripts.milestone2.train_instance_b", "python -m scripts.milestone2.evaluate_instance_b", "```", "",
                  "[Table 2.3 CSV](table_2_3_instance_segmentation.csv) · [Epoch log](m2_instance_val_trials.csv) · [Configuration](option_b_protocol.json) · [Paired scores](paired_border_merged.csv)", ""]
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    main()

