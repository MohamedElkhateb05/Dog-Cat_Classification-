"""Additional figures from recorded histories. No retraining or TEST inference."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.knn import standardize_features,pairwise_distances,predict_from_distances

M=ROOT/"results/milestone2"
C=M/"classification"
S=C/"swin_tiny"
T=C/"convnext_tiny/tuning"
D=C/"comparison"
K=ROOT/"results/milestone1/knn"
A=ROOT/"data/raw/oxford-iiit-pet"
names=json.loads((ROOT/"data/splits/splits.json").read_bytes())["classes"]
colors=["#13786e","#475ab9","#c14a30","#93622b","#8d4283"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
                     "font.size":10,"text.color":"#1a3047","axes.labelcolor":"#203853"})
read=pd.read_csv


def save(fig,path):
    fig.savefig(path,dpi=170,bbox_inches="tight",pad_inches=.24)
    plt.close(fig)
    print(path.name)


def curves():
    for label,df,path in [
        ("ResNet-50 · trial 3",read(C/"resnet50/Trial_3/training_history.csv"),C/"resnet50/training_curves.png"),
        ("Swin-Tiny · initial trial 7",read(S/"classifier_histories.csv").query("trial==7"),S/"initial_curves.png"),
        ("Swin-Tiny · search trial 12",read(S/"random-search_histories.csv").query("trial==12"),S/"search_curves.png")]:
        df=df.rename(columns={"accuracy":"val_accuracy","macro_f1":"val_macro_f1"})
        best=df.loc[df.val_macro_f1.idxmax(),"epoch"]
        fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for ax,k,title in zip(axs,["train_loss","val_accuracy","val_macro_f1"],["Training loss","VAL accuracy (%)","VAL macro-F1 (%)"]):
            ax.plot(df.epoch,df[k]*(1 if k=="train_loss" else 100),color=colors[0],marker="o",ms=4)
            ax.axvline(best,color=colors[2],ls="--")
            ax.set(title=title,xlabel="Epoch")
            ax.grid(alpha=.2)
        fig.suptitle(f"{label}    /    selected epoch {best}",fontsize=16,weight="bold")
        save(fig,path)
    df=read(S/"random-search_trials.csv")
    fig,axs=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,k in zip(axs.flat,df.columns[1:7]):
        levels=sorted(df[k].unique())
        for i,level in enumerate(levels):
            g=df[df[k]==level]
            x=i+(np.arange(len(g))-(len(g)-1)/2)*.045
            ax.scatter(x,100*g.val_accuracy,c=np.where(g.trial==12,colors[2],colors[0]))
        ax.set_xticks(range(len(levels)),[str(l) for l in levels],fontsize=8)
        ax.set(title=k.replace("_"," ").capitalize(),ylabel="VAL accuracy (%)")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Swin-Tiny supplementary search   /   selected trial 12 in orange",fontsize=16)
    save(fig,S/"search_hyperparameters.png")


def matrices():
    for label,path,out,idx in [("Swin-Tiny · search 12",S/"transformer_test_confusion.csv",S/"test_confusion.png",None),
                              ("M1 K-NN · frozen Swin features",K/"task7_confusion_backbone_knn.csv",K/"backbone_knn_test_confusion.png",0)]:
        cm=read(path,index_col=idx).to_numpy(int)
        assert cm.shape==(37,37) and cm.sum()==3669
        fig,ax=plt.subplots(figsize=(12,12))
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=100)
        for (i,j),v in np.ndenumerate(cm):
            if v: ax.text(j,i,v,ha="center",va="center",fontsize=7,color="white" if v>55 else "#163344")
        ax.set_xticks(range(37),names,rotation=90,fontsize=8)
        ax.set_yticks(range(37),names,fontsize=8)
        ax.set(title=label+"   /   TEST predictions",xlabel="Predicted breed",ylabel="True breed")
        save(fig,out)


def gallery():
    df=read(T/"test_predictions.csv")
    files=[l.split() for l in (A/"annotations/test.txt").read_text().splitlines() if l.strip()]
    assert len(df)==3669 and all(int(f[1])-1==y for f,y in zip(files,df.actual))
    fig,axs=plt.subplots(3,4,figsize=(13,10),layout="constrained")
    for i,ax in enumerate(axs.flat):
        g=df[df.actual==df.predicted] if i%2==0 else df[df.actual!=df.predicted]
        j=g.index[i*len(g)//12]
        r=df.loc[j]
        with Image.open(A/"images"/(files[j][0]+".jpg")) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"True · {names[r.actual]}\nPredicted · {names[r.predicted]}",fontsize=10,
                     color=colors[0] if r.actual==r.predicted else colors[2])
        ax.axis("off")
    fig.suptitle("ConvNeXt-Tiny head search   /   six correct and six incorrect TEST examples",weight="bold")
    save(fig,T/"figures/prediction_examples.png")


def timed_nn():
    path=K/"task7_1nn_local_cost.csv"
    if path.exists(): return read(path)
    F=ROOT/"features"
    labels={s:np.load(F/"handcrafted"/f"{s}_y.npy") for s in ["train","val"]}
    rows=[]
    for row in read(K/"task7_1nn_val.csv").itertuples():
        name=row.feature_set
        pattern={"ALL":"all/X_all_{}.npy","backbone":"backbone/X_backbone_{}.npy","bovw_k100":"bovw/bovw_{}_X.npy",
                 "all_handcrafted":"handcrafted/all_{}_X.npy"}.get(name,"handcrafted/"+name+"_{}_X.npy")
        x,y=[np.load(F/pattern.format(s)) for s in ["train","val"]]
        times=[]
        for _ in range(3):
            t=perf_counter()
            z=pairwise_distances(*standardize_features(x,y),metric="euclidean")
            pred=predict_from_distances(z,labels["train"],k=1)
            times.append(1000*(perf_counter()-t)/len(y))
        acc=np.mean(pred==labels["val"])
        np.testing.assert_allclose(acc,row.val_accuracy)
        rows.append(dict(setting=name,val_accuracy=acc,ms_image=np.median(times)))
    df=pd.DataFrame(rows)
    df.to_csv(path,index=False)
    return df


def cost():
    df=read(D/"validation_accuracy_vs_cost.csv")
    times=timed_nn().set_index("setting").ms_image
    idx=df.model=="1-NN"
    df.loc[idx,"cost"]=df.loc[idx,"setting"].map(times)
    df["measure"]="accuracy"
    rows=[]
    for r in read(T/"table_2_4_convnext_tuning.csv").itertuples():
        rows.append(["M2","ConvNeXt head",str(r.trial),r.val_accuracy,r.train_seconds,"training seconds","accuracy"])
    sem=read(M/"semantic/table_2_2_semantic_segmentation.csv")
    for _,r in sem[sem.Split=="VAL"].iterrows():
        rows.append(["M2","U-Net",r.Trial,r["mIoU (%)"]/100,r["Training Time (s)"],"training seconds","mIoU"])
    for i in (1,2):
        r=json.loads((M/f"instance/option_b_trial_{i}.json").read_bytes())
        rows.append(["M2","Mask R-CNN",str(i),r["best_val_metrics"]["mask_ap"]/100,r["training_seconds"],"training seconds","mask AP"])
    df=pd.concat([df,pd.DataFrame(rows,columns=df.columns)]).rename(columns={"val_accuracy":"val_score"})
    df.to_csv(D/"extended_cost.csv",index=False)
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    fig.subplots_adjust(hspace=.43,wspace=.23,bottom=.17,top=.88)
    for ax,g,title in zip(axs.flat,[df[df.stage=="M1"],df[(df.stage=="M2")&(df.measure=="accuracy")],df[df.measure=="mIoU"],df[df.measure=="mask AP"]],
                           ["M1 · cached predictions","M2 · classifier training","U-Net","Mask R-CNN"]):
        for color,(name,group) in zip(colors,g.groupby("model")):
            ax.scatter(group.cost,100*group.val_score,label=name,color=color,alpha=.8)
        if len(g)>5:
            ax.legend(fontsize=8,ncol=2)
            ax.set_xscale("log")
        ax.set(title=title,xlabel=g.unit.iloc[0],ylabel="VAL "+g.measure.iloc[0]+" (%)")
        ax.grid(alpha=.2)
    fig.suptitle("Validation performance and measured cost",fontsize=18,weight="bold")
    fig.text(.08,.045,"Hardware and timing methods vary. M1 excludes extraction. Head timings exclude the shared feature cache.\nLocal 1-NN times use three runs (median). Swin initial trial 5 has no recorded training time and is omitted from the plot.")
    save(fig,D/"extended_cost.png")


if __name__=="__main__":
    curves()
    matrices()
    gallery()
    cost()

