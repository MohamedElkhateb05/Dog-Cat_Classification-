"""Generate Task 1 tuning figures and audit Table 2.4, with no model evaluation."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/milestone2/classification"
OUT = BASE / "convnext_tiny/tuning"
FIG = OUT / "figures"
NAVY, TEAL, ORANGE, BLUE = "#17324b", "#007568", "#bc4e24", "#3956a5"
FIELDS = {"lr": "Learning rate", "weight_decay": "Weight decay",
          "batch_size": "Batch size", "dropout": "Head dropout",
          "smoothing": "Label smoothing"}


def read_json(name):
    return json.loads((OUT / name).read_bytes())


def audit(df, winner, cm):
    protocol = read_json("protocol.json")
    assert len(df) == len(protocol["configs"]) <= 30
    assert df.selected.sum()==1 and winner.selected
    for field in FIELDS:
        assert df[field].nunique()>1
    for t, cfg in zip(df.itertuples(), protocol["configs"]):
        for field in FIELDS:
            assert getattr(t,field)==cfg[field]
        h = pd.read_csv(OUT / f"trial_{t.trial:02}_history.csv")
        best = h.loc[h.val_macro_f1.idxmax()]
        np.testing.assert_allclose([t.val_accuracy,t.val_macro_f1],[best.val_accuracy,best.val_macro_f1])
        assert len(h)==t.epochs_run and best.epoch==t.best_epoch
        assert len(h)==protocol["max_epochs"] or len(h)-best.epoch==protocol["patience"]
    assert df.loc[~df.selected,["test_accuracy","test_macro_f1"]].isna().all().all()
    pred = pd.read_csv(OUT / "test_predictions.csv")
    assert len(pred)==3669 and list(cm.columns)==list(cm.index)
    np.testing.assert_array_equal(confusion_matrix(pred.actual,pred.predicted,labels=range(37)),cm.values)
    np.testing.assert_allclose([winner.test_accuracy,winner.test_macro_f1],
        [accuracy_score(pred.actual,pred.predicted),f1_score(pred.actual,pred.predicted,average="macro")])
    report=classification_report(pred.actual,pred.predicted,target_names=cm.columns,output_dict=True)
    pd.DataFrame(report).T.to_csv(OUT/"test_classification_report.csv",index_label="breed")
    return int(np.trace(cm))


def finish(fig, name):
    fig.savefig(FIG / (name+".png"), dpi=180, bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def plot_search(df,w):
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    fig.subplots_adjust(hspace=.52,wspace=.33,top=.83,bottom=.12)
    fig.text(.1,.94,"ConvNeXt-Tiny   /   random search",fontsize=21,weight="bold")
    fig.text(.1,.89,"Each dot represents a trial at its best validation macro-F1 epoch. Repeated settings are offset horizontally.",fontsize=11)
    for ax,(col,title) in zip(axes.flat,FIELDS.items()):
        levels=sorted(df[col].unique())
        for j,value in enumerate(levels):
            g=df[df[col]==value]
            for offset,row in zip((np.arange(len(g))-(len(g)-1)/2)*.076,g.itertuples()):
                ax.scatter(j+offset,row.val_accuracy*100,s=105 if row.selected else 50,
                           color=ORANGE if row.selected else TEAL,marker="D" if row.selected else "o",zorder=3)
        ax.set_xticks(range(len(levels)),[f"{v:g}" for v in levels],fontsize=9)
        ax.set_xlim(-.5,len(levels)-.5)
        ax.set_ylim(df.val_accuracy.min()*100-.2,df.val_accuracy.max()*100+.2)
        ax.set_ylabel("VAL accuracy (%)")
        ax.set_title(title,loc="left",weight="bold")
        ax.grid(axis="y",color="#dbe4ed")
    ax=axes.flat[-1]
    ax.axis("off")
    ax.text(.01,.86,f"Selected trial  {int(w.trial):02}",fontsize=17,weight="bold",color=ORANGE)
    ax.text(.01,.62,f"{w.val_accuracy:.2%}   VAL accuracy\n{w.val_macro_f1:.2%}   VAL macro-F1",
            fontsize=13,linespacing=1.55)
    ax.text(.01,.05,"The diamond marks the selected trial.\nAll five settings varied together.\nThese plots show associations,\nnot isolated effects.",fontsize=11,linespacing=1.5)
    finish(fig,"val_accuracy_by_hyperparameter")


def plot_curves(df,w):
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    h=pd.read_csv(OUT/f"trial_{int(w.trial):02}_history.csv")
    for ax,(key,title) in zip(axes,[("loss","Cross-entropy"),("accuracy","Accuracy"),("macro_f1","Macro-F1")]):
        for split,color in [("train",BLUE),("val",TEAL)]:
            ax.plot(h.epoch,h[f"{split}_{key}"],label=split.upper(),color=color,lw=2)
        ax.axvline(w.best_epoch,color=ORANGE,ls="--",label="Best epoch")
        ax.set(title=title,xlabel="Epoch")
        ax.grid(color="#e4eaf0")
    axes[0].legend(frameon=False)
    fig.suptitle(f"ConvNeXt-Tiny   /   selected trial {int(w.trial)}",fontsize=17,weight="bold")
    finish(fig,"selected_training_curves")
    fig,ax=plt.subplots(figsize=(10,5))
    for r in df.itertuples():
        h=pd.read_csv(OUT/f"trial_{r.trial:02}_history.csv")
        ax.plot(h.epoch,h.val_macro_f1*100,lw=2.5 if r.selected else 1,
                color=ORANGE if r.selected else "#9fb7c9",zorder=3 if r.selected else 1)
    ax.scatter(w.best_epoch,100*w.val_macro_f1,c=NAVY,s=70,zorder=4)
    ax.set(title="Validation macro-F1 across the search",xlabel="Epoch",ylabel="Macro-F1 (%)")
    finish(fig,"all_trial_curves")


def plot_cm(cm):
    fig,ax=plt.subplots(figsize=(13,12))
    ax.imshow(cm.values,cmap="Blues",vmin=0,vmax=cm.values.max())
    ax.set_xticks(range(37),cm.columns,rotation=90,fontsize=8)
    ax.set_yticks(range(37),cm.index,fontsize=8)
    for (i,j),n in np.ndenumerate(cm.values):
        if n:
            ax.text(j,i,str(n),ha="center",va="center",fontsize=7,color="white" if n>55 else NAVY)
    ax.set(xlabel="Predicted breed",ylabel="True breed",title="ConvNeXt-Tiny   /   held-out predictions by breed")
    finish(fig,"test_confusion_matrix")


def report(df,w,correct):
    original = pd.read_csv(BASE/"comparison/table_2_1_classifiers.csv")
    scores = original[["model","evaluated_setting","evaluated_val_accuracy","evaluated_val_macro_f1",
                       "test_accuracy","test_macro_f1","test_correct"]].copy()
    scores.loc[len(scores)] = ["ConvNeXt-Tiny (head search)", f"random search {int(w.trial)}",w.val_accuracy,
                               w.val_macro_f1,w.test_accuracy,w.test_macro_f1,correct]
    scores.to_csv(OUT/"evaluated_models.csv",index=False,float_format="%.10g")
    labels = ["M1 K-NN", "ResNet-50", "Swin-Tiny / search", "ConvNeXt / initial", "ConvNeXt / head search"]
    fig,axes = plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.21,right=.96,bottom=.19,top=.76,wspace=.22)
    fig.text(.035,.925,"Oxford-IIIT Pet   /   evaluated configurations",fontsize=18,weight="bold")
    fig.text(.035,.84,"The original ConvNeXt run trained stage 4. The new random search trained only the final head.",fontsize=11)
    for ax,key,title in zip(axes,["evaluated_val_macro_f1","test_accuracy"],["Validation macro-F1","Test accuracy"]):
        values=scores[key]*100
        left=int(values.min())-1
        for i,v in enumerate(values):
            color=ORANGE if i==4 else TEAL if i==3 else BLUE
            ax.hlines(i,left,v,color=color,alpha=.45,lw=3)
            ax.scatter(v,i,c=color,s=72,zorder=3)
            ax.text(v+.16,i,f"{v:.2f}%",va="center",color=color,weight="bold")
        ax.set_yticks(range(5),labels if ax==axes[0] else [""]*5)
        ax.set(xlim=(left,values.max()+1.65),ylim=(-.6,4.6),xlabel="Percent")
        ax.set_title(title,loc="left",weight="bold")
        ax.grid(axis="x",color="#e1e8ef")
        ax.tick_params(length=0,pad=6)
    finish(fig,"evaluated_models")
    rows=[]
    for r in original.itertuples():
        rows.append(dict(reference=r.model,setting=r.evaluated_setting,
                         val_f1_change_pp=(w.val_macro_f1-r.evaluated_val_macro_f1)*100,
                         test_accuracy_change_pp=(w.test_accuracy-r.test_accuracy)*100,
                         test_f1_change_pp=(w.test_macro_f1-r.test_macro_f1)*100,
                         correct_change=correct-r.test_correct))
    pd.DataFrame(rows).to_csv(OUT/"tuned_minus_previous.csv",index=False,float_format="%.6f")
    elapsed=read_json("cache_time.json")["seconds"]
    lines=[
        "# Table 2.4 · ConvNeXt-Tiny random search",
        "",
        f"Trial **{int(w.trial)}** won by validation macro-F1 ({w.val_macro_f1:.2%}) at epoch {int(w.best_epoch)}. "
        f"Validation accuracy was {w.val_accuracy:.2%}. On TEST, {correct:,} of 3,669 images were classified correctly "
        f"({w.test_accuracy:.2%} accuracy, {w.test_macro_f1:.2%} macro-F1).",
        "",
        "The team’s original eight-trial comparison selected ConvNeXt-Tiny as the architecture. "
        "The search used its CPU-friendly trial 4 freeze policy (28,453 trainable head parameters). "
        "The original trial 5 also trained stage 4. This measures a different fine-tuning scope.",
        "",
        "The runner loads the original notebook's dataset, augmentation, trial 4 model, training, validation and metric code. "
        "It caches four seeded TRAIN views per image with the frozen features in evaluation mode and cycles them by epoch. "
        "VAL uses a single deterministic center crop. The added search varies five settings together. "
        "Loss uses smoothing only during training. The original notebook used fresh augmentations on each pass.",
        "",
        f"Feature caching took {elapsed:.1f} s. Head training and validation across all trials took {df.train_seconds.sum():.1f} s. "
        "The selected model was evaluated once for this search. The original team had already evaluated other checkpoints on TEST.",
        "",
        "| Trial | LR | Weight decay | Batch | Dropout | Smoothing | Epoch | VAL accuracy | VAL macro-F1 | TEST accuracy | TEST macro-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for t in df.itertuples():
        test=f"{t.test_accuracy:.2%} | {t.test_macro_f1:.2%}" if t.selected else "— | —"
        lines.append(f"| {t.trial} | {t.lr:g} | {t.weight_decay:g} | {t.batch_size} | {t.dropout:g} | {t.smoothing:g} | {t.best_epoch} | {t.val_accuracy:.2%} | {t.val_macro_f1:.2%} | {test} |")
    delta=rows[-1]
    lines.extend(["",f"Relative to original ConvNeXt trial 5, the head search changed VAL macro-F1 by {delta['val_f1_change_pp']:+.2f} percentage points and TEST accuracy by {delta['test_accuracy_change_pp']:+.2f} points. "
                  "The two runs also differ in the number of trainable layers and augmentation schedule, so the difference cannot be attributed solely to hyperparameter tuning.",
                  "", "[Evaluated configurations](evaluated_models.csv)", "", "![Models](figures/evaluated_models.png)",
                  "", "[Machine-readable table](table_2_4_convnext_tuning.csv) · [Change from earlier results](tuned_minus_previous.csv)",
                  "","![Search](figures/val_accuracy_by_hyperparameter.png)","","![Curves](figures/selected_training_curves.png)",
                  "","![TEST confusion matrix](figures/test_confusion_matrix.png)",""])
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"text.color":NAVY,"axes.labelcolor":NAVY,"axes.spines.right":False,"axes.spines.top":False})
    trials=pd.read_csv(OUT/"table_2_4_convnext_tuning.csv")
    chosen=trials.loc[trials.val_macro_f1.idxmax()]
    matrix=pd.read_csv(OUT/"test_confusion_matrix.csv",index_col=0)
    n_correct=audit(trials,chosen,matrix)
    plot_search(trials,chosen)
    plot_curves(trials,chosen)
    plot_cm(matrix)
    report(trials,chosen,n_correct)
    print("Verified",len(trials),"trials and",matrix.values.sum(),"predictions")
    print(chosen)

