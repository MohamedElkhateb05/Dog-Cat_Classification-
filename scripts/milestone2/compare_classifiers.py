"""Build Table 2.1 from archived runs. Only TRAIN and VAL embeddings are loaded."""
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.knn import (classification_metrics, pairwise_distances,
                     predict_from_distances, standardize_features)

M1 = ROOT / "results/milestone1/knn"
BASE = ROOT / "results/milestone2/classification"
R, C, S = [BASE / n for n in ("resnet50", "convnext_tiny", "swin_tiny")]
OUT = BASE / "comparison"
KNN, RES, SWIN, CONV = "M1 K-NN", "ResNet-50", "Swin-Tiny", "ConvNeXt-Tiny"
read = pd.read_csv


def load(path):
    return json.loads(path.read_bytes())


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g", lineterminator="\n")


def baseline():
    grid = read(M1 / "task7_knn_val_grid.csv")
    best = grid.loc[grid.val_accuracy.idxmax()]
    assert (best.feature_set, best.k, best.metric) == ("backbone", 5, "cosine")
    row = read(M1 / "task7_final_metrics.csv").query(
        "feature_set == 'backbone' and classifier == 'K-NN' and k == 5 and metric == 'cosine'"
    ).squeeze()
    data = ROOT / "features/backbone"
    train, val = [np.load(data / f"X_backbone_{s}.npy") for s in ("train", "val")]
    yt, yv = [np.load(data / f"y_{s}.npy") for s in ("train", "val")]
    assert train.shape == (2944, 768) and val.shape == (736, 768)
    raw = read(S / "val_model_comparison.csv").iloc[1]
    audit = []
    for label, (x, y), ref in [
        ("M1 TRAIN standardization", standardize_features(train, val), row),
        ("Swin branch raw embeddings", (train, val), raw),
    ]:
        pred = predict_from_distances(pairwise_distances(x, y, metric="cosine"), yt, k=5)
        acc, f1, _, _ = classification_metrics(yv, pred)
        np.testing.assert_allclose([acc, f1], [ref.val_accuracy, ref.val_macro_f1], atol=1e-8)
        audit.append(dict(protocol=label, correct=round(acc*736), total=736,
                          val_accuracy=acc, val_macro_f1=f1))
    save(pd.DataFrame(audit), "knn_validation_check")
    return row


def initial_trials():
    records = []
    for _, r in read(R / "ResNet50_8_Trials_Comparison.csv").iterrows():
        n, epoch = int(r.Trial), int(r["Best Epoch"])
        h = read(R / f"Trial_{n}/training_history.csv").set_index("epoch").loc[epoch]
        records.append([RES, n, epoch, h.val_accuracy, h.val_macro_f1, r["Training Time (sec)"]])
    for _, r in read(C / "Final/trial_comparison.csv").iterrows():
        n, epoch = int(r.Trial), int(r["Best Epoch"])
        history = (load(C / f"Trial_{n}/trial{n}_results.json")["history"] if n > 1
                   else load(C / "training_history.json"))
        h = pd.DataFrame(history).iloc[epoch-1]
        records.append([CONV, n, epoch, h.val_accuracy, h.val_macro_f1, r["Training Time (min)"]*60])
    cols = ["trial", "best_epoch", "val_accuracy", "val_macro_f1", "training_time_seconds"]
    for row in read(S / "classifier_trials.csv")[cols].values.tolist():
        records.append([SWIN, *row])
    trials = pd.DataFrame(records, columns=["model", *cols])
    for col in ["trial", "best_epoch"]:
        trials[col] = trials[col].astype(int)
    assert all(sorted(g.trial) == list(range(1, 9)) for _, g in trials.groupby("model"))
    trials["selected"] = trials.groupby("model").val_macro_f1.transform("max") == trials.val_macro_f1
    save(trials.sort_values(["model", "trial"]), "initial_24_trials")
    return trials[trials.selected].set_index("model")


def check_test(table):
    classes = load(ROOT / "data/splits/splits.json")["classes"]
    conv = read(C / "Final/final_classification_report.csv", index_col=0).loc[classes]
    per = pd.DataFrame({"breed": classes, "support": conv.support.to_numpy(int)})
    assert per.support.sum() == 3669
    for model, path in [(KNN, M1 / "task7_confusion_backbone_knn.csv"),
                        (RES, R / "ResNet50_Test_Confusion_Matrix.csv"),
                        (SWIN, S / "transformer_test_confusion.csv"),
                        (CONV, C / "Final/final_confusion_matrix.png")]:
        assert path.is_file()
        table.loc[model, "confusion_matrix"] = path.relative_to(ROOT).as_posix()
        if model == CONV:
            correct = np.rint(conv.recall.to_numpy()*per.support.to_numpy())
            f1 = conv["f1-score"].to_numpy()
        else:
            df = read(path, index_col=None if model == SWIN else 0)
            assert list(df.columns) == (list(map(str, range(37))) if model == KNN else classes)
            cm = df.to_numpy(int)
            np.testing.assert_array_equal(cm.sum(1), per.support)
            correct = cm.diagonal()
            f1 = 2*correct/(cm.sum(1)+cm.sum(0))
        per[model] = f1
        table.loc[model, "test_correct"] = int(correct.sum())
        np.testing.assert_allclose([correct.sum()/3669, f1.mean()],
            [table.at[model,"test_accuracy"], table.at[model,"test_macro_f1"]], atol=1e-7)
    table["test_correct"] = table.test_correct.astype(int)
    save(per, "test_f1_by_breed")


def compare():
    k = baseline()
    winners = initial_trials()
    assert winners.trial.to_dict() == {RES: 3, SWIN: 7, CONV: 5}
    tuned = read(S / "random-search_trials.csv").sort_values("val_macro_f1").iloc[-1]
    assert tuned.trial == 12
    r = load(R / "ResNet50_Final_Test_Metrics.json")
    c = load(C / "Final/final_test_metrics.json")
    cost = load(C / "Final/model_complexity.json")
    report = load(S / "test_metrics_once.json")
    s, b = report["transformer"], report["knn_m1_swin_k5_cosine"]
    assert r["selected_trial"] == 3 and c["selected_trial"] == cost["selected_trial"] == 5
    rows = []
    for name, initial, final, stage, metrics, params, size, ms, notes in [
        (KNN, k, k, "k=5 cosine", (k.test_accuracy,k.test_macro_f1), 0, b["model_size_mb"],
         b["inference_ms_per_image"], "Cached TRAIN embeddings and labels only; excludes frozen encoder"),
        (RES, winners.loc[RES], winners.loc[RES], "initial 3", (r["test_accuracy"],r["test_macro_f1"]),
         r["total_parameters"],r["model_weights_size_mb"],r["inference_time_per_image_ms"],"VAL batch 16 FP16 T4"),
        (SWIN, winners.loc[SWIN], tuned, "random search 12", (s["accuracy"],s["macro_f1"]),
         s["parameters"],s["model_size_mb"],s["inference_ms_per_image"],"TEST timing from tuned checkpoint"),
        (CONV,winners.loc[CONV],winners.loc[CONV],"initial 5",(c["test_accuracy"],c["test_macro_f1"]),
         cost["total_parameters"],cost["checkpoint_size_mb"],cost["inference_time_ms_per_image"],"Single synthetic image CUDA"),
    ]:
        rows.append(dict(model=name, initial_trial=0 if name==KNN else int(initial.trial),
                         initial_val_accuracy=initial.val_accuracy, initial_val_macro_f1=initial.val_macro_f1,
                         evaluated_setting=stage, evaluated_val_accuracy=final.val_accuracy,
                         evaluated_val_macro_f1=final.val_macro_f1, test_accuracy=metrics[0], test_macro_f1=metrics[1],
                         gain_vs_knn_pp=100*(metrics[0]-k.test_accuracy), parameters=params, reported_size_mb=size,
                         train_seconds=0 if name==KNN else final.training_time_seconds,
                         reported_ms_per_image=ms, cost_scope=notes))
    table = pd.DataFrame(rows).set_index("model")
    check_test(table)
    save(table.reset_index(),"table_2_1_classifiers")
    gaps = []
    for a,b in combinations(table.index[::-1],2):
        diff = {col+"_pp":100*(table.at[a,col]-table.at[b,col]) for col in
                ["initial_val_accuracy","initial_val_macro_f1","test_accuracy","test_macro_f1"]}
        gaps.append(dict(model_a=a,model_b=b,extra_correct=int(table.at[a,"test_correct"]-table.at[b,"test_correct"]),**diff))
    save(pd.DataFrame(gaps),"pairwise_a_minus_b")
    print(table[["initial_val_accuracy","initial_val_macro_f1","test_correct","test_accuracy","test_macro_f1"]])
    return table

def cost_comparison():
    timings = read(M1.parent / "cost/task8_cost_table.csv")
    grid = read(M1 / "task7_knn_val_grid.csv").rename(columns={"metric":"distance"})
    keys = ["feature_set", "k", "distance"]
    matched = grid.merge(timings.query("record_type=='task7_knn'")[keys+["prediction_ms_per_image"]],
                         on=keys, how="left", validate="one_to_one")
    selected = read(M1.parent / "feature_selection/task1_4_feature_selection.csv")
    records = []
    for r in matched.itertuples():
        records.append(["M1", "K-NN", f"{r.feature_set} k={r.k} {r.distance}", r.val_accuracy, r.prediction_ms_per_image])
    for r in selected.itertuples():
        records.append(["M1", "mRMR", f"{r.k} features k={r.knn_k} {r.distance}",r.val_accuracy,r.val_prediction_ms_per_image])
    for r in read(M1 / "task7_1nn_val.csv").itertuples():
        records.append(["M1","1-NN",r.feature_set,r.val_accuracy,np.nan])
    for r in read(OUT / "initial_24_trials.csv").itertuples():
        records.append(["M2", r.model, f"initial {r.trial}", r.val_accuracy, r.training_time_seconds])
    for r in read(S / "random-search_trials.csv").itertuples():
        records.append(["M2","Swin search",f"search {r.trial}",r.val_accuracy,r.training_time_seconds])
    costs = pd.DataFrame(records, columns=["stage","model","setting","val_accuracy","cost"])
    costs["unit"] = np.where(costs.stage=="M1","cached prediction ms/image","training seconds")
    save(costs,"validation_accuracy_vs_cost")
    fig, axes = plt.subplots(1,2,figsize=(12,5.7))
    fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.77, wspace=.22)
    fig.text(.07,.91,"Validation accuracy and recorded cost",fontsize=19,weight="bold")
    fig.text(.07,.845,"Each point is a configuration. The panels use different clocks and cannot rank end-to-end speed.",fontsize=11)
    for ax, stage, colors in zip(axes, ["M1","M2"], [["#38579e","#d46921"],["#008574","#c15d29","#38579e","#9161ab"]]):
        subset = costs[(costs.stage==stage) & costs.cost.notna()]
        for (name,g), color in zip(subset.groupby("model",sort=False),colors):
            ax.scatter(g.cost,g.val_accuracy*100,s=36,color=color,alpha=.8,label=name)
        ax.set_xlabel(stage+"   /   "+subset.unit.iloc[0])
        ax.set_ylabel("VAL accuracy (%)")
        ax.legend(fontsize=8,loc="best",frameon=False)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e6ed")
        ax.spines[:].set_visible(False)
    axes[0].set_xscale("log")
    fig.text(.07,.055,f"{costs.cost.isna().sum()} settings lack timing and remain in the CSV. M1 excludes feature extraction. M2 uses the original training hardware.",fontsize=10)
    fig.savefig(OUT/"validation_accuracy_vs_cost.png",dpi=170)
    plt.close(fig)


def figure(table):
    plt.rcParams.update({"text.color":"#183047","axes.labelcolor":"#183047","xtick.color":"#53697a",
                         "ytick.color":"#183047","font.family":"DejaVu Sans"})
    fig, axes = plt.subplots(1,2,figsize=(12,5.2))
    fig.subplots_adjust(left=.16,right=.965,top=.69,bottom=.25,wspace=.22)
    fig.text(.045,.875,"Breed classification   /   Oxford-IIIT Pet",fontsize=20,weight="bold")
    fig.text(.045,.79,"ConvNeXt leads initial validation. Its recorded test accuracy exceeds tuned Swin by 3 images out of 3,669.",fontsize=11)
    for ax,(col,title) in zip(axes,[("initial_val_macro_f1","Initial validation  ·  macro-F1"),("test_accuracy","Recorded test  ·  accuracy")]):
        ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=11)
        for i,(name,x) in enumerate((100*table[col]).items()):
            color = ["#687989","#ba5923","#3d60aa","#007967"][i]
            ax.hlines(i,90,x,lw=3,color=color,alpha=.45)
            ax.scatter(x,i,s=90,c=color,zorder=4)
            ax.text(x+.2,i,f"{x:.2f}%",va="center",color=color,weight="bold",fontsize=11)
        ax.set(xlim=(90,98.2),ylim=(-.55,3.55))
        ax.set_xticks(range(90,99,2),[f"{n}%" for n in range(90,99,2)])
        ax.set_yticks(range(4),table.index if ax==axes[0] else [""]*4)
        ax.tick_params(length=0,pad=8)
        ax.grid(axis="x",color="#dbe2ea")
        ax.spines[:].set_visible(False)
    fig.text(.045,.086,"Swin uses initial trial 7 on the left and random-search trial 12 on the right. K-NN uses standardized frozen Swin embeddings.",fontsize=10)
    fig.savefig(OUT/"classifier_comparison.png",dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = compare()
    figure(table)
    cost_comparison()
