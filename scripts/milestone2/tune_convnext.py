"""CPU random search for ConvNeXt-Tiny using the team's frozen-backbone notebook path."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT = ROOT / "results/milestone2/classification/convnext_tiny/tuning"
WEIGHTS = ROOT / "checkpoints/classification/convnext_tiny/tuning"
CACHE = WEIGHTS / "cache"
SPLIT = ROOT / "data/splits/splits.json"
NB = ROOT / "notebooks/milestone2/convnext_tiny.ipynb"
SEED, VIEWS, EPOCHS, PATIENCE = 42, 4, 20, 4
SPACE = dict(lr=[0.0001, 0.0003, 0.0006, 0.001, 0.002],
             weight_decay=[0.001, 0.01, 0.03, 0.05],
             batch_size=[16, 32, 64], dropout=[0., 0.1, 0.2, 0.3],
             smoothing=[0., 0.05, 0.1])
N = 12
CONFIGS = [dict(zip(SPACE, v)) for v in random.Random(SEED).sample(
    list(itertools.product(*SPACE.values())), N)]
TABLE = OUT / "table_2_4_convnext_tuning.csv"



def save(obj, p):
    tmp = p.with_suffix(".tmp")
    if p.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    elif p.suffix == ".csv":
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)
    else:
        torch.save(obj, tmp)
    os.replace(tmp, p)



# Only execute the reviewed, pinned cells. No Drive, shell, publication or TEST cells.
CELLS = {
    17: "ff5dccfde33789fe82c03b16e48acd4620fb9a96b9faa1a786968d26d9c259f1",
    21: "174ed9f50717c48d9eca3d30b3ece0a62db8779e2eaac0b28478d4c03eb20d1c",
    22: "d831b32095bed0c6faf2aa1f38431eb478789d6526581c0d930a4188eb00d860",
    23: "6cf1405b41e19cc07e564f3adf04eba6d6696556fb6104e3a2415529f8b641df",
    45: "37b1206dc14373333ab70a3cc69c4d27b64076f1d2bc06f3ff4c13d6ce15dabd",
}


def original():
    nb = json.loads(NB.read_bytes())
    ns = dict(torch=torch,nn=nn,device="cpu",convnext_tiny=convnext_tiny,
              ConvNeXt_Tiny_Weights=ConvNeXt_Tiny_Weights)
    for i,digest in CELLS.items():
        source = "".join(nb["cells"][i]["source"])
        if hashlib.sha256(source.encode()).hexdigest()!=digest:
            raise ValueError(f"Notebook cell {i} changed. Review before executing.")
        exec(compile(source,f"{NB.name} cell {i}","exec"),ns)
    return ns


@torch.no_grad()
def extract(net, ds, view):
    path = CACHE / f"view_{view}.pt"
    if path.exists():
        return torch.load(path,map_location="cpu",weights_only=True)
    net.eval()
    torch.manual_seed(SEED+view)
    vectors, labels = [], []
    start = time.perf_counter()
    for i,(x,y) in enumerate(DataLoader(ds,batch_size=32,shuffle=False)):
        x = net.avgpool(net.features(x.contiguous(memory_format=torch.channels_last)))
        vectors.append(net.classifier[:2](x))
        labels.append(y)
        if (i+1)%20==0:
            print(f"View {view} | {(i+1)*32}/{len(ds)}",flush=True)
    data = torch.cat(vectors),torch.cat(labels)
    assert data[0].shape == (len(ds),768) and torch.isfinite(data[0]).all()
    save(data,path)
    print(f"Cached view {view}/{VIEWS} in {time.perf_counter()-start:.1f}s",flush=True)
    return data


def train(ns,i,cfg,data,val):
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.Dropout(cfg["dropout"]),nn.Linear(768,37))
    opt = torch.optim.AdamW(head.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    loss = nn.CrossEntropyLoss(label_smoothing=cfg["smoothing"])
    start = time.perf_counter()
    best, history = -1, []
    for ep in range(1,EPOCHS+1):
        dl = DataLoader(data[(ep-1)%VIEWS],batch_size=cfg["batch_size"],shuffle=True)
        tl,ta,tf = ns["train_one_epoch"](head,dl,loss,opt,"cpu")
        vl,va,vf = ns["validate_one_epoch"](head,val,nn.CrossEntropyLoss(),"cpu")
        history.append(dict(epoch=ep, train_loss=tl, train_accuracy=ta, train_macro_f1=tf,
                            val_loss=vl, val_accuracy=va, val_macro_f1=vf))
        save(history,OUT/f"trial_{i:02}_history.csv")
        if vf>best:
            best,selected=vf,ep
            save(head[1].state_dict(),WEIGHTS/f"trial_{i:02}_head.pt")
        if ep-selected>=PATIENCE:
            break
    return dict(trial=i,**cfg,best_epoch=selected,epochs_run=ep,
                val_accuracy=history[selected-1]["val_accuracy"],val_macro_f1=best,
                train_seconds=round(time.perf_counter()-start,2))


def final_test(ns,net,winner,split):
    result=OUT/"test_metrics.json"
    if result.exists():
        return json.loads(result.read_bytes())
    net.classifier[2].load_state_dict(torch.load(WEIGHTS/f"trial_{winner['trial']:02}_head.pt",map_location="cpu",weights_only=True))
    net.eval()
    save(dict(state_dict=net.state_dict(),config=winner,classes=split["classes"]),WEIGHTS/"best_convnext_tiny.pt")
    ds=ns["PetDataset"]("test",ns["val_transform"])
    assert len(ds)==3669 and ds.dataset.classes==split["classes"]
    predfile=OUT/"test_predictions.csv"
    if not predfile.exists():
        (OUT/"test_started.flag").touch(exist_ok=False)
        pred=[]
        with torch.no_grad():
            for x,y in DataLoader(ds,batch_size=32,shuffle=False):
                labels=net(x.contiguous(memory_format=torch.channels_last)).argmax(1)
                pred.extend(dict(actual=a,predicted=b) for a,b in zip(y.tolist(),labels.tolist()))
                if len(pred)%640==0:
                    print("TEST",len(pred),flush=True)
        save(pred,predfile)
    with predfile.open() as f:
        records=list(csv.DictReader(f))
    assert len(records)==3669
    actual=[int(r["actual"]) for r in records]
    predicted=[int(r["predicted"]) for r in records]
    acc,f1=ns["calculate_metrics"](actual,predicted)
    from sklearn.metrics import confusion_matrix
    cm=confusion_matrix(actual,predicted,labels=range(37))
    save([{"actual":name,**dict(zip(split["classes"],row))} for name,row in zip(split["classes"],cm.tolist())],
         OUT/"test_confusion_matrix.csv")
    metrics=dict(trial=winner["trial"],test_accuracy=acc,test_macro_f1=f1,correct=int(cm.trace()),
                 images=len(ds),parameters=sum(p.numel() for p in net.parameters()),
                 trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    save(metrics,result)
    (OUT/"test_started.flag").unlink(missing_ok=True)
    return metrics


def main():
    for d in [OUT,WEIGHTS,CACHE]:
        d.mkdir(parents=True,exist_ok=True)
    protocol = dict(seed=SEED,views=VIEWS,max_epochs=EPOCHS,patience=PATIENCE,configs=CONFIGS,
                    splits_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
                    torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                    device="CPU",pretrained="IMAGENET1K_V1",frozen="notebook trial 4, eval mode",
                    notebook_cells=list(CELLS),precision="FP32",selection="maximum VAL macro-F1, first trial on ties",optimizer="AdamW")
    path=OUT/"protocol.json"
    if path.exists():
        assert json.loads(path.read_bytes())==protocol
    else:
        save(protocol,path)
    split=json.loads(SPLIT.read_bytes())
    tr,va=split["train_indices"],split["val_indices"]
    assert len(tr)==2944 and len(va)==736 and set(tr+va)==set(range(3680))
    assert sorted(split["test_indices"])==list(range(3669))
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    ns=original()
    net=ns["trial4_model"].to(memory_format=torch.channels_last)
    assert ns["train_dataset"].dataset.classes==split["classes"]
    trials=[]
    if not (OUT/"selected_config.json").exists():
        start=time.perf_counter()
        val=DataLoader(TensorDataset(*extract(net,ns["val_dataset"],0)),batch_size=64)
        data=[TensorDataset(*extract(net,ns["train_dataset"],i)) for i in range(1,VIEWS+1)]
        if not (OUT/"cache_time.json").exists():
            save({"seconds":time.perf_counter()-start},OUT/"cache_time.json")
    torch.set_num_threads(2)
    for i,cfg in enumerate(CONFIGS,1):
        path=OUT/f"trial_{i:02}.json"
        if not path.exists():
            save(train(ns,i,cfg,data,val),path)
        trials.append(json.loads(path.read_bytes()))
        print(trials[-1],flush=True)
    winner=max(trials,key=lambda t:t["val_macro_f1"])
    save(winner,OUT/"selected_config.json")
    torch.set_num_threads(8)
    test=final_test(ns,net,winner,split)
    assert winner["trial"]==test["trial"]
    save([dict(**t,selected=t==winner,
               test_accuracy=test["test_accuracy"] if t==winner else "",
               test_macro_f1=test["test_macro_f1"] if t==winner else "") for t in trials],TABLE)
    print(winner,test,flush=True)


if __name__=="__main__":
    main()

