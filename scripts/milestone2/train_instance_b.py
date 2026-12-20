"""Option B. Full M1 split, original training loop and benchmarked CPU configuration."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import time

import pandas as pd
import torch
import torchvision
from torchvision.datasets import OxfordIIITPet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.milestone2.benchmark_instance import build, team, SEED, DEVICE, RATES, THREADS

OUT = ROOT/"results/milestone2/instance"
CK = ROOT/"checkpoints/instance"
SPLITS = ROOT/"data/splits/splits.json"
EPOCHS = 2


def write(path, data):
    temp=path.with_suffix(".tmp")
    if path.suffix==".pt":
        torch.save(data,temp)
    else:
        temp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    temp.replace(path)


def log(message):
    stamp=datetime.now().astimezone().isoformat(timespec="seconds")
    print(stamp,message,flush=True)
    write(OUT/"status.json",dict(updated=stamp,phase=message))


class Progress:
    def __init__(self,loader,label):
        self.loader=loader
        self.label=label
        self.epoch=0

    def __iter__(self):
        self.epoch+=1
        start=time.perf_counter()
        total=len(self.loader)
        for i,batch in enumerate(self.loader,1):
            yield batch
            if i%100==0 or i==total:
                log(f"{self.label} pass {self.epoch}: {i}/{total} batches in {time.perf_counter()-start:.1f}s")


def load_data():
    split=json.loads(SPLITS.read_bytes())
    tr,va,te=[split[k+"_indices"] for k in ("train","val","test")]
    assert len(tr)==2944 and len(va)==736 and set(tr+va)==set(range(3680))
    assert sorted(te)==list(range(3669))
    base=OxfordIIITPet(team.RAW_DIR,split="trainval",target_types="segmentation",download=False)
    return base,tr,va,te


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    CK.mkdir(exist_ok=True,parents=True)
    base,tr,va,te=load_data()
    proto=dict(configuration="B",train=len(tr),val=len(va),test=len(te),device="cpu",
               torch=str(torch.__version__),torchvision=str(torchvision.__version__),
               split_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),seed=SEED,
               batch_size=2,epochs=EPOCHS,learning_rates=RATES,threads=THREADS,
               min_size=128,max_size=160,backbone_and_fpn_frozen=True,
               rpn_pre_nms=[200,100],rpn_post_nms=[100,50],roi_batch_size=64,
               detections_per_image=3,pretraining="COCO_V1",border_merged=True,
               optimizer="SGD",momentum=0.9,weight_decay=0.0001,
               selection="highest VAL mask AP 0.50:0.95 across epochs and rates")
    protocol=OUT/"option_b_protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_bytes())==proto
    else:
        write(protocol,proto)
    results=[]
    for i,lr in enumerate(RATES,1):
        team.seed_everything(SEED)
        checkpoint=CK/f"option_b_trial_{i}.pt"
        record=OUT/f"option_b_trial_{i}.json"
        if not record.exists():
            log(f"Trial {i} LR {lr} starting")
            model=build()
            train=team._loader(team.PetInstanceDataset(base,tr,True),2,True,SEED)
            val=team._loader(team.PetInstanceDataset(base,va,False),2,False,SEED)
            result=team.train_trial(model,Progress(train,f"Trial {i} TRAIN"),
                                    Progress(val,f"Trial {i} VAL"),DEVICE,lr,EPOCHS,3)
            state=result.pop("state_dict")
            assert state and len(result["history"])==EPOCHS
            result.update(trial=i,learning_rate=lr)
            write(checkpoint,dict(state_dict=state,protocol=proto,**result))
            write(record,result)
            del model,state
        assert checkpoint.is_file()
        results.append(json.loads(record.read_bytes()))
        pd.DataFrame([dict(trial=r["trial"],**h) for r in results for h in r["history"]]).to_csv(
            OUT/"m2_instance_val_trials.csv",index=False)
        log(f"Trial {i} complete: {results[-1]['best_val_metrics']}")
    selected=max(results,key=lambda r:r["best_val_metrics"]["mask_ap"])
    write(OUT/"selected_config.json",selected)
    log(f"Selected trial {selected['trial']} epoch {selected['best_epoch']} from VAL")


if __name__=="__main__":
    main()

