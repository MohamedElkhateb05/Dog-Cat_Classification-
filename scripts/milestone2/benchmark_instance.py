"""Short CPU timing runs on TRAIN and VAL only. Not a model selection run."""
import contextlib
import csv
import io
import json
from pathlib import Path
import random
import statistics
import sys
import time
import torch
from torchvision.datasets import OxfordIIITPet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import instance_segmentation as team

OUT = ROOT / 'results/milestone2/instance/benchmark'
DEVICE = torch.device('cpu')
SEED = 42
N = 32
THREADS = 6
RATES = [0.001,0.005]
clock = time.perf_counter


def build():
    m = team.build_model(pretrained=True)
    m.backbone.requires_grad_(False)
    m.transform.min_size = (128,)
    m.transform.max_size = 160
    m.rpn._pre_nms_top_n = dict(training=200,testing=100)
    m.rpn._post_nms_top_n = dict(training=100,testing=50)
    m.roi_heads.detections_per_img = 3
    m.roi_heads.fg_bg_sampler.batch_size_per_image = 64
    m.train()
    assert (m.rpn.pre_nms_top_n(), m.rpn.post_nms_top_n())==(200,100)
    m.eval()
    assert (m.rpn.pre_nms_top_n(), m.rpn.post_nms_top_n())==(100,50)
    return m


class Timed:
    def __init__(self, loader):
        self.loader=loader
        self.times=[]

    def __iter__(self):
        t=clock()
        for batch in self.loader:
            yield batch
            self.times.append(clock()-t)
            t=clock()
        self.end=clock()


def write(name, records):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    split=json.loads((ROOT/'data/splits/splits.json').read_bytes())
    base=OxfordIIITPet(team.RAW_DIR,split='trainval',target_types='segmentation',download=False)
    full=split['train_indices']
    val=split['val_indices']
    assert len(full)==2944 and len(val)==736 and set(full).isdisjoint(val)
    rng=random.Random(SEED)
    small=[idx for k in range(37) for idx in rng.sample([i for i in full if base._labels[i]==k],20)]
    assert len(set(small))==740 and set(small)<=set(full)
    pools={'B':full,'C':small}
    vid=rng.sample(val,N)
    vd=team.PetInstanceDataset(base,vid,False)
    def loader(ids):
        return team._loader(team.PetInstanceDataset(base,ids,True),2,True,SEED)
    def vl():
        return team._loader(vd,2,False,SEED)
    meta=dict(seed=SEED,train_pool_c=small,validation_sample=vid,torch=str(torch.__version__),
              threads=THREADS,device='cpu',rates=RATES,batch_size=2,epochs_per_rate_projected=2,
              training_samples={},validation_count=len(val),test_count=len(split['test_indices']))
    team.seed_everything()
    warm=build()
    print("Warming up original training and evaluation loops",flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        team.train_trial(warm,loader(full[:4]),team._loader(team.PetInstanceDataset(base,vid[:4],False),2,False,SEED),DEVICE,0.001,1,3)
    del warm
    rows=[]
    batches=[]
    for option,lr in [('B',.001),('C',.001),('C',.005),('B',.005)]:
        team.seed_everything()
        ids=rng.sample(pools[option],N)
        meta['training_samples'][f'{option}_{lr}']=ids
        print('Starting',option,lr,len(ids),'TRAIN and',len(vid),'VAL',flush=True)
        start=clock()
        model=build()
        setup=clock()-start
        tr,va=Timed(loader(ids)),Timed(vl())
        with contextlib.redirect_stdout(io.StringIO()):
            res=team.train_trial(model,tr,va,DEVICE,lr,1,3)
        assert len(tr.times)==len(va.times)==N//2
        for phase,timer in [('train',tr),('val',va)]:
            batches.extend(dict(option=option,lr=lr,phase=phase,batch=i+1,seconds=t) for i,t in enumerate(timer.times))
        row=dict(option=option,lr=lr,train_images=N,val_images=N,model_setup_s=setup,
                 train_s=res['training_seconds'],val_batches_s=sum(va.times),
                 extra_s=res['trial_seconds']-res['training_seconds']-sum(va.times),
                 train_loss=res['history'][0]['train_loss'])
        rows.append(row)
        print(row,flush=True)
        write('measured_runs.csv',rows)
        write('measured_batches.csv',batches)
        (OUT/'protocol.json').write_text(json.dumps(meta,indent=2))
        del res
    print('Timing separate semantic model comparison on VAL',flush=True)
    masks={}
    with torch.no_grad():
        model.eval()
        for images,targets in vl():
            for prediction,target in zip(model(list(images)),targets):
                from pycocotools import mask as mask_utils
                team._append_coco_predictions(prediction,int(target['image_id'].item()),mask_utils,[],[],masks)
    assert len(masks)==N
    checkpoint=ROOT/'checkpoints/m2_semantic_unet_resnet34_best.pth'
    start=clock()
    paired,_=team.compare_with_semantic_model(base,vid,vd,masks,checkpoint,DEVICE)
    cold=clock()-start
    assert len(paired)==N
    start=clock()
    paired,_=team.compare_with_semantic_model(base,vid,vd,masks,checkpoint,DEVICE)
    repeat=clock()-start
    assert len(paired)==N
    meta.update(semantic_s=cold,semantic_repeat_s=repeat)
    (OUT/'protocol.json').write_text(json.dumps(meta,indent=2))
    print('VAL semantic passes',cold,repeat,flush=True)
    # Same model and batch settings, so pool both options for a matched cost per image.
    train=statistics.mean(r['train_s']/N for r in rows)
    val=statistics.mean(r['val_batches_s']/N for r in rows)
    other=statistics.mean(r['extra_s']/N for r in rows)
    projections=[]
    for option,pool in pools.items():
        parts=dict(training_s=train*4*len(pool),validation_s=(val+other)*4*len(split['val_indices']),
                   test_s=(val+other)*len(split['test_indices']),semantic_s=repeat/N*len(split['test_indices']),
                   benchmark_and_setup_s=44*val+3*statistics.mean(r['model_setup_s'] for r in rows))
        projections.append(dict(option=option,train_pool=len(pool),total_hours=sum(parts.values())/3600,**parts))
    write('projected_runtime.csv',projections)
    print(projections,flush=True)


if __name__=='__main__':
    main()

