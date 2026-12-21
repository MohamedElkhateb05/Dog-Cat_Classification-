"""Local inference from the three available deployment checkpoints."""
from functools import lru_cache
from pathlib import Path
import base64
import io
import json
import threading
import time
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[1]
LOCK=threading.Lock()


def encode(image,fmt="PNG"):
    data=io.BytesIO()
    image.save(data,fmt,quality=92)
    return "data:image/"+fmt.lower()+";base64,"+base64.b64encode(data.getvalue()).decode()


def decode(payload):
    raw=base64.b64decode(payload.split(",",1)[1],validate=True)
    if len(raw)>12*1024**2:
        raise ValueError("Choose a file smaller than 12 MB.")
    with Image.open(io.BytesIO(raw)) as img:
        if img.width*img.height>24000000 or img.format not in {"JPEG","PNG","WEBP"}:
            raise ValueError("Choose a JPEG, PNG or WebP up to 24 megapixels.")
        image=ImageOps.exif_transpose(img).convert("RGB")
    image.thumbnail((1050,1050))
    return image


@lru_cache(maxsize=3)
def load_model(which):
    import torch
    import torchvision.models as tv
    torch.set_num_threads(6)
    files={"breed":"classification/convnext_tiny/Trial_5/convnext_tiny_trial5_best.pth",
           "semantic":"m2_semantic_unet_resnet34_best.pth","instance":"instance/option_b_trial_1.pt"}
    path=ROOT/"checkpoints"/files[which]
    if not path.is_file() or path.stat().st_size<1000:
        raise FileNotFoundError(files[which])
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if which=="breed":
        # Trial 5 stores a raw state dict. The notebook uses the split file's class order.
        labels=json.loads((ROOT/"data/splits/splits.json").read_bytes())["classes"]
        model=tv.convnext_tiny(weights=None,num_classes=len(labels))
        model.load_state_dict(ck)
        return model.eval(),labels
    elif which=="semantic":
        import segmentation_models_pytorch as smp
        model=smp.Unet(encoder_name="resnet34",encoder_weights=None,in_channels=3,classes=3)
    else:
        from torchvision.ops.misc import FrozenBatchNorm2d
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models.detection.mask_rcnn import MaskRCNN
        # Match the COCO model's frozen BatchNorm, without downloading any weights.
        base=resnet_fpn_backbone(backbone_name="resnet50",weights=None,norm_layer=FrozenBatchNorm2d)
        model=MaskRCNN(base,num_classes=2,min_size=128,max_size=160,
                       rpn_pre_nms_top_n_test=100,rpn_post_nms_top_n_test=50,box_detections_per_img=3)
    model.load_state_dict(ck["state_dict"])
    return model.eval(),ck.get("classes")


def predict(image,which):
    with LOCK:
        import torch
        from torchvision.transforms import functional as F
        model,labels=load_model(which)
        start=time.perf_counter()
        with torch.inference_mode():
            if which=="instance":
                out=model([F.to_tensor(image)])[0]
                if not len(out["scores"]):
                    return dict(empty=True,ms=round(1000*(time.perf_counter()-start),1))
                box=out["boxes"][0].tolist()
                mask=out["masks"][0,0].numpy()>=.5
                score=out["scores"][0].item()
            else:
                resized=F.center_crop(F.resize(image,256),[224,224]) if which=="breed" else F.resize(image,[256,256])
                x=F.normalize(F.to_tensor(resized),[.485,.456,.406],[.229,.224,.225])
                out=model(x.unsqueeze(0))[0]
                if which=="breed":
                    vals,ids=out.softmax(0).topk(5)
                    return dict(ranks=[(labels[i],v) for i,v in zip(ids.tolist(),vals.tolist())],
                                ms=round(1000*(time.perf_counter()-start),1))
                mask=out.argmax(0).numpy()
        ms=round(1000*(time.perf_counter()-start),1)
        layer=np.zeros((*mask.shape,4),dtype=np.uint8)
        layer[mask==1]=[14,211,175,255]
        layer[mask==2]=[255,158,62,255]
        overlay=Image.fromarray(layer).resize(image.size,Image.Resampling.NEAREST)
        if which=="instance":
            ImageDraw.Draw(overlay).rectangle(box,outline="white",width=max(2,image.width//170))
        fractions=[float(np.mean(mask==i)) for i in (1,2,0)]
        return dict(overlay=encode(overlay),fractions=fractions,ms=ms,
                    score=score if which=="instance" else None)

