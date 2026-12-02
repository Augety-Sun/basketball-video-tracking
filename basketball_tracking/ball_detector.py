"""Official author RT-DETR COCO checkpoint. Inference only, no YOLO or fine-tuning."""
import sys,hashlib,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"third_party/rtdetr/rtdetr_pytorch"))
# Inference-only package bootstrap: official src/__init__ imports obsolete
# training transforms; register only core, nn and zoo without changing model code.
import types,importlib,ast
package=types.ModuleType("src")
package.__path__=[str(ROOT/"third_party/rtdetr/rtdetr_pytorch/src")]
sys.modules["src"]=package
from src.core import YAMLConfig
importlib.import_module("src.nn")
importlib.import_module("src.zoo")
class BallDetector:
    def __init__(self):
        cfg=YAMLConfig(str(ROOT/"third_party/rtdetr/rtdetr_pytorch/configs/rtdetr/rtdetr_r50vd_6x_coco.yml"))
        cfg.yaml_cfg["PResNet"]["pretrained"]=False
        checkpoint=ROOT/"checkpoints/rtdetr/rtdetr_r50vd_6x_coco_from_paddle.pth"
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        weights=state["ema"]["module"] if "ema" in state else state["model"]
        model=cfg.model
        model.load_state_dict(weights,strict=True)
        self.model=model.deploy().cuda().eval()
        self.ball_label=32  # contiguous COCO index; category ID 37.
        source=(ROOT/"third_party/rtdetr/rtdetr_pytorch/src/data/coco/coco_dataset.py").read_text()
        mapping=None
        for node in ast.parse(source).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="mscoco_category2name" for t in node.targets):
                mapping=ast.literal_eval(node.value)
        assert mapping and list(mapping)[self.ball_label]==37 and mapping[37]=="sports ball"
    @torch.inference_mode()
    def detect(self,images,threshold=.12):
        xs=[]
        for image in images:
            a=np.array(image.resize((640,640),Image.Resampling.BILINEAR),copy=True)
            xs.append(torch.from_numpy(a).permute(2,0,1))
        batch=torch.stack(xs).cuda().float()/255.
        result=self.model(batch)
        probs=result["pred_logits"].sigmoid()
        boxes=result["pred_boxes"]
        assert torch.isfinite(probs).all() and torch.isfinite(boxes).all()
        results=[]
        for i,image in enumerate(images):
            scores=probs[i,:,self.ball_label]
            indexes=torch.where((scores>=threshold)&(probs[i].argmax(-1)==self.ball_label))[0]
            keep=torch.argsort(scores[indexes],descending=True)[:10]
            detections=[]
            for j in indexes[keep]:
                cx,cy,w,h=boxes[i,j].cpu().tolist()
                box=[(cx-w/2)*image.width,(cy-h/2)*image.height,(cx+w/2)*image.width,(cy+h/2)*image.height]
                detections.append(dict(score=float(scores[j]),bbox=box,
                    center=[cx*image.width,cy*image.height]))
            results.append(dict(detections=detections,max_ball_class_probability=float(scores.max())))
        return results
