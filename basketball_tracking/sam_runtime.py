"""Forward-only bounded storage adapter; official model/predictor code is unchanged."""
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from sam2.utils.misc import _load_img_as_tensor
from sam2.build_sam import build_sam2_video_predictor

ROOT=Path(__file__).resolve().parents[1]
class LazyFrames:
    def __init__(self,paths,image_size,capacity=2):
        self.paths=paths
        self.image_size=image_size
        self.capacity=capacity
        self.cache=OrderedDict()
        self.mean=torch.tensor((.485,.456,.406),dtype=torch.float32)[:,None,None]
        self.std=torch.tensor((.229,.224,.225),dtype=torch.float32)[:,None,None]
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        if i not in self.cache:
            image,_,_=_load_img_as_tensor(str(self.paths[i]),self.image_size)
            image=image.float()
            image-=self.mean
            image/=self.std
            self.cache[i]=image
            if len(self.cache)>self.capacity: self.cache.popitem(last=False)
        self.cache.move_to_end(i)
        return self.cache[i]

def build():
    return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",
        str(ROOT/"checkpoints/sam2.1_hiera_large.pt"),device="cuda")

def init_lazy(predictor,n=18156):
    # Official init constructs all keys and computes frame0; replace only frame storage.
    state=predictor.init_state(str(ROOT/"outputs/phase3/initialization_frame"),
        offload_video_to_cpu=True,offload_state_to_cpu=True)
    paths=[ROOT/f"outputs/full_video/frames/{i:06d}.jpg" for i in range(n)]
    state["images"]=LazyFrames(paths,predictor.image_size)
    state["num_frames"]=n
    return state

def prompts(predictor,state,annotation,max_frame=None):
    events=[]
    inputs=[dict(object_id=o["object_id"],**obs) for o in annotation["objects"] for obs in o["observations"]
             if max_frame is None or obs["frame_index"]<=max_frame]
    for p in sorted(inputs,key=lambda p:(p["frame_index"],p["object_id"])):
        f,ids,logits=predictor.add_new_points_or_box(state,frame_idx=p["frame_index"],
            obj_id=p["object_id"],box=np.array(p["bbox"],dtype=np.float32))
        area=int((logits[ids.index(p["object_id"])]>0).sum().item())
        method="box"
        # Use the same frozen mask re-prompts recorded in Phase3 for every experiment.
        if p.get("mask_reprompt_file"):
            mask=np.array(Image.open(ROOT/p["mask_reprompt_file"]),copy=True)>0
            f,ids,logits=predictor.add_new_mask(state,frame_idx=p["frame_index"],obj_id=p["object_id"],mask=mask)
            area=int((logits[ids.index(p["object_id"])]>0).sum().item())
            method="phase3_fixed_mask_reprompt"
        if area==0: raise RuntimeError(f"Empty fixed prompt: {p}")
        events.append(dict(frame_index=f,object_id=p["object_id"],method=method,mask_pixels=area))
    return events

def prune(predictor,state,current,keep=32):
    assert not predictor.training
    assert predictor.memory_temporal_stride_for_eval==1
    assert predictor.num_maskmem<=keep
    assert predictor.max_obj_ptrs_in_encoder<=keep
    cutoff=current-keep+1
    for obj_idx,outputs in state["output_dict_per_obj"].items():
        for frame in list(outputs["non_cond_frame_outputs"]):
            if frame<cutoff: del outputs["non_cond_frame_outputs"][frame]
        for frame in list(state["frames_tracked_per_obj"][obj_idx]):
            if frame<cutoff: del state["frames_tracked_per_obj"][obj_idx][frame]
    # All conditioning frames, prompts and current model state remain intact.
