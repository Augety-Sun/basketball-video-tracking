"""Frozen DINOv2 descriptors, explicit quality filtering, conservative candidate matching."""
from collections import deque
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageOps
from scipy.optimize import linear_sum_assignment

def mask_quality(rgb,mask,overlap=False):
    ys,xs=np.where(mask)
    if len(xs)==0: return {"accepted":False,"reasons":["empty_mask"],"area":0}
    box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    x1,y1,x2,y2=box;w=x2-x1;h=y2-y1
    area=int(len(xs));fill=area/(w*h)
    gray=cv2.cvtColor(rgb[y1:y2,x1:x2],cv2.COLOR_RGB2GRAY)
    inside=cv2.erode(mask[y1:y2,x1:x2].astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    lap=cv2.Laplacian(gray,cv2.CV_32F)
    blur=float(lap[inside].var()) if inside.any() else 0.
    reasons=[]
    if overlap: reasons.append("large_inter_object_mask_overlap")
    if area<400 or area>.12*mask.size: reasons.append("mask_area")
    if h<45 or w<12 or w/h>1.6: reasons.append("insufficient_person_geometry")
    if fill<.12: reasons.append("sparse_or_fragmented_mask")
    if x1<=1 or y1<=1 or x2>=rgb.shape[1]-1 or y2>=rgb.shape[0]-1: reasons.append("frame_border_truncation")
    if blur<8: reasons.append("low_visible_texture_or_blur")
    return dict(accepted=not reasons,reasons=reasons,area=area,bbox=box,fill_ratio=fill,visible_laplacian_variance=blur)

def duplicate_flags(masks):
    flags=[False]*len(masks)
    areas=masks.sum(axis=(1,2))
    for i in range(len(masks)):
        for j in range(i+1,len(masks)):
            if not areas[i] or not areas[j]: continue
            intersection=int((masks[i]&masks[j]).sum())
            if intersection/min(areas[i],areas[j])>.5:
                flags[i]=flags[j]=True
    return flags

class DinoDescriptor:
    def __init__(self,root,size=224):
        self.size=size
        self.model=torch.hub.load(str(root/"third_party/dinov2"),"dinov2_vitl14",source="local",pretrained=False)
        weights=torch.load(root/"checkpoints/dinov2_vitl14_pretrain.pth",map_location="cpu",weights_only=True)
        self.model.load_state_dict(weights,strict=True)
        self.model.eval().cuda()
        self.mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def prepare(self,rgb,mask):
        ys,xs=np.where(mask)
        assert len(xs)>0
        margin=4
        x1=max(0,int(xs.min())-margin);x2=min(rgb.shape[1],int(xs.max())+1+margin)
        y1=max(0,int(ys.min())-margin);y2=min(rgb.shape[0],int(ys.max())+1+margin)
        crop=rgb[y1:y2,x1:x2].copy();visible=mask[y1:y2,x1:x2]
        crop[~visible]=[124,116,104]
        image=ImageOps.pad(Image.fromarray(crop),(self.size,self.size),method=Image.Resampling.BICUBIC,color=(124,116,104))
        weight=ImageOps.pad(Image.fromarray(visible.astype(np.uint8)*255),(self.size,self.size),method=Image.Resampling.NEAREST,color=0)
        return np.array(image,copy=True),np.array(weight,copy=True)
    @torch.inference_mode()
    def embed(self,samples):
        if not samples: return np.empty((0,1024),np.float32)
        tensors=[];weights=[]
        for rgb,mask in samples:
            x,m=self.prepare(rgb,mask)
            tensors.append(torch.from_numpy(x).permute(2,0,1))
            weights.append(torch.from_numpy(m))
        x=torch.stack(tensors).cuda().float()/255
        x=(x-self.mean)/self.std
        m=torch.stack(weights).cuda().float()[:,None]/255
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=self.model.forward_features(x)
        cls=torch.nn.functional.normalize(out["x_norm_clstoken"].float(),dim=-1)
        patch=out["x_norm_patchtokens"].float()
        side=self.size//14
        m=torch.nn.functional.interpolate(m,size=(side,side),mode="area").flatten(1)
        pooled=(patch*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1e-6)
        pooled=torch.nn.functional.normalize(pooled,dim=-1)
        feature=cls  # selected masked CLS baseline; alternative pooling retained in ablation
        assert feature.shape==(len(samples),1024) and torch.isfinite(feature).all()
        return feature.cpu().numpy()

class AppearanceBank:
    def __init__(self,features,ids,min_similarity=.80,min_margin=.04):
        self.anchor_features=features
        self.anchor_ids=np.asarray(ids)
        self.ids=sorted(set(ids))
        self.history={i:deque(maxlen=8) for i in self.ids}
        self.min_similarity=min_similarity
        self.min_margin=min_margin
    def scores(self,features,anchors_only=False):
        result=[]
        for obj_id in self.ids:
            gallery=self.anchor_features[self.anchor_ids==obj_id]
            anchor=(features@gallery.T).max(axis=1)
            if self.history[obj_id] and not anchors_only:
                history=np.stack([x["feature"] for x in self.history[obj_id]])
                score=.75*anchor+.25*(features@history.T).max(axis=1)
            else: score=anchor
            result.append(score)
        return np.stack(result,axis=1)
    def associate(self,features):
        if len(features)==0: return []
        scores=self.scores(features)
        rows,cols=linear_sum_assignment(-scores)
        assignment=dict(zip(rows.tolist(),cols.tolist()))
        results=[]
        for i,row in enumerate(scores):
            order=np.argsort(-row)
            best=int(order[0]);score=float(row[best]);margin=score-float(row[order[1]])
            chosen=assignment.get(i)
            accepted=(chosen==best and score>=self.min_similarity and margin>=self.min_margin)
            results.append(dict(assigned_id=self.ids[best] if accepted else None,
                best_candidate_id=self.ids[best],similarity=score,margin=margin,
                status="MATCHED_CANDIDATE" if accepted else "UNRESOLVED_APPEARANCE",
                alternatives=[dict(object_id=self.ids[int(j)],similarity=float(row[j])) for j in order[:3]]))
        accepted=[x["assigned_id"] for x in results if x["assigned_id"] is not None]
        assert len(accepted)==len(set(accepted))
        return results
    def update(self,feature,source_id,result,frame):
        obj_id=result["assigned_id"]
        if obj_id is None or obj_id!=source_id: return False
        score=self.scores(feature[None],anchors_only=True)[0]
        order=np.argsort(-score)
        if self.ids[int(order[0])]!=obj_id or score[order[0]]<.90 or score[order[0]]-score[order[1]]<.05: return False
        self.history[obj_id].append(dict(frame_index=frame,feature=feature.copy()))
        return True
