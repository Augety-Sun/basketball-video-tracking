"""Compare frozen descriptors on initialization references; no GT tracking claims."""
import os,sys,json,time
from pathlib import Path
os.environ["XFORMERS_DISABLED"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from PIL import Image,ImageOps
from basketball_tracking.appearance import DinoDescriptor
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
model=DinoDescriptor(ROOT)
meta=json.loads((ROOT/"outputs/phase5/anchor_metadata.json").read_text())["accepted"]
samples=[];colors=[]
for item in meta:
 f=item["frame_index"];obj_id=item["object_id"]
 rgb=np.array(Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB"))
 mask=np.array(Image.open(ROOT/f"outputs/phase3/multiframe/mask_f{f:06d}_id{obj_id:02d}.png"))>0
 samples.append((rgb,mask))
 ys,xs=np.where(mask);x1,x2=xs.min(),xs.max()+1;y1,y2=ys.min(),ys.max()+1
 hsv=cv2.cvtColor(rgb[y1:y2,x1:x2],cv2.COLOR_RGB2HSV)
 m=mask[y1:y2,x1:x2].astype(np.uint8)
 bands=[]
 for band in range(4):
  lo=band*m.shape[0]//4;hi=(band+1)*m.shape[0]//4
  hist=cv2.calcHist([hsv[lo:hi]],[0,1,2],m[lo:hi],[12,4,4],[0,180,0,256,0,256]).flatten()
  hist=np.sqrt(hist/max(hist.sum(),1))
  bands.append(hist)
 color=np.concatenate(bands);color/=max(np.linalg.norm(color),1e-9);colors.append(color)
ids=np.array([x["object_id"] for x in meta])
variants={}
@torch.inference_mode()
def extract(size,masked):
 tensors=[];weights=[]
 model.size=size
 for rgb,mask in samples:
  if masked: image,weight=model.prepare(rgb,mask)
  else:
   ys,xs=np.where(mask)
   crop=Image.fromarray(rgb).crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
   image=np.array(ImageOps.pad(crop,(size,size),method=Image.Resampling.BICUBIC,color=(124,116,104)),copy=True)
   weight=np.ones((size,size),np.uint8)*255
  tensors.append(torch.from_numpy(image).permute(2,0,1));weights.append(torch.from_numpy(weight))
 x=torch.stack(tensors).cuda().float()/255
 x=(x-model.mean)/model.std
 with torch.autocast("cuda",dtype=torch.bfloat16): result=model.model.forward_features(x)
 cls=torch.nn.functional.normalize(result["x_norm_clstoken"].float(),dim=-1)
 w=torch.stack(weights).cuda().float()[:,None]/255
 w=torch.nn.functional.interpolate(w,size=(size//14,size//14),mode="area").flatten(1)
 patch=result["x_norm_patchtokens"].float()
 pool=(patch*w[...,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(1e-9)
 pool=torch.nn.functional.normalize(pool,dim=-1)
 mixed=torch.nn.functional.normalize(.5*cls+.5*pool,dim=-1)
 return [v.cpu().numpy() for v in [cls,pool,mixed]]
for size in [224,518]:
 cls,pool,mix=extract(size,True)
 variants[f"masked_cls_{size}"]=cls
 variants[f"masked_pool_{size}"]=pool
 variants[f"masked_mix_{size}"]=mix
 cls,_,_=extract(size,False)
 variants[f"bbox_cls_{size}"]=cls
colors=np.stack(colors)
variants["spatial_HSV_only"]=colors
variants["masked_mix_224_plus_HSV"]=np.concatenate([np.sqrt(.6)*variants["masked_mix_224"],np.sqrt(.4)*colors],axis=1)
results={}
for name,features in variants.items():
 similarity=features@features.T
 np.fill_diagonal(similarity,-2)
 best=np.argmax(similarity,axis=1)
 results[name]=dict(same_reference_id_top1=int((ids[best]==ids).sum()),total=len(ids),
    predictions=[dict(query_id=int(ids[i]),query_frame=meta[i]["frame_index"],best_reference_id=int(ids[j]),
                      best_reference_frame=meta[j]["frame_index"],similarity=float(similarity[i,j]))
                 for i,j in enumerate(best)])
report=dict(status="PASS",scope="20 initialization references only; not held-out GT identity accuracy",
 results=results,no_training=True,no_full_E1_improvement_claim=True,
 warning="Selecting variants on these same initialization examples is exploratory; validate on independently labeled frames before changing IDs automatically.")
(ROOT/"reports/phase5_descriptor_ablation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:{"same_id_reference_matches":v["same_reference_id_top1"],"total":v["total"]} for k,v in results.items()},indent=2))
