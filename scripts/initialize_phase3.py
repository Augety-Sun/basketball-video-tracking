"""Actual SAM2 multi-object first-frame prompting from reviewable JSON."""
import os
os.environ.setdefault("XFORMERS_DISABLED","1")
import json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
from sam2.build_sam import build_sam2_video_predictor
a=json.loads((ROOT/"annotations/initialization.json").read_text())
objects=a["objects"]
assert 6<=len(objects)<=10
ids=[o["object_id"] for o in objects]
assert all(isinstance(i,int) and i>0 for i in ids) and len(ids)==len(set(ids))
for o in objects:
    x1,y1,x2,y2=o["bbox"]
    assert 0<=x1<x2<=a["image_width"] and 0<=y1<y2<=a["image_height"]
torch.set_num_threads(4)
out=ROOT/"outputs/phase3"
torch.cuda.reset_peak_memory_stats()
start=time.perf_counter()
palette=[(255,70,70),(70,220,90),(70,140,255),(255,190,40),(210,80,250),(40,220,210),(255,110,200),(160,220,60),(190,130,60),(130,150,255)]
report={"phase":3,"model":"SAM2.1 Hiera Large","source_frame_index":0,
        "review_status":a["review_status"],"device":torch.cuda.get_device_name(0)}
with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
    predictor=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",
            str(ROOT/"checkpoints/sam2.1_hiera_large.pt"),device="cuda")
    state=predictor.init_state(str(out/"initialization_frame"),offload_video_to_cpu=True,
        offload_state_to_cpu=True)
    for o in objects:
        predictor.add_new_points_or_box(state,frame_idx=0,obj_id=o["object_id"],
            box=np.asarray(o["bbox"],dtype=np.float32))
    # Consolidate all prompts via official propagation; only first frame in Phase3.
    frame_idx, output_ids, logits=next(predictor.propagate_in_video(state))
    assert frame_idx==0 and set(output_ids)==set(ids)
    assert torch.isfinite(logits).all()
    masks=(logits[:,0]>0).cpu().numpy()
torch.cuda.synchronize()
report["elapsed_seconds"]=time.perf_counter()-start
report["peak_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
base=np.asarray(Image.open(ROOT/"outputs/full_video/first_frame.png").convert("RGB"))
overlay=base.copy()
rows=[]
for idx,obj_id in enumerate(output_ids):
    mask=masks[idx]
    area=int(mask.sum())
    assert area>0, f"Empty first-frame mask: ID {obj_id}"
    ys,xs=np.where(mask)
    bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    row=dict(object_id=int(obj_id),mask_pixels=area,mask_bbox=bbox,
             center_xy=[float(xs.mean()),float(ys.mean())])
    rows.append(row)
    Image.fromarray(mask.astype(np.uint8)*255).save(out/f"mask_id_{obj_id:02d}.png")
    overlay[mask]=(base[mask]*.55+np.array(palette[ids.index(obj_id)])*.45).astype(np.uint8)
np.savez_compressed(out/"first_frame_masks.npz",object_ids=np.array(output_ids),masks=masks)
preview=Image.fromarray(overlay)
draw=ImageDraw.Draw(preview)
for o in objects:
    color=palette[ids.index(o["object_id"])]
    draw.rectangle(o["bbox"],outline=color,width=2)
    x,y=o["bbox"][:2]
    draw.rectangle([x,y-18,x+42,y],fill=color)
    draw.text((x+3,y-15),f'ID {o["object_id"]}',fill="black")
for region in a["unresolved_regions"]:
    draw.rectangle(region["bbox"],outline="white",width=1)
preview.save(out/"first_frame_review.png")
overlaps=[]
for i in range(len(masks)):
    for j in range(i+1,len(masks)):
        intersection=int((masks[i]&masks[j]).sum())
        union=int((masks[i]|masks[j]).sum())
        if intersection:
            overlaps.append(dict(ids=[int(output_ids[i]),int(output_ids[j])],
                intersection_pixels=intersection,iou=intersection/union))
report.update(status="INFERENCE_PASS_REVIEW_PENDING",objects=rows,pairwise_mask_overlap=overlaps,
    limitation="Draft prompts, not human ground truth. No temporal identity stability evaluation.",
    unresolved_regions=a["unresolved_regions"])
(ROOT/"reports/phase3_initialization.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(report,ensure_ascii=False,indent=2))
