"""Multi-frame box prompts share global IDs; real SAM inference, provisional visual roster."""
import os
os.environ.setdefault("XFORMERS_DISABLED","1")
import json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
import torch
from sam2.build_sam import build_sam2_video_predictor,build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
root=Path(__file__).resolve().parents[1]
a=json.loads((root/"annotations/initialization_multiframe.json").read_text())
out=root/"outputs/phase3/multiframe"
out.mkdir(exist_ok=True)
ids=[o["object_id"] for o in a["objects"]]
assert len(ids)==len(set(ids)) and 6<=len(ids)<=10
prompts=[]
for o in a["objects"]:
    for obs in o["observations"]:
        x1,y1,x2,y2=obs["bbox"]
        assert 0<=x1<x2<=960 and 0<=y1<y2<=544
        prompts.append(dict(object_id=o["object_id"],**obs))
torch.set_num_threads(4)
cfg="configs/sam2.1/sam2.1_hiera_l.yaml"
checkpoint=str(root/"checkpoints/sam2.1_hiera_large.pt")
rows=[]
torch.cuda.reset_peak_memory_stats()
start=time.perf_counter()
with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
    predictor=SAM2ImagePredictor(build_sam2(cfg,checkpoint,device="cuda"))
    for frame_idx in sorted(set(p["frame_index"] for p in prompts)):
        image=Image.open(root/f"outputs/full_video/frames/{frame_idx:06d}.jpg").convert("RGB")
        predictor.set_image(np.array(image,copy=True))
        for p in [x for x in prompts if x["frame_index"]==frame_idx]:
            masks,scores,logits=predictor.predict(box=np.array(p["bbox"],dtype=np.float32),multimask_output=False)
            assert np.isfinite(logits).all() and masks[0].sum()>0
            Image.fromarray(masks[0].astype(np.uint8)*255).save(out/f"mask_f{frame_idx:06d}_id{p['object_id']:02d}.png")
            rows.append(dict(object_id=p["object_id"],frame_index=frame_idx,
                             pixels=int(masks[0].sum()),status="PASS"))
    del predictor
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # Continuous prefix for actual Video Predictor multi-frame prompting.
    # Full-video scope is unchanged; this small state only validates Phase3 API.
    prefix=out/"prompt_validation_prefix"
    prefix.mkdir(exist_ok=True)
    for idx in range(61):
        link=prefix/f"{idx:06d}.jpg"
        if not link.exists(): link.symlink_to(root/f"outputs/full_video/frames/{idx:06d}.jpg")
    video=build_sam2_video_predictor(cfg,checkpoint,device="cuda")
    state=video.init_state(str(prefix),offload_video_to_cpu=True,offload_state_to_cpu=True)
    checks=[]
    for p in sorted([p for p in prompts if p["frame_index"]<=60],
                    key=lambda p:(p["frame_index"],p["object_id"])):
        frame_idx,object_ids,logits=video.add_new_points_or_box(state,frame_idx=p["frame_index"],
            obj_id=p["object_id"],box=np.array(p["bbox"],dtype=np.float32))
        pos=object_ids.index(p["object_id"])
        assert torch.isfinite(logits[pos]).all()
        area=int((logits[pos]>0).sum().item())
        initial_area=area
        method="box"
        if area==0:
            # Explicit re-prompt using the real SAM Image Predictor mask generated above.
            mask_path=out/f"mask_f{p['frame_index']:06d}_id{p['object_id']:02d}.png"
            prompt_mask=np.array(Image.open(mask_path),copy=True)>0
            frame_idx,object_ids,logits=video.add_new_mask(state,frame_idx=p["frame_index"],
                obj_id=p["object_id"],mask=prompt_mask)
            pos=object_ids.index(p["object_id"])
            area=int((logits[pos]>0).sum().item())
            assert torch.isfinite(logits[pos]).all() and area>0
            method="SAM_image_mask_reprompt_after_empty_video_box"
        print("VIDEO_PROMPT",p["frame_index"],p["object_id"],"area",area,"method",method,flush=True)
        checks.append(dict(frame_index=frame_idx,object_id=p["object_id"],mask_pixels=area,initial_box_mask_pixels=initial_area,method=method,
                           status="PASS" if area else "EMPTY_MASK_REQUIRES_REPROMPT"))
    assert list(state["obj_ids"])==ids
torch.cuda.synchronize()
# Raw per-identity observation cards, including context-free crop comparisons for auditing.
canvas=Image.new("RGB",(960,len(ids)*190),"#202020")
draw=ImageDraw.Draw(canvas)
for y,obj in enumerate(a["objects"]):
    draw.text((8,y*190+5),f'GLOBAL ID {obj["object_id"]}',fill="white")
    for x,obs in enumerate(obj["observations"]):
        image=Image.open(root/f'outputs/full_video/frames/{obs["frame_index"]:06d}.jpg').convert("RGB")
        crop=image.crop(obs["bbox"])
        crop=ImageOps.contain(crop,(170,155))
        px=150+x*240
        canvas.paste(crop,(px,y*190+25))
        draw.text((px,y*190+5),f't={obs["frame_index"]/20:.2f}s  f={obs["frame_index"]}',fill="white")
canvas.save(out/"identity_observation_cards.jpg",quality=95)
report=dict(status="INFERENCE_PASS_PROVISIONAL_MULTIFRAME_ROSTER",global_ids=ids,unique_roster_size=len(ids),
    total_box_observations=len(prompts),mask_checks=rows,video_prompt_checks=checks,
    video_state_object_ids=list(state["obj_ids"]),elapsed_seconds=time.perf_counter()-start,
    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
    limitation="Assistant visual multi-frame roster, no human GT, no DINO or temporal identity evaluation; continuous 61-frame prefix is API validation only, full original video remains production input.")
(root/"reports/phase3_multiframe.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2),flush=True)
