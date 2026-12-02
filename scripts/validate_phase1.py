"""Real pretrained inference smoke checks; not a basketball tracking benchmark."""
import os
os.environ.setdefault("XFORMERS_DISABLED", "1")
import gc, json, time, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "outputs/phase1"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(0)
assert torch.cuda.is_available()
assert "A800" in torch.cuda.get_device_name(0)
report = dict(scope="Pretrained model deployment smoke test, not tracking evaluation",
              device=torch.cuda.get_device_name(0), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
              torch=torch.__version__, cuda=torch.version.cuda, precision="BF16 autocast; FP32 parameters",
              sample="official SAM2 notebooks/images/truck.jpg", models={})
image = Image.open(ROOT / "assets/phase1/truck.jpg").convert("RGB")
array = np.asarray(image)
box = np.array([425, 600, 700, 875], dtype=np.float32)
assert box[2] <= image.width and box[3] <= image.height

def start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()

def elapsed(t):
    torch.cuda.synchronize()
    return time.perf_counter()-t

def memory():
    return dict(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                allocated_mib=torch.cuda.memory_allocated()/2**20,
                nvidia_smi_processes=subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
                    text=True).strip())

def save():
    (ROOT/"reports/phase1_inference.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)

cfg="configs/sam2.1/sam2.1_hiera_l.yaml"
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    t=start()
    model=build_sam2(cfg, str(ROOT/"checkpoints/sam2.1_hiera_large.pt"), device="cuda")
    predictor=SAM2ImagePredictor(model)
    load=elapsed(t)
    t=start()
    predictor.set_image(array)
    masks,scores,logits=predictor.predict(box=box, multimask_output=False)
    cold=elapsed(t)
    assert masks.shape == (1,image.height,image.width)
    assert np.isfinite(scores).all() and np.isfinite(logits).all()
    assert masks[0].sum() > 0 and masks[0].sum() < image.width*image.height
    timings=[]
    for _ in range(3):
        t=start()
        predictor.set_image(array)
        predictor.predict(box=box,multimask_output=False)
        timings.append(elapsed(t))
    mask=masks[0].astype(bool)
    Image.fromarray(mask.astype(np.uint8)*255).save(OUT/"sam2_mask.png")
    overlay=np.asarray(image).copy()
    overlay[mask]=(overlay[mask]*0.55+np.array([255,70,30])*0.45).astype(np.uint8)
    preview=Image.fromarray(overlay)
    ImageDraw.Draw(preview).rectangle(box.tolist(),outline="yellow",width=4)
    preview.save(OUT/"sam2_overlay.jpg")
    report["models"]["sam2_image"]=dict(load_seconds=load,cold_inference_seconds=cold,
        warm_inference_seconds=timings, mask_pixels=int(mask.sum()),predicted_iou=float(scores[0]),
        predicted_iou_is_not_ground_truth_metric=True, memory=memory(),status="PASS")
    save()
    del predictor,model
    gc.collect()
    torch.cuda.empty_cache()

    # One real photo as one frame: verifies the video API, not temporal tracking.
    frames=OUT/"single_frame"
    frames.mkdir(exist_ok=True)
    image.save(frames/"00000.jpg")
    t=start()
    video=build_sam2_video_predictor(cfg,str(ROOT/"checkpoints/sam2.1_hiera_large.pt"),device="cuda")
    load=elapsed(t)
    t=start()
    state=video.init_state(str(frames),offload_video_to_cpu=True,offload_state_to_cpu=True)
    _, ids, masks=video.add_new_points_or_box(state,frame_idx=0,obj_id=1,box=box)
    records=[]
    for frame_idx, ids, mask_logits in video.propagate_in_video(state):
        assert torch.isfinite(mask_logits).all()
        area=int((mask_logits[0]>0).sum().item())
        assert area>0
        records.append(dict(frame_idx=frame_idx, object_ids=list(ids),mask_pixels=area))
    duration=elapsed(t)
    assert len(records)==1 and records[0]["object_ids"]==[1]
    report["models"]["sam2_video_api"]=dict(load_seconds=load,
        single_frame_init_prompt_propagation_seconds=duration, frames=records,memory=memory(),
        status="PASS",limitation="Single photo only; no temporal tracking or ID stability claim")
    save()
    del video,state,masks,mask_logits
    gc.collect()
    torch.cuda.empty_cache()

    t=start()
    dino=torch.hub.load(str(ROOT/"third_party/dinov2"),"dinov2_vitl14",
                        source="local",pretrained=False)
    state_dict=torch.load(ROOT/"checkpoints/dinov2_vitl14_pretrain.pth",map_location="cpu",weights_only=True)
    dino.load_state_dict(state_dict,strict=True)
    del state_dict
    dino=dino.eval().cuda()
    load=elapsed(t)
    preprocess=transforms.Compose([transforms.Resize(518,interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(518),transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225))])
    x=preprocess(image).unsqueeze(0).cuda()
    t=start()
    feature=dino(x)
    cold=elapsed(t)
    assert feature.shape==(1,1024) and torch.isfinite(feature).all()
    assert feature.float().norm().item()>0
    timings=[]
    for _ in range(3):
        t=start()
        feature=dino(x)
        timings.append(elapsed(t))
    feature=torch.nn.functional.normalize(feature.float(),dim=-1)
    np.save(OUT/"dinov2_feature.npy",feature.cpu().numpy())
    report["models"]["dinov2_vitl14"]=dict(load_seconds=load,cold_inference_seconds=cold,
        warm_inference_seconds=timings, feature_shape=list(feature.shape),
        normalized_norm=feature.norm().item(),memory=memory(),status="PASS")
    save()

from sam2 import _C
binary=torch.zeros((1,1,32,32),device="cuda",dtype=torch.uint8)
binary[:,:,2:8,2:8]=1
labels,areas=_C.get_connected_componnets(binary)
assert areas[0,0,3,3].item()==36
report["sam2_cuda_extension"]="PASS: real connected-components kernel, area=36"
report["status"]="PASS"
save()
