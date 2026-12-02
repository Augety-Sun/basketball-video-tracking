import sys,time,json,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from basketball_tracking.ball_detector import ROOT,BallDetector
import torch
from PIL import Image,ImageDraw
torch.set_num_threads(4)
torch.cuda.reset_peak_memory_stats()
start=time.perf_counter()
detector=BallDetector()
torch.cuda.synchronize()
load=time.perf_counter()-start
roi=[330,40,560,280]
frames=[0,10,20,30,60,600,1200,5400]
records=[]
out=ROOT/"outputs/scoring_trial"
for f in frames:
    image=Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB")
    t=time.perf_counter()
    results=detector.detect([image,image.crop(roi)])
    torch.cuda.synchronize()
    latency=time.perf_counter()-t
    preview=image.copy()
    draw=ImageDraw.Draw(preview)
    draw.rectangle(roi,outline="cyan",width=2)
    for view,r in zip(["full","hoop_roi"],results):
        offset=[0,0] if view=="full" else roi[:2]
        for d in r["detections"]:
            b=[d["bbox"][i]+offset[i%2] for i in range(4)]
            draw.rectangle(b,outline="red" if view=="full" else "yellow",width=2)
            draw.text((b[0],max(0,b[1]-12)),f'{view}:{d["score"]:.2f}',fill="yellow")
    preview.save(out/f"detector_smoke_{f:06d}.jpg",quality=94)
    records.append(dict(frame_index=f,views=dict(zip(["full","hoop_roi"],results)),seconds=latency))
p=ROOT/"checkpoints/rtdetr/rtdetr_r50vd_6x_coco_from_paddle.pth"
report=dict(status="PASS",model="official RT-DETR R50vd COCO",repo_commit=subprocess.check_output(
 ["git","-C",str(ROOT/"third_party/rtdetr"),"rev-parse","HEAD"],text=True).strip(),
 weight_source="https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth",
 weight_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),load_seconds=load,device=torch.cuda.get_device_name(0),
 peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,records=records,
 note="Detection smoke test only; no scoring accuracy claim.")
(ROOT/"reports/scoring_detector_smoke.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
