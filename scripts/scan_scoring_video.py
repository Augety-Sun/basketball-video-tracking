"""Full-video ball detection and 2D rim-crossing proposals, never confirmed scores."""
import sys,json,time,traceback,math
from pathlib import Path
from collections import deque
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from PIL import Image,ImageDraw
from scipy.optimize import linear_sum_assignment
from torchvision.ops import nms
from basketball_tracking.ball_detector import ROOT,BallDetector
OUT=ROOT/"outputs/scoring_trial"
class BallTracks:
    def __init__(self,hoop):
        self.tracks={};self.next_id=1;self.events=[];self.hoop=hoop
        self.near_rim=[]
    def update(self,frame,detections):
        active=[t for t in self.tracks.values() if frame-t["last_frame"]<=6]
        assignment={}
        if active and detections:
            cost=np.full((len(active),len(detections)),1e6,dtype=np.float32)
            for i,t in enumerate(active):
                pts=t["points"];last=pts[-1]
                velocity=np.zeros(2)
                if len(pts)>1:
                    delta=pts[-1]["frame"]-pts[-2]["frame"]
                    velocity=(np.array(pts[-1]["center"])-np.array(pts[-2]["center"]))/delta
                predicted=np.array(last["center"])+velocity*(frame-last["frame"])
                gate=30*(frame-last["frame"])+15
                for j,d in enumerate(detections):
                    distance=float(np.linalg.norm(predicted-np.array(d["center"])))
                    if distance<=gate: cost[i,j]=distance+10*(1-d["score"])
            rows,cols=linear_sum_assignment(cost)
            assignment={int(c):active[int(r)] for r,c in zip(rows,cols) if cost[r,c]<1e5}
        for j,d in enumerate(detections):
            if j in assignment: t=assignment[j]
            else:
                t=dict(track_id=self.next_id,last_frame=frame,points=deque(maxlen=80),last_event_frame=-10000)
                self.tracks[self.next_id]=t;self.next_id+=1
            point=dict(frame=frame,center=d["center"],bbox=d["bbox"],score=d["score"])
            if t["points"]:
                prev=t["points"][-1]
                x,y=point["center"];px,py=prev["center"]
                rimx,rimy=self.hoop["center"]
                if abs(x-rimx)<55 and abs(y-rimy)<65:
                    self.near_rim.append(dict(frame_index=frame,track_id=t["track_id"],point=point))
                if py<=rimy-2 and y>=rimy+4 and frame-prev["frame"]<=6:
                    ratio=(rimy-py)/(y-py)
                    crossing_x=px+ratio*(x-px)
                    history=[p for p in t["points"] if frame-p["frame"]<=24]
                    high=any(p["center"][1]<=rimy-12 for p in history)
                    displacement=max([math.dist(p["center"],point["center"]) for p in history],default=0)
                    if 472<=crossing_x<=512 and high and displacement>15 and len(history)>=2 and frame-t["last_event_frame"]>20:
                        t["last_event_frame"]=frame
                        evidence=[dict(p) for p in history]+[point]
                        self.events.append(dict(event_id=f"basket_{len(self.events)+1:04d}",
                            frame_index=frame,timestamp_seconds=frame/20,ball_track_id=t["track_id"],
                            outcome="MADE_CANDIDATE_REQUIRES_REVIEW",crossing_x=crossing_x,
                            evidence=evidence,shooter_id=None,points=None,confirmed=False,
                            uncertainty=["2D front/back ambiguity","ball occlusion/detection gaps","shooter and release location unverified"],
                            status="PENDING_REVIEW"))
            t["points"].append(point);t["last_frame"]=frame
        for key in list(self.tracks):
            if frame-self.tracks[key]["last_frame"]>80: del self.tracks[key]
def save(path,obj):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)
def main():
    torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats()
    config=json.loads((ROOT/"annotations/scoring/court_config.json").read_text())
    model=BallDetector();tracker=BallTracks(config["active_hoop"])
    roi=config["detector_roi"];n=18156;start=time.perf_counter()
    total_raw=0;kept=0;nonempty=0
    all_events_path=OUT/"event_candidates.json"
    with (OUT/"ball_detections.jsonl").open("w") as log:
        for begin in range(0,n,6):
            indexes=list(range(begin,min(begin+6,n)))
            images=[];source=[]
            for f in indexes:
                image=Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB")
                source.append(image);images.extend([image,image.crop(roi)])
            results=model.detect(images,threshold=.12)
            for k,f in enumerate(indexes):
                detections=[]
                for view,r in enumerate(results[2*k:2*k+2]):
                    for d in r["detections"]:
                        xoff,yoff=(0,0) if view==0 else roi[:2]
                        box=[d["bbox"][i]+[xoff,yoff][i%2] for i in range(4)]
                        w=box[2]-box[0];h=box[3]-box[1]
                        total_raw+=1
                        if d["score"]<.25 or w<4 or h<4 or w>90 or h>90 or not(.35<w/max(h,1e-6)<3):
                            continue
                        detections.append(dict(bbox=box,score=d["score"],
                            center=[(box[0]+box[2])/2,(box[1]+box[3])/2],view="full" if view==0 else "hoop_roi"))
                if detections:
                    keep=nms(torch.tensor([d["bbox"] for d in detections]),
                        torch.tensor([d["score"] for d in detections]),.4).tolist()
                    detections=[detections[i] for i in keep]
                    nonempty+=1;kept+=len(detections)
                tracker.update(f,detections)
                log.write(json.dumps(dict(frame_index=f,timestamp_seconds=f/20,detections=detections))+"\n")
                if f%600==0:
                    preview=source[k].copy();draw=ImageDraw.Draw(preview)
                    draw.rectangle(config["active_hoop"]["rim_bbox"],outline="cyan",width=2)
                    for d in detections:
                        draw.rectangle(d["bbox"],outline="yellow",width=2)
                        draw.text((d["bbox"][0],max(0,d["bbox"][1]-12)),f'ball {d["score"]:.2f}',fill="yellow")
                    preview.save(OUT/f"ball_preview_{f:06d}.jpg",quality=90)
            if begin%600==0 or begin+6>=n:
                torch.cuda.synchronize()
                progress=dict(status="RUNNING",frames=min(begin+6,n),total_frames=n,
                    elapsed_seconds=time.perf_counter()-start,candidate_count=len(tracker.events),
                    detection_frames=nonempty)
                save(OUT/"progress.json",progress)
                save(all_events_path,dict(events=tracker.events,confirmed_event_count=0))
                print(json.dumps(progress),flush=True);log.flush()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    save(all_events_path,dict(events=tracker.events,confirmed_event_count=0,scope=config["scope"]))
    save(OUT/"near_rim_observations.json",tracker.near_rim)
    summary=dict(status="PASS_TRIAL_CANDIDATES_ONLY",source_frames=n,detector_images=n*2,
        model="official RT-DETR R50vd COCO",scope=config["scope"],raw_detections=total_raw,
        kept_detections=kept,frames_with_detection=nonempty,candidate_events=len(tracker.events),
        confirmed_goals=0,personal_points_unavailable=True,point_rule=config["scoring_rule"],
        elapsed_seconds=elapsed,source_frames_per_second=n/elapsed,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        note="No GT precision/recall. No event is automatically confirmed; no scoring for off-camera play.",
        constraints=["Three-point region/homography not calibrated; points remain null until review.",
        "This preliminary motion tracker is not player Phase6 Kalman/occlusion management.",
        "Box probability is not a calibrated goal probability."])
    save(ROOT/"reports/scoring_trial_scan.json",summary)
    save(OUT/"progress.json",dict(status="COMPLETE",frames=n,total_frames=n,candidate_count=len(tracker.events)))
    print(json.dumps(summary),flush=True)
if __name__=="__main__":
    try: main()
    except BaseException:
        save(OUT/"error.json",dict(status="FAILED",traceback=traceback.format_exc()))
        raise
