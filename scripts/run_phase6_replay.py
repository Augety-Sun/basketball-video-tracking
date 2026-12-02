import sys,json,time,csv
import numpy as np
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from basketball_tracking.occlusion import IdentityManager
R=Path(__file__).resolve().parents[1];out=R/"outputs/phase6"
source=json.loads((R/"outputs/phase4/E0/tracks.json").read_text())
appearance={}
for line in (R/"outputs/phase5/associations.jsonl").read_text().splitlines():
 row=json.loads(line);appearance[row["frame_index"]]={x["source_object_id"]:x for x in row["candidates"]}
a=json.loads((R/"outputs/phase4/E0/initialization_used.json").read_text())
prompts={}
for obj in a["objects"]:
 for obs in obj["observations"]:prompts.setdefault(obs["frame_index"],[]).append(obj["object_id"])
manager=IdentityManager(list(range(1,10)))
start=time.perf_counter();counts=Counter();reasons=Counter();conflicts=0;observed=0;reassociated=0
requests={}
with (out/"tracks.jsonl").open("w") as f,(out/"trajectory.csv").open("w",newline="") as c:
 writer=csv.DictWriter(c,fieldnames=["frame_index","timestamp_seconds","object_id","state","observed","source_object_id","center_x","center_y"])
 writer.writeheader()
 for frame in source["frames"]:
  idx=frame["frame_index"]
  with np.load(R/"outputs/phase4/E0"/frame["mask_file"]) as z:
   packed=z["masks_packed"]
   raw_ids=z["object_ids"].tolist()
  conflict_ids=set()
  nonempty=[o for o in frame["objects"] if o["mask_present"]]
  for j,left in enumerate(nonempty):
   for right in nonempty[j+1:]:
    aa=left["bbox"];bb=right["bbox"]
    if min(aa[2],bb[2])<=max(aa[0],bb[0]) or min(aa[3],bb[3])<=max(aa[1],bb[1]):continue
    a_mask=packed[raw_ids.index(left["object_id"])]
    b_mask=packed[raw_ids.index(right["object_id"])]
    intersection=int(np.unpackbits(np.bitwise_and(a_mask,b_mask)).sum())
    if intersection/min(left["mask_area"],right["mask_area"])>.5:
     conflict_ids.update([left["object_id"],right["object_id"]])
  rows,overlap=manager.step(idx,frame["objects"],appearance.get(idx,{}),prompts.get(idx,[]),mask_conflicts=conflict_ids)
  conflicts+=bool(overlap)
  for row in rows:
   counts[row["state"]]+=1;reasons.update([row["reason"]] if row["reason"] else [])
   observed+=row["observed"];reassociated+=row["state"]=="REASSOCIATED"
   center=row["center_xy"] or [None,None]
   writer.writerow(dict(frame_index=idx,timestamp_seconds=frame["timestamp_seconds"],
       **{k:row[k] for k in ["object_id","state","observed","source_object_id"]},center_x=center[0],center_y=center[1]))
   if row["last_observed_frame"] is not None and idx-row["last_observed_frame"]>=40 and row["state"] in ["LOST","UNCERTAIN"] and row["object_id"] not in requests:
    requests[row["object_id"]]=dict(object_id=row["object_id"],first_requested_frame=idx,
       reason="no_verified_candidate_after_gap",required_input="source frame_index plus reviewed bbox or mask; same global ID",
       status="OPEN_NOT_AUTOMATICALLY_REPROMPTED")
  f.write(json.dumps(dict(frame_index=idx,timestamp_seconds=frame["timestamp_seconds"],objects=rows,
      conflict_source_ids=overlap,mask_reference=frame["mask_file"],mask_reference_root="outputs/phase4/E0",
      unknowns_not_synthesized=True))+"\n")
  if (idx+1)%3000==0: print("REPLAY_FRAMES",idx+1,flush=True)
(out/"transitions.json").write_text(json.dumps(manager.transitions,indent=2)+"\n")
(out/"reprompt_requests.json").write_text(json.dumps(list(requests.values()),indent=2)+"\n")
r=dict(status="PASS_IMPLEMENTATION_REPLAY",frames=len(source["frames"]),identities_retained=list(manager.ids),
 object_frame_records=sum(counts.values()),states=dict(counts),reasons=dict(reasons),
 observed_records=observed,reassociation_events=reassociated,
 overlap_conflict_frames=conflicts,reprompt_request_count=len(requests),
 elapsed_seconds=time.perf_counter()-start,
 mode="full-video replay of real E0 masks and Phase5 sampled features; not new SAM propagation or full E3 benchmark",
 parameters=dict(mahalanobis_gate=13.82,reassociation_similarity=.88,margin=.07,
 motion_continuity_requires_fresh_appearance=False,reassociation_min_fresh_samples=2,prediction_horizon_seconds=2),
 caveats=["All thresholds heuristic, not GT calibrated.",
 "OCCLUDED denotes missing mask hypothesis, not confirmed physical occlusion.",
 "Conservative suppression can lower recall; no GT accuracy improvement claim.",
 "LOST identities retained permanently, long-gap recovery needs explicit reprompt.",
 "Independent mask intersection over smaller area >0.5 flags possible duplicate; no GT calibration.",
 "No new candidate detection, no predicted masks, no automatic scoring based on replay states."])
(R/"reports/phase6_results.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=2))
