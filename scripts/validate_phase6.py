import sys,json,csv
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from basketball_tracking.occlusion import STATES,validate_reprompts
R=Path(__file__).resolve().parents[1];out=R/"outputs/phase6"
count=0;states=Counter();selected={}
times=[0,30,60,600,1200,5400,10200,15000,18000]
with (out/"tracks.jsonl").open() as f:
 for line in f:
  row=json.loads(line);assert row["frame_index"]==count
  assert [o["object_id"] for o in row["objects"]]==list(range(1,10))
  assigned=[]
  for o in row["objects"]:
   assert o["state"] in STATES
   states[o["state"]]+=1
   if o["observed"]:
    assert o["bbox"] is not None and o["center_xy"] is not None and o["source_object_id"] is not None
    assert o["state"] in ["TRACKED","REASSOCIATED"]
    assigned.append(o["source_object_id"])
   else:
    assert o["bbox"] is None and o["center_xy"] is None and o["source_object_id"] is None
   if o["predicted_center_xy"] is not None:assert np.isfinite(o["predicted_center_xy"]).all()
  assert len(assigned)==len(set(assigned))
  if count in times:selected[count]=row
  count+=1
assert count==18156
with (out/"trajectory.csv").open() as f:
 assert sum(1 for _ in csv.DictReader(f))==163404
requests=json.loads((out/"reprompt_requests.json").read_text())
assert all(x["status"]=="OPEN_NOT_AUTOMATICALLY_REPROMPTED" for x in requests)
prompts=json.loads((R/"annotations/phase6/reprompts.json").read_text())["prompts"]
validate_reprompts(prompts,list(range(1,10)),18156,960,544)
# Exercise prompt rejection with actual annotated source box whose review status is absent.
a=json.loads((R/"outputs/phase4/E0/initialization_used.json").read_text())
obs=a["objects"][0]["observations"][0]
try:validate_reprompts([dict(frame_index=obs["frame_index"],object_id=1,bbox=obs["bbox"])],list(range(1,10)),18156,960,544)
except ValueError:pass
else:raise AssertionError("Unreviewed reprompt accepted")
grid=Image.new("RGB",(1920,3*390),"#181818")
colors={"TRACKED":"lime","REASSOCIATED":"cyan","UNCERTAIN":"orange","OCCLUDED":"yellow","LOST":"gray"}
for i,f in enumerate(times):
 im=Image.open(R/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB")
 draw=ImageDraw.Draw(im)
 row=selected[f]
 for o in row["objects"]:
  if o["observed"]:
   draw.rectangle(o["bbox"],outline=colors[o["state"]],width=2)
   x,y=o["bbox"][:2];draw.text((x,max(0,y-12)),f'ID{o["object_id"]}',fill=colors[o["state"]])
 # Predictions intentionally not drawn as detections.
 draw.rectangle([0,0,960,42],fill="black")
 draw.text((4,4),f'Phase6 real-candidate replay | {f/20:.2f}s | no new SAM inference',fill="white")
 draw.text((4,23)," ".join(f'{o["object_id"]}:{o["state"][:3]}' for o in row["objects"]),fill="white")
 im=im.resize((640,363))
 x=i%3*640;y=i//3*390
 grid.paste(im,(x,y))
 ImageDraw.Draw(grid).text((x+5,y+368),f'frame {f}: only accepted observations boxed',fill="white")
grid.save(out/"review_sheet.jpg",quality=94)
v=dict(status="PASS",frames=count,object_records=163404,unique_candidate_ownership=True,
 missing_observations_have_no_box=True,predictions_not_observations=True,
 unknown_identities_not_deleted=True,reprompt_requires_review=True,state_counts=dict(states),
 evaluation_accuracy="NOT_MEASURED_NO_HUMAN_GT")
(R/"reports/phase6_validation.json").write_text(json.dumps(v,indent=2)+"\n")
print(json.dumps(v,indent=2))
