import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];out=R/"outputs/phase5"
r=json.loads((R/"reports/phase5_results.json").read_text())
with np.load(out/"candidate_features.npz") as f:
 assert f["features"].shape==(4454,1024)
 assert np.isfinite(f["features"]).all()
 assert np.allclose(np.linalg.norm(f["features"],axis=1),1,atol=1e-4)
 assert len(f["frame_indices"])==len(f["source_object_ids"])==4454
with np.load(out/"gallery.npz") as f:
 assert sorted(set(f["anchor_ids"].tolist()))==list(range(1,10))
 assert len(f["history_features"])==0
rows=0;accepted=0;proposals=0
with (out/"associations.jsonl").open() as f:
 for line in f:
  frame=json.loads(line);assert frame["frame_index"]==rows*10
  ids=[x["assigned_id"] for x in frame["candidates"] if x["assigned_id"] is not None]
  assert len(ids)==len(set(ids))
  if frame["no_candidate"]: assert not frame["candidates"]
  for x in frame["candidates"]:
   accepted+=1
   if x["assigned_id"] is not None: proposals+=1
  rows+=1
assert rows==1816 and accepted==4454 and proposals==871
assert not r["history_updates_enabled"]
v=dict(status="PASS",feature_rows=4454,dimensions=1024,sampled_frames=rows,
       finite_unit_vectors=True,unique_identity_assignments_per_sample=True,
       automatic_gallery_updates_disabled=True,not_identity_accuracy_evaluation=True)
(R/"reports/phase5_validation.json").write_text(json.dumps(v,indent=2)+"\n")
print(json.dumps(v))
