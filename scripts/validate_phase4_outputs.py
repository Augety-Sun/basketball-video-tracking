"""Verify complete E0 artifacts against the original frame/PTS timeline."""
import json,csv,time
from pathlib import Path
import av,numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"outputs/phase4/E0"
summary=json.loads((out/"summary.json").read_text())
assert summary["status"]=="PASS"
n=summary["frames"]
tracks=json.loads((out/"tracks.json").read_text())
assert len(tracks["frames"])==n==18156
assert len(list((out/"masks").glob("*.npz")))==n
for idx,row in enumerate(tracks["frames"]):
    assert row["frame_index"]==idx and row["timestamp_seconds"]==idx/20
    assert [o["object_id"] for o in row["objects"]]==summary["object_ids"]
    with np.load(out/row["mask_file"]) as data:
        assert tuple(data["shape"])==(9,544,960)
        assert data["object_ids"].tolist()==summary["object_ids"]
        masks=np.unpackbits(data["masks_packed"],axis=-1,count=960)
        for j,obj in enumerate(row["objects"]):
            assert int(masks[j].sum())==obj["mask_area"]
            assert bool(obj["mask_area"])==obj["mask_present"]
with (out/"trajectory.csv").open() as f:
    rows=0
    for row in csv.DictReader(f):
        idx=rows//9
        assert int(row["frame_index"])==idx
        assert int(row["object_id"])==summary["object_ids"][rows%9]
        assert float(row["timestamp_seconds"])==idx/20
        rows+=1
assert rows==n*9
decoded=0
with av.open(str(out/"tracked_video.mp4")) as video:
    stream=video.streams.video[0]
    assert (stream.width,stream.height)==(960,544)
    for frame in video.decode(stream):
        assert frame.pts is not None and float(frame.pts*frame.time_base)==decoded/20
        decoded+=1
assert decoded==n
r=dict(status="PASS",decoded_output_frames=decoded,all_masks_verified=True,
    all_tracks_verified=True,trajectory_rows=rows,output_pts_match_source=True,
    note="File/PTS consistency verification; not tracking accuracy evaluation.")
(ROOT/"reports/phase4_output_validation.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=2))
