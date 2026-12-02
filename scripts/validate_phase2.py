"""Validate full extracted dataset and real-frame MP4/AVI/MOV compatibility fixtures."""
import csv,json,sys
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from basketball_tracking.video_io import read_info,iter_frames
out=ROOT/"outputs/full_video"
info=json.loads((out/"video_info.json").read_text())
assert info["status"]=="PASS"
first_png=np.asarray(Image.open(out/"first_frame.png"))
source_frames=[]
for idx,frame,row in iter_frames(ROOT/"1129视频.mp4"):
    source_frames.append(frame.to_image())
    if idx==4: break
assert np.array_equal(first_png,np.asarray(source_frames[0])), "First frame PNG mismatch"
count=0
previous=None
with (out/"frames.csv").open() as f:
    for row in csv.DictReader(f):
        idx=int(row["frame_index"])
        assert idx==count
        timestamp=Fraction(int(row["timestamp_numerator"]),int(row["timestamp_denominator"]))
        assert timestamp==Fraction(idx,20), "Actual source video expected to be 20 FPS CFR"
        if previous is not None: assert timestamp>previous
        previous=timestamp
        image_path=out/row["frame_file"]
        with Image.open(image_path) as image:
            assert image.size==(960,544)
            image.verify()
        count+=1
assert count==info["decoded_frames"]==18156
assert len(list((out/"frames").glob("*.jpg")))==count

fixtures=ROOT/"outputs/phase2_format_checks"
fixtures.mkdir(exist_ok=True)
checks={}
for extension in ["mp4","avi","mov"]:
    path=fixtures/f"real_source_first_5_frames.{extension}"
    with av.open(str(path),"w") as container:
        stream=container.add_stream("mpeg4",rate=20)
        stream.width=960
        stream.height=544
        stream.pix_fmt="yuv420p"
        for idx,image in enumerate(source_frames):
            frame=av.VideoFrame.from_image(image)
            frame.pts=idx
            frame.time_base=Fraction(1,20)
            for packet in stream.encode(frame): container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    metadata=read_info(path)
    decoded=list(iter_frames(path))
    assert len(decoded)==5
    timestamps=[row["timestamp_seconds"] for _,_,row in decoded]
    assert timestamps==[0,.05,.1,.15,.2]
    checks[extension]=dict(status="PASS",frames=len(decoded),timestamps=timestamps,codec=metadata["codec"])
report=dict(status="PASS",full_source_frames=count,all_exported_jpegs_verified=True,
    first_png_matches_source_decode=True,original_frame_rate_retained=True,
    format_checks=checks,fixture_note="5 actual source frames re-encoded only for format compatibility checks; production processing uses full original video")
(ROOT/"reports/phase2_validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
