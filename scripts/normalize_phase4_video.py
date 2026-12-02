"""Lossless remux to normalize encoder B-frame muxing offset; masks/frames unchanged."""
import av,json,time
from pathlib import Path
from fractions import Fraction
root=Path(__file__).resolve().parents[1]
p=root/"outputs/phase4/E0/tracked_video.mp4"
start=time.perf_counter()
with av.open(str(p)) as source:
    stream=source.streams.video[0]
    first=next(source.decode(stream))
    origin=first.pts*first.time_base
if origin:
    temp=p.with_name("tracked_video.normalized.mp4")
    count=0
    with av.open(str(p)) as source, av.open(str(temp),"w",options={"movflags":"faststart","avoid_negative_ts":"disabled"}) as dest:
        original=source.streams.video[0]
        if hasattr(dest,"add_stream_from_template"): target=dest.add_stream_from_template(original)
        else: target=dest.add_stream(template=original)
        for packet in source.demux(original):
            if packet.dts is None: continue
            delta=origin/packet.time_base
            assert delta.denominator==1
            packet.pts-=int(delta)
            packet.dts-=int(delta)
            packet.stream=target
            dest.mux(packet)
            count+=1
    with av.open(str(temp)) as c:
        first=next(c.decode(video=0))
        assert first.pts*first.time_base==0
    backup=p.with_name("tracked_video.before_pts_normalization.mp4")
    if backup.exists(): raise FileExistsError(backup)
    p.rename(backup)
    temp.rename(p)
else: count=None
r=dict(status="PASS",initial_pts_offset_seconds=float(origin),packet_count=count,
       elapsed_seconds=time.perf_counter()-start,operation="codec-copy remux; no neural inference or pixel re-encoding",
       final_validation="Full decoded-frame PTS validation is executed separately")
if origin or not (root/"reports/phase4_video_normalization.json").exists():
    (root/"reports/phase4_video_normalization.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=2))
