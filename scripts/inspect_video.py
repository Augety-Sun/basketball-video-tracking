"""Decode the supplied real video and sample frames by presentation timestamps."""
import av, json
from fractions import Fraction
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
root=Path(__file__).resolve().parents[1]
path=root/"1129视频.mp4"
out=root/"outputs/video_inspection"
with av.open(str(path)) as container:
    stream=container.streams.video[0]
    info=dict(path=str(path),file_bytes=path.stat().st_size,codec=stream.codec_context.name,
        width=stream.width,height=stream.height,average_rate=str(stream.average_rate),
        time_base=str(stream.time_base),stream_frames=stream.frames,
        duration_seconds=float(stream.duration*stream.time_base) if stream.duration else None,
        container_duration_seconds=container.duration/av.time_base if container.duration else None,
        metadata=dict(stream.metadata),samples=[])
    duration=info["duration_seconds"] or info["container_duration_seconds"] or 60
    targets=[duration*x for x in [0,.15,.30,.45,.60,.75,.90,.98]]
    count=0
    previous=None
    nonmonotonic=0
    first=None
    last=None
    sample_idx=0
    for frame in container.decode(stream):
        count+=1
        if frame.pts is None:
            raise ValueError("Frame missing PTS")
        t=float(frame.pts*stream.time_base)
        if first is None: first=t
        relative=t-first
        if previous is not None and t<=previous: nonmonotonic+=1
        previous=t
        last=t
        if sample_idx<len(targets) and relative>=targets[sample_idx]:
            image=frame.to_image()
            image.thumbnail((960,540))
            filename=f"frame_{count-1:06d}_{relative:.3f}s.jpg"
            image.save(out/filename,quality=90)
            info["samples"].append(dict(frame_index=count-1,pts=frame.pts,seconds=relative,file=filename))
            sample_idx+=1
    info.update(decoded_frames=count,first_pts_seconds=first,last_pts_seconds=last,nonmonotonic_pts=nonmonotonic,
                decode_status="PASS")
    (out/"video_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
thumbs=[]
for sample in info["samples"]:
    im=Image.open(out/sample["file"]).convert("RGB")
    im=ImageOps.contain(im,(640,360))
    tile=Image.new("RGB",(640,392),"#151515")
    tile.paste(im,((640-im.width)//2,0))
    ImageDraw.Draw(tile).text((10,370),f'frame {sample["frame_index"]} | t={sample["seconds"]:.3f}s',fill="white")
    thumbs.append(tile)
grid=Image.new("RGB",(1280,392*((len(thumbs)+1)//2)),"#151515")
for idx,im in enumerate(thumbs): grid.paste(im,((idx%2)*640,(idx//2)*392))
grid.save(out/"contact_sheet.jpg",quality=90)
print(json.dumps(info,ensure_ascii=False,indent=2))
