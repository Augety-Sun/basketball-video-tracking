from pathlib import Path
from fractions import Fraction
import av,json
from PIL import ImageDraw
R=Path(__file__).resolve().parents[1];out=R/"outputs/leadership_preview"
groups={"scoring_highlights_DRAFT":[1,5,6,7,9],"all_shot_candidates_REVIEW":list(range(1,10))}
manifest=[]
for name,events in groups.items():
 p=out/f"{name}.mp4";count=0
 with av.open(str(p),"w",options={"movflags":"faststart"}) as dst:
  s=dst.add_stream("libx264",rate=20);s.width=960;s.height=544;s.pix_fmt="yuv420p"
  s.options={"crf":"21","preset":"veryfast","bf":"0"}
  s.codec_context.thread_count=4
  for event in events:
   source=R/f"outputs/scoring_trial/clips/basket_{event:04d}_REVIEW.mp4"
   with av.open(str(source)) as src:
    for frame in src.decode(video=0):
     image=frame.to_image()
     draw=ImageDraw.Draw(image)
     draw.rectangle([0,522,960,544],fill="black")
     draw.text((5,528),"TRIAL PREVIEW | visual review only | not verified personal scores | no audio",fill="yellow")
     f=av.VideoFrame.from_image(image);f.pts=count;f.time_base=Fraction(1,20)
     for packet in s.encode(f):dst.mux(packet)
     count+=1
  for packet in s.encode():dst.mux(packet)
 check=0
 with av.open(str(p)) as src:
  for f in src.decode(video=0):
   assert f.pts*f.time_base==Fraction(check,20);check+=1
 assert check==count==len(events)*141
 manifest.append(dict(file=p.name,events=events,frames=count,seconds=count/20,status="DECODE_PTS_VERIFIED",audio=False))
 print(name,count,flush=True)
(out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
