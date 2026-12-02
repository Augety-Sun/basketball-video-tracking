import json
from pathlib import Path
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];out=R/"outputs/scoring_trial/review"
out.mkdir(exist_ok=True)
events=json.loads((R/"outputs/scoring_trial/event_candidates.json").read_text())["events"]
for e in events:
 f=e["frame_index"]
 offsets=[-16,-12,-8,-4,0,2,4,6,8,12,16,20]
 grid=Image.new("RGB",(4*360,3*290),"#222222")
 for i,offset in enumerate(offsets):
  idx=f+offset
  im=Image.open(R/f"outputs/full_video/frames/{idx:06d}.jpg").crop((440,155,550,255)).resize((330,250))
  x=i%4*360;y=i//4*290
  grid.paste(im,(x,y+25))
  ImageDraw.Draw(grid).text((x+4,y+5),f'{e["event_id"]} f{idx} t={idx/20:.2f}',fill="white")
 grid.save(out/f'{e["event_id"]}_rim.jpg',quality=94)
 grid=Image.new("RGB",(1920,3*385),"#222222")
 for i,offset in enumerate([-60,-40,-30,-24,-16,0]):
  idx=f+offset
  im=Image.open(R/f"outputs/full_video/frames/{idx:06d}.jpg");im.thumbnail((960,360))
  x=i%2*960;y=i//2*385
  grid.paste(im,(x,y+25))
  ImageDraw.Draw(grid).text((x+4,y+5),f'{e["event_id"]} f{idx} t={idx/20:.2f}',fill="white")
 grid.save(out/f'{e["event_id"]}_context.jpg',quality=92)
print([(e["event_id"],e["frame_index"],e["timestamp_seconds"]) for e in events])
