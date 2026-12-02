import sys,json,csv,time
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import av
from PIL import Image,ImageDraw
from basketball_tracking.scoring import aggregate,highlight_intervals
R=Path(__file__).resolve().parents[1];out=R/"outputs/scoring_trial";clips=out/"clips"
clips.mkdir(exist_ok=True)
events=json.loads((out/"event_candidates.json").read_text())["events"]
reviews=json.loads((R/"annotations/scoring/assistant_review.json").read_text())["events"]
lookup={r["event_id"]:r for r in reviews}
config=json.loads((R/"annotations/scoring/court_config.json").read_text())
decisions=json.loads((R/"annotations/scoring/human_decisions.json").read_text())["decisions"]
summary=aggregate(events,decisions,list(range(1,10)),config["scoring_rule"])
(out/"personal_scores.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
plans={str(i):highlight_intervals(summary["accepted_events"],i,907.8) for i in range(1,10)}
(out/"personal_highlight_plan.json").write_text(json.dumps(plans,indent=2)+"\n")
manifest=[]
for e in events:
 review=lookup[e["event_id"]]
 start=max(0,e["frame_index"]-80);end=min(18156,e["frame_index"]+61)
 p=clips/f'{e["event_id"]}_REVIEW.mp4'
 with av.open(str(p),"w",options={"movflags":"faststart"}) as c:
  s=c.add_stream("libx264",rate=20);s.width=960;s.height=544;s.pix_fmt="yuv420p"
  s.options={"crf":"22","preset":"veryfast","bf":"0"};s.codec_context.thread_count=4
  for idx in range(start,end):
   image=Image.open(R/f"outputs/full_video/frames/{idx:06d}.jpg").convert("RGB")
   draw=ImageDraw.Draw(image)
   draw.rectangle([0,0,960,22],fill="black")
   draw.text((5,5),f'{e["event_id"]} | REVIEW ONLY | {review["visual_outcome"]} | source {idx/20:.2f}s',fill="white")
   frame=av.VideoFrame.from_image(image);frame.pts=idx-start;frame.time_base=Fraction(1,20)
   for packet in s.encode(frame):c.mux(packet)
  for packet in s.encode():c.mux(packet)
 decoded=0
 with av.open(str(p)) as c:
  for f in c.decode(video=0):
   assert f.pts*f.time_base==Fraction(decoded,20);decoded+=1
 assert decoded==end-start
 manifest.append(dict(event_id=e["event_id"],source_start_frame=start,source_end_frame_exclusive=end,
   frames=decoded,video=str(p.relative_to(out)),audio=False,
   review=review,not_official_score=True))
 print(e["event_id"],"CLIP_VALIDATED",decoded,flush=True)
(out/"clip_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
with (out/"events_review.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=["event_id","timestamp_seconds","visual_outcome","shot_type","suggested_player_id","official_points"])
 w.writeheader()
 for e in events:
  r=lookup[e["event_id"]];w.writerow({k:({"timestamp_seconds":e["timestamp_seconds"]}|r).get(k) for k in w.fieldnames})
print("EXPORTED",len(manifest),"REAL_CANDIDATE_CLIPS; official confirmed events",len(summary["accepted_events"]))
