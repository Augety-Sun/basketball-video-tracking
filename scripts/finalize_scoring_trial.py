import sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from basketball_tracking.scoring import aggregate
R=Path(__file__).resolve().parents[1];out=R/"outputs/scoring_trial"
events=json.loads((out/"event_candidates.json").read_text())["events"]
reviews=json.loads((R/"annotations/scoring/assistant_review.json").read_text())["events"]
config=json.loads((R/"annotations/scoring/court_config.json").read_text())
manifest=json.loads((out/"clip_manifest.json").read_text())
assert len(manifest)==len(events)==9
assert all(x["frames"]==141 for x in manifest)
with (out/"ball_detections.jsonl").open() as f:
 n=0
 for line in f:
  row=json.loads(line);assert row["frame_index"]==n;n+=1
assert n==18156
decisions=json.loads((R/"annotations/scoring/human_decisions.json").read_text())["decisions"]
scores=aggregate(events,decisions,list(range(1,10)),config["scoring_rule"])
assert not scores["accepted_events"] and all(x["full_game_points"] is None for x in scores["players"])
(out/"personal_scores.json").write_text(json.dumps(scores,indent=2)+"\n")
# Confirm the service rejects assistant draft decisions instead of treating them as human GT.
try: aggregate(events,[dict(event_id=events[0]["event_id"],review_status="ASSISTANT_REVIEW",outcome="MADE",player_id=7,shot_type="FREE_THROW")],list(range(1,10)),config["scoring_rule"])
except ValueError: pass
else: raise AssertionError("Draft must not become official score")
by_player={}
for review in reviews:
 pid=review["suggested_player_id"]
 if review["visual_outcome"]=="LIKELY_MADE" and pid is not None:
  by_player.setdefault(str(pid),[]).append(dict(event_id=review["event_id"],
    clip=f'clips/{review["event_id"]}_REVIEW.mp4',shot_type=review["shot_type"],
    draft_nominal_points=1 if review["shot_type"]=="APPARENT_FREE_THROW" else None,
    points_committed=False,identity_method="assistant_visual_suggestion_not_automated_verified_identity"))
(out/"personal_candidate_highlights.json").write_text(json.dumps(dict(status="DRAFT_REVIEW_ONLY",
 players=by_player,not_complete_match_stats=True),indent=2)+"\n")
report=dict(status="PASS_TRIAL_OUTPUT_VALIDATION",decoded_source_detection_records=n,
 clips=9,decoded_clip_frames=9*141,assistant_reviews=9,
 rule=config["scoring_rule"],officially_confirmed_events=0,
 zero_confirmed_is_not_zero_game_goals=True,assistant_decisions_rejected_by_scoring_service=True)
(R/"reports/scoring_trial_validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
