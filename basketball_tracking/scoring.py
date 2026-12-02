"""Review-gated scoring and highlight interval planning. Unknown is never zero."""
from collections import defaultdict
def aggregate(events,decisions,player_ids,rules):
    known=set(player_ids)
    by_id={e["event_id"]:e for e in events}
    assert len(by_id)==len(events)
    reviewed=set();counts=defaultdict(lambda:dict(confirmed_points=0,confirmed_makes=0,event_ids=[]))
    rejected=[];unresolved=[];accepted=[]
    for decision in decisions:
        eid=decision["event_id"]
        if eid not in by_id or eid in reviewed: raise ValueError("Unknown or duplicate event decision")
        reviewed.add(eid)
        if decision.get("review_status")!="HUMAN_CONFIRMED": raise ValueError("Explicit human review required")
        if decision["outcome"]=="MISSED":
            rejected.append(eid);continue
        if decision["outcome"]!="MADE": raise ValueError("Invalid outcome")
        player=decision.get("player_id")
        shot=decision.get("shot_type")
        values={"TWO_POINT":rules["field_goal"],"THREE_POINT":rules["three_point"],
                "FREE_THROW":rules.get("free_throw")}
        if player not in known or shot not in values or values[shot] is None:
            unresolved.append(eid);continue
        item=dict(by_id[eid],player_id=player,points=values[shot],shot_type=shot,confirmed=True,
                  provenance="human_review_of_candidate")
        accepted.append(item)
        counts[player]["confirmed_points"]+=values[shot]
        counts[player]["confirmed_makes"]+=1
        counts[player]["event_ids"].append(eid)
    unresolved += [eid for eid in by_id if eid not in reviewed]
    return dict(scope="reviewed visible-hoop events only; not complete game totals",
        players=[dict(player_id=i,**counts[i],full_game_points=None) for i in player_ids],
        accepted_events=accepted,rejected_event_ids=rejected,unresolved_event_ids=unresolved,
        candidate_count=len(events),unreviewed_or_incomplete_count=len(unresolved))
def highlight_intervals(events,player_id,duration,pre=4,post=3):
    intervals=[]
    for e in events:
        if not e.get("confirmed") or e.get("player_id")!=player_id:continue
        intervals.append([max(0,e["timestamp_seconds"]-pre),min(duration,e["timestamp_seconds"]+post)])
    merged=[]
    for start,end in sorted(intervals):
        if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
        else:merged.append([start,end])
    return merged
