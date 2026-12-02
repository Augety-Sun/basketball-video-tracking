"""Conservative forward-time identity manager; never creates masks from predictions."""
from dataclasses import dataclass,field
import numpy as np
STATES={"TRACKED","OCCLUDED","LOST","REASSOCIATED","UNCERTAIN"}
class KalmanCV:
    def __init__(self,xy):
        self.x=np.array([*xy,0.,0.],dtype=float)
        self.P=np.diag([25.,25.,400.,400.])
    def predict(self,dt):
        F=np.eye(4);F[0,2]=F[1,3]=dt
        G=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
        self.x=F@self.x
        self.P=F@self.P@F.T+G@G.T*2500
    def distance(self,xy):
        delta=np.asarray(xy)-self.x[:2];S=self.P[:2,:2]+np.eye(2)*36
        return float(delta@np.linalg.solve(S,delta))
    def update(self,xy):
        H=np.array([[1.,0,0,0],[0,1.,0,0]])
        S=H@self.P@H.T+np.eye(2)*36
        K=np.linalg.solve(S,H@self.P).T
        self.x+=K@(np.array(xy)-H@self.x)
        I=np.eye(4)-K@H
        self.P=I@self.P@I.T+K@(np.eye(2)*36)@K.T
        assert np.isfinite(self.x).all()
@dataclass
class Identity:
    object_id:int
    state:str="LOST"
    kf:object=None
    last_observed:int=-100000
    binding:object=None
    area:float=0.
    evidence_frame:int=-100000
    uncertain_reason:str="not_initialized"
    history:list=field(default_factory=list)
def box_iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=x*y
    return area/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area,1)
class IdentityManager:
    def __init__(self,ids,fps=20):
        self.ids={i:Identity(i) for i in ids};self.fps=fps
        self.proposals={};self.transitions=[];self.last_frame=-1
    def step(self,frame,candidates,appearance,fixed_prompts=(),mask_conflicts=None):
        assert frame==self.last_frame+1;self.last_frame=frame
        active=[c for c in candidates if c["mask_present"] and c["mask_area"]>=400]
        conflict=set()
        for i,a in enumerate(active):
            for b in active[i+1:]:
                if box_iou(a["bbox"],b["bbox"])>.65:
                    conflict.update([a["object_id"],b["object_id"]])
        if mask_conflicts is not None: conflict=set(mask_conflicts)
        available={c["object_id"]:c for c in active if c["object_id"] not in conflict}
        proposals=[];blocked={}
        for t in self.ids.values():
            age=(frame-t.last_observed)/self.fps
            if t.kf is not None and age<=2:t.kf.predict(1/self.fps)
            if t.object_id in fixed_prompts and t.object_id in available:
                proposals.append((100.,t.object_id,t.object_id,"fixed_annotation"))
                continue
            if t.kf is not None and t.binding in available and age<1:
                c=available[t.binding]
                evidence=appearance.get(t.binding)
                contradiction=evidence and evidence.get("assigned_id") not in [None,t.object_id]
                if contradiction:blocked[t.object_id]="appearance_contradiction";continue
                if t.kf.distance(c["center_xy"])<=13.82 and .35<=c["mask_area"]/max(t.area,1)<=2.8:
                    proposals.append((2.,t.object_id,t.binding,"motion_continuity"))
        # Reassociation requires fresh candidates and fresh appearance; never reuse stale features.
        for raw_id,e in appearance.items():
            target=e.get("assigned_id")
            if target not in self.ids or raw_id not in available:continue
            t=self.ids[target];c=available[raw_id]
            if e["similarity"]<.88 or e["margin"]<.07:continue
            age=(frame-t.last_observed)/self.fps
            if t.kf is None or age>2:
                blocked[target]="long_gap_requires_reprompt";continue
            if t.kf.distance(c["center_xy"])>13.82:continue
            key=(target,raw_id)
            previous,count=self.proposals.get(key,(-100,0))
            count=count+1 if frame-previous==10 else 1
            self.proposals[key]=(frame,count)
            if count>=2:proposals.append((3.+e["margin"],target,raw_id,"appearance_motion_reassociation"))
        assigned={};used=set();reasons={}
        for score,obj_id,raw_id,reason in sorted(proposals,reverse=True):
            if obj_id in assigned or raw_id in used:continue
            assigned[obj_id]=raw_id;used.add(raw_id);reasons[obj_id]=reason
        rows=[]
        for obj_id,t in self.ids.items():
            old=t.state;raw_id=assigned.get(obj_id);observed=raw_id is not None
            if observed:
                c=available[raw_id];reason=reasons[obj_id]
                returning=(frame-t.last_observed)>1
                if reason=="fixed_annotation" or t.kf is None:t.kf=KalmanCV(c["center_xy"])
                else:t.kf.update(c["center_xy"])
                t.state="REASSOCIATED" if returning and reason!="fixed_annotation" else "TRACKED"
                t.last_observed=frame;t.binding=raw_id;t.area=c["mask_area"]
                if reason!="motion_continuity":t.evidence_frame=frame
                e=appearance.get(raw_id)
                if e and e.get("assigned_id")==obj_id:t.evidence_frame=frame
                t.uncertain_reason=""
                t.history.append(dict(frame_index=frame,source_object_id=raw_id,reason=reason))
                t.history=t.history[-40:]
            else:
                age=(frame-t.last_observed)/self.fps
                if t.binding in conflict:t.state="UNCERTAIN";t.uncertain_reason="possible_duplicate_or_overlap"
                elif obj_id in blocked:t.state="UNCERTAIN";t.uncertain_reason=blocked[obj_id]
                elif age<=1:
                    if t.binding in available:t.state="UNCERTAIN";t.uncertain_reason="identity_evidence_or_motion_gate"
                    else:t.state="OCCLUDED";t.uncertain_reason="mask_missing_possible_occlusion_or_exit"
                else:t.state="LOST";t.uncertain_reason="no_trusted_observation"
            assert t.state in STATES
            if old!=t.state:self.transitions.append(dict(frame_index=frame,object_id=obj_id,previous=old,state=t.state,reason=t.uncertain_reason))
            c=available[raw_id] if observed else None
            prediction=t.kf.x[:2].tolist() if t.kf is not None and (frame-t.last_observed)/self.fps<=2 else None
            rows.append(dict(object_id=obj_id,state=t.state,observed=observed,source_object_id=raw_id,
                bbox=c["bbox"] if c else None,center_xy=c["center_xy"] if c else None,
                predicted_center_xy=prediction,prediction_is_observation=False,
                last_observed_frame=t.last_observed if t.last_observed>=0 else None,
                reason=t.uncertain_reason))
        assert len(used)==len(assigned)
        return rows,sorted(conflict)

def validate_reprompts(prompts,known_ids,frame_count,width,height):
    """Validate explicit source-frame box re-prompts; never silently apply them."""
    seen=set()
    for p in prompts:
        key=(p["frame_index"],p["object_id"])
        if key in seen or p["object_id"] not in known_ids: raise ValueError("Duplicate prompt or unknown identity")
        seen.add(key)
        if not 0<=p["frame_index"]<frame_count:raise ValueError("Frame out of range")
        if p.get("review_status")!="HUMAN_CONFIRMED":raise ValueError("Reviewed prompt required")
        x1,y1,x2,y2=p["bbox"]
        if not 0<=x1<x2<=width or not 0<=y1<y2<=height:raise ValueError("Invalid box")
    return list(prompts)
