import os,sys,json,time,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ["XFORMERS_DISABLED"]="1"
import numpy as np,torch
from PIL import Image,ImageDraw,ImageOps
from basketball_tracking.appearance import DinoDescriptor,AppearanceBank,mask_quality,duplicate_flags
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/phase5"
E0=ROOT/"outputs/phase4/E0"
def save(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def main():
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    annotation=json.loads((E0/"initialization_used.json").read_text())
    descriptor=DinoDescriptor(ROOT)
    anchors=[];meta=[];rejected_anchors=[]
    for obj in annotation["objects"]:
        for obs in obj["observations"]:
            f=obs["frame_index"]
            rgb=np.array(Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB"))
            mask=np.array(Image.open(ROOT/f"outputs/phase3/multiframe/mask_f{f:06d}_id{obj['object_id']:02d}.png"))>0
            q=mask_quality(rgb,mask)
            item=dict(object_id=obj["object_id"],frame_index=f,quality=q)
            if not q["accepted"]: rejected_anchors.append(item);continue
            anchors.append((rgb,mask));meta.append(item)
    anchor_features=descriptor.embed(anchors)
    anchor_ids=[x["object_id"] for x in meta]
    assert sorted(set(anchor_ids))==list(range(1,10)), "At least one valid anchor per identity required"
    np.savez_compressed(OUT/"anchor_features.npz",features=anchor_features,object_ids=np.array(anchor_ids))
    save(OUT/"anchor_metadata.json",dict(accepted=meta,rejected=rejected_anchors,not_evaluation_ground_truth=True))
    bank=AppearanceBank(anchor_features,anchor_ids)
    # Leave-one-observation-out anchor consistency; no held-out GT performance claim.
    loo=[]
    for i,item in enumerate(meta):
        scores=[]
        for obj_id in bank.ids:
            indexes=[j for j,x in enumerate(anchor_ids) if x==obj_id and j!=i]
            scores.append(float((anchor_features[i]@anchor_features[indexes].T).max()) if indexes else -1.)
        order=np.argsort(-np.array(scores))
        loo.append(dict(object_id=item["object_id"],frame_index=item["frame_index"],
            best_other_anchor_id=bank.ids[int(order[0])],similarity=scores[order[0]],
            agreement=bank.ids[int(order[0])]==item["object_id"],
            note="Initialization-reference consistency only, not tracking accuracy"))
    save(OUT/"anchor_leave_one_out.json",loo)
    gallery_reliable=sum(x["agreement"] for x in loo)>=.75*len(loo)
    features=[];feature_index=[];counts=Counter();reason_counts=Counter();updates=Counter();changed=Counter()
    n=json.loads((E0/"summary.json").read_text())["frames"]
    stride=10
    selected=list(range(0,n,stride))
    with (OUT/"quality.jsonl").open("w") as quality_log, (OUT/"associations.jsonl").open("w") as output:
        for sample_idx,f in enumerate(selected):
            with np.load(E0/f"masks/{f:06d}.npz") as z:
                masks=np.unpackbits(z["masks_packed"],axis=-1,count=960).astype(bool)
                raw_ids=z["object_ids"].tolist()
            duplicate=duplicate_flags(masks)
            rgb=None
            if masks.any(): rgb=np.array(Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB"))
            pending=[];indices=[];candidate_meta=[]
            for j,obj_id in enumerate(raw_ids):
                if not masks[j].any():
                    q=dict(accepted=False,reasons=["empty_mask"],area=0)
                else: q=mask_quality(rgb,masks[j],overlap=duplicate[j])
                quality_log.write(json.dumps(dict(frame_index=f,source_object_id=obj_id,**q))+"\n")
                counts["mask_samples"]+=1
                if not q["accepted"]:
                    counts["quality_rejected"]+=1
                    reason_counts.update(q["reasons"])
                    continue
                pending.append((rgb,masks[j]))
                indices.append(obj_id)
                candidate_meta.append(dict(source_object_id=obj_id,quality=q))
            query=descriptor.embed(pending)
            associations=bank.associate(query)
            frame_results=[]
            for j,result in enumerate(associations):
                counts["quality_accepted"]+=1
                counts[result["status"]]+=1
                source_id=indices[j]
                if result["assigned_id"] is not None and result["assigned_id"]!=source_id:
                    counts["suggested_id_changes"]+=1;changed[f'{source_id}->{result["assigned_id"]}']+=1
                if gallery_reliable and bank.update(query[j],source_id,result,f): updates[result["assigned_id"]]+=1
                index=len(features)
                features.append(query[j]);feature_index.append(dict(frame_index=f,source_object_id=source_id))
                frame_results.append(dict(feature_index=index,**candidate_meta[j],**result))
            if not pending: counts["sampled_frames_without_candidate"]+=1
            output.write(json.dumps(dict(frame_index=f,timestamp_seconds=f/20,candidates=frame_results,
                no_candidate=not pending,identity_recovery_claimed=False))+"\n")
            if (sample_idx+1)%100==0:
                progress=dict(status="RUNNING",sampled_frames=sample_idx+1,total_sampled_frames=len(selected),
                    source_seconds=f/20,elapsed_seconds=time.perf_counter()-started,counts=dict(counts))
                save(OUT/"progress.json",progress);print(json.dumps(progress),flush=True)
    matrix=np.stack(features) if features else np.empty((0,1024),np.float32)
    assert np.isfinite(matrix).all()
    if len(matrix): assert np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4)
    np.savez_compressed(OUT/"candidate_features.npz",features=matrix,
        frame_indices=np.array([x["frame_index"] for x in feature_index]),
        source_object_ids=np.array([x["source_object_id"] for x in feature_index]))
    history=[];history_meta=[]
    for obj_id,items in bank.history.items():
        for item in items:
            history.append(item["feature"]);history_meta.append(dict(object_id=obj_id,frame_index=item["frame_index"]))
    np.savez_compressed(OUT/"gallery.npz",anchor_features=anchor_features,anchor_ids=np.array(anchor_ids),
        history_features=np.stack(history) if history else np.empty((0,1024)),history_ids=np.array([x["object_id"] for x in history_meta]))
    save(OUT/"gallery_history.json",history_meta)
    # Real masked anchor image review.
    grid=Image.new("RGB",(5*180,((len(anchors)+4)//5)*210),"#222222")
    for i,(sample,item) in enumerate(zip(anchors,meta)):
        crop,_=descriptor.prepare(*sample)
        im=Image.fromarray(crop);im.thumbnail((180,180))
        x=i%5*180;y=i//5*210
        grid.paste(im,(x,y+25))
        ImageDraw.Draw(grid).text((x+4,y+4),f'ID {item["object_id"]} f{item["frame_index"]}',fill="white")
    grid.save(OUT/"anchor_review.jpg",quality=95)
    report=dict(status="PASS",scope="Phase5 features and candidate association; not full E1 tracking or GT evaluation",
        model="official DINOv2 ViT-L/14",descriptor="masked-crop DINOv2 CLS; L2 normalized 1024-D",
        input_size=224,source_video_frames=n,feature_stride_frames=stride,sampled_frame_count=len(selected),
        anchor_count=len(meta),anchor_ids=sorted(set(anchor_ids)),rejected_anchor_count=len(rejected_anchors),
        counts=dict(counts),quality_rejection_reasons=dict(reason_counts),history_updates=dict(updates),
        suggested_id_change_counts=dict(changed),final_history_size=len(history),
        anchor_leave_one_out_agreements=sum(x["agreement"] for x in loo),
        anchor_leave_one_out_total=len(loo),anchor_consistency_is_not_GT_accuracy=True,history_updates_enabled=gallery_reliable,
        history_update_policy="Disable all automatic trusted-gallery updates when cross-reference agreement is below 75%; retain queries separately for review",
        min_similarity=bank.min_similarity,min_margin=bank.min_margin,
        elapsed_seconds=time.perf_counter()-started,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        caveats=["No candidate => no feature or recovery. Empty E0 masks are not newly detected.",
                 "No Kalman/occlusion state machine. Hungarian enforces one-to-one candidate identity but does not prove correctness.",
                 "Suggested ID changes are unverified proposals, not recovered identity counts.",
                 "Gallery anchors remain immutable; history updates require anchor agreement, high similarity/margin and raw-ID agreement.",
                 "No IDF1/HOTA/ID-switch improvement claims without human GT and common full E0-E3 experiments."])
    save(ROOT/"reports/phase5_results.json",report);save(OUT/"progress.json",dict(status="COMPLETE",sampled_frames=len(selected)))
    print(json.dumps(report),flush=True)
if __name__=="__main__": main()
