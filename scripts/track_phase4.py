"""E0: official SAM2 propagation, fixed multi-frame prompts, full source timeline."""
import sys,os,json,time,csv,math,hashlib,resource,traceback
from pathlib import Path
from collections import deque
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import av,numpy as np,torch
from PIL import Image,ImageDraw
from basketball_tracking.sam_runtime import ROOT,build,init_lazy,prompts,prune
OUT=ROOT/"outputs/phase4/E0"
PALETTE=[(255,70,70),(70,220,90),(70,140,255),(255,190,40),(210,80,250),(40,220,210),(255,110,200),(160,220,60),(190,130,60)]
def dump(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)
def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
    validation=json.loads((ROOT/"reports/phase4_runtime_validation.json").read_text())
    assert validation["status"]=="PASS"
    OUT.mkdir(parents=True)
    (OUT/"masks").mkdir()
    (OUT/"failure_cases").mkdir()
    annotation_path=ROOT/"annotations/initialization_multiframe.json"
    a=json.loads(annotation_path.read_text())
    info=json.loads((ROOT/"outputs/full_video/video_info.json").read_text())
    n=info["decoded_frames"]
    ids=[o["object_id"] for o in a["objects"]]
    (OUT/"initialization_used.json").write_text(annotation_path.read_text())
    manifest=dict(experiment="E0",model="SAM2.1 Hiera Large",source=info,
        annotation_sha256=hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        annotation_confirmed_by_user=True,ground_truth=False,
        mode="offline full-video forward propagation with fixed multi-frame conditioning including future prompts",
        dino=False,kalman=False,occlusion_state_machine=False,
        frame_cache=2,retained_nonconditioning_frames=32,all_conditioning_frames_retained=True,
        mask_storage="npz: masks_packed [object,H,ceil(W/8)], unpackbits(axis=-1,count=width), independent masks preserve overlap",
        audio="not copied; output is visual tracking only")
    dump(OUT/"run_manifest.json",manifest)
    with (ROOT/"outputs/full_video/frames.csv").open() as f: timestamps=list(csv.DictReader(f))
    assert len(timestamps)==n
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    inference_seconds=0.
    stats={i:dict(visible_frames=0,empty_frames=0,empty_runs=0,max_empty_run=0,
                  reappearances_after_empty=0,large_jumps=0) for i in ids}
    missing={i:0 for i in ids}
    previous={i:None for i in ids}
    trails={i:deque(maxlen=40) for i in ids}
    snapshots=0
    overlap_events=0
    encoding_seconds=0.
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        t=time.perf_counter()
        model=build()
        state=init_lazy(model,n)
        fixed_prompts=prompts(model,state,a)
        torch.cuda.synchronize()
        initialization_seconds=time.perf_counter()-t
        dump(OUT/"prompt_events.json",fixed_prompts)
        rate=Fraction(info["average_rate"])
        container=av.open(str(OUT/"tracked_video.mp4"),mode="w",
            options={"movflags":"frag_keyframe+empty_moov"})
        stream=container.add_stream("libx264",rate=rate)
        stream.width=info["width"];stream.height=info["height"]
        stream.pix_fmt="yuv420p"
        stream.options={"crf":"23","preset":"veryfast"}
        stream.codec_context.thread_count=4
        with (OUT/"tracks.json").open("w") as tracks, (OUT/"tracks.jsonl").open("w") as durable, (OUT/"trajectory.csv").open("w",newline="") as trajectory, (OUT/"diagnostics.jsonl").open("w") as diagnostics:
            tracks.write('{"metadata":'+json.dumps(manifest,ensure_ascii=False)+',"frames":[')
            fields=["frame_index","timestamp_seconds","object_id","mask_present","bbox_x1","bbox_y1","bbox_x2","bbox_y2","center_x","center_y","mask_area"]
            csv_writer=csv.DictWriter(trajectory,fieldnames=fields)
            csv_writer.writeheader()
            generator=model.propagate_in_video(state,start_frame_idx=0)
            completed=0
            while True:
                torch.cuda.synchronize()
                t=time.perf_counter()
                try: frame_idx,object_ids,logits=next(generator)
                except StopIteration: break
                torch.cuda.synchronize()
                inference_seconds+=time.perf_counter()-t
                assert frame_idx==completed and list(object_ids)==ids
                assert torch.isfinite(logits).all()
                masks=(logits[:,0]>0).cpu().numpy()
                np.savez_compressed(OUT/f"masks/{frame_idx:06d}.npz",
                    masks_packed=np.packbits(masks,axis=-1),object_ids=np.array(ids,dtype=np.int32),
                    shape=np.array(masks.shape,dtype=np.int32),frame_index=frame_idx)
                raw=np.array(Image.open(ROOT/f"outputs/full_video/frames/{frame_idx:06d}.jpg").convert("RGB"))
                overlay=raw.copy()
                objects=[]
                events=[]
                timestamp=float(timestamps[frame_idx]["timestamp_seconds"])
                for j,obj_id in enumerate(ids):
                    mask=masks[j]
                    area=int(mask.sum())
                    entry=dict(object_id=obj_id,mask_present=bool(area),mask_area=area,bbox=None,center_xy=None)
                    row=dict(frame_index=frame_idx,timestamp_seconds=timestamp,object_id=obj_id,
                             mask_present=int(area>0),mask_area=area)
                    s=stats[obj_id]
                    if area:
                        ys,xs=np.where(mask)
                        box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
                        center=[float(xs.mean()),float(ys.mean())]
                        entry.update(bbox=box,center_xy=center)
                        row.update(zip(["bbox_x1","bbox_y1","bbox_x2","bbox_y2"],box))
                        row.update(center_x=center[0],center_y=center[1])
                        if missing[obj_id]:
                            s["reappearances_after_empty"]+=1
                            events.append(dict(type="mask_reappearance",object_id=obj_id,prior_empty_frames=missing[obj_id]))
                        if previous[obj_id] is not None and not missing[obj_id]:
                            distance=math.dist(center,previous[obj_id])
                            if distance>120:
                                s["large_jumps"]+=1
                                events.append(dict(type="large_centroid_jump",object_id=obj_id,pixels=distance))
                        previous[obj_id]=center
                        missing[obj_id]=0
                        s["visible_frames"]+=1
                        trails[obj_id].append(tuple(map(int,center)))
                        overlay[mask]=(overlay[mask]*.55+np.array(PALETTE[j])*.45).astype(np.uint8)
                    else:
                        s["empty_frames"]+=1
                        if missing[obj_id]==0: s["empty_runs"]+=1
                        missing[obj_id]+=1
                        s["max_empty_run"]=max(s["max_empty_run"],missing[obj_id])
                        previous[obj_id]=None
                        trails[obj_id].clear()
                        if missing[obj_id]==20:
                            events.append(dict(type="empty_mask_1_second",object_id=obj_id))
                    objects.append(entry)
                    csv_writer.writerow(row)
                if frame_idx%20==0:
                    for i in range(len(ids)):
                        for j in range(i+1,len(ids)):
                            intersection=int((masks[i]&masks[j]).sum())
                            if not intersection: continue
                            union=int((masks[i]|masks[j]).sum())
                            iou=intersection/union
                            if iou>.5:
                                overlap_events+=1
                                events.append(dict(type="high_mask_overlap_possible_duplicate",
                                    object_ids=[ids[i],ids[j]],mask_iou=iou))
                image=Image.fromarray(overlay)
                draw=ImageDraw.Draw(image)
                for j,entry in enumerate(objects):
                    if entry["center_xy"] is None: continue
                    if len(trails[ids[j]])>1: draw.line(list(trails[ids[j]]),fill=PALETTE[j],width=2)
                    x,y=entry["bbox"][:2]
                    draw.rectangle([x,max(0,y-17),x+45,y],fill=PALETTE[j])
                    draw.text((x+2,max(0,y-15)),f"ID {ids[j]}",fill="black")
                draw.rectangle([0,0,350,20],fill="black")
                draw.text((5,4),f"E0 SAM2.1 | frame {frame_idx} | {timestamp:.2f}s",fill="white")
                if events:
                    for event in events:
                        diagnostics.write(json.dumps(dict(frame_index=frame_idx,timestamp_seconds=timestamp,**event))+"\n")
                    if snapshots<40 and frame_idx>60:
                        image.save(OUT/f"failure_cases/frame_{frame_idx:06d}.jpg",quality=90)
                        snapshots+=1
                if frame_idx in [0,30,60,600] or frame_idx%600==0 or frame_idx==n-1:
                    image.save(OUT/f"preview_{frame_idx:06d}.jpg",quality=90)
                record=dict(frame_index=frame_idx,timestamp_seconds=timestamp,
                    source_pts=int(timestamps[frame_idx]["pts"]),source_time_base=timestamps[frame_idx]["time_base"],
                    mask_file=f"masks/{frame_idx:06d}.npz",objects=objects)
                encoded=json.dumps(record,separators=(",",":"))
                if frame_idx: tracks.write(",")
                tracks.write(encoded)
                durable.write(encoded+"\n")
                t=time.perf_counter()
                vf=av.VideoFrame.from_image(image)
                vf.pts=int(timestamps[frame_idx]["pts"])
                vf.time_base=Fraction(timestamps[frame_idx]["time_base"])
                for packet in stream.encode(vf): container.mux(packet)
                encoding_seconds+=time.perf_counter()-t
                prune(model,state,frame_idx)
                completed+=1
                if completed%100==0 or completed==n:
                    elapsed=time.perf_counter()-started
                    progress=dict(status="RUNNING",completed_frames=completed,total_frames=n,
                        source_seconds=timestamp,elapsed_seconds=elapsed,
                        end_to_end_fps=completed/elapsed,eta_seconds=(n-completed)/(completed/elapsed),
                        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                    dump(OUT/"progress.json",progress)
                    print(json.dumps(progress),flush=True)
                    tracks.flush();durable.flush();trajectory.flush();diagnostics.flush()
            for packet in stream.encode(): container.mux(packet)
            container.close()
            tracks.write("]}\n")
        assert completed==n
    elapsed=time.perf_counter()-started
    summary=dict(status="PASS",experiment="E0",frames=completed,object_ids=ids,
        total_object_frame_records=completed*len(ids),source_duration_seconds=info["stream_duration_seconds"],
        initialization_seconds=initialization_seconds,end_to_end_seconds=elapsed,
        end_to_end_fps=completed/elapsed,propagation_seconds=inference_seconds,
        propagation_fps=completed/inference_seconds,encoding_submission_seconds=encoding_seconds,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        per_id_mask_observations=stats,high_mask_overlap_events_sampled_1hz=overlap_events,
        failure_snapshot_count=snapshots,
        evaluation_note="Empty mask runs, reappearances, jumps and overlaps are diagnostics, not GT ID fragmentation or ID switches. No ground truth metrics available.")
    dump(OUT/"summary.json",summary)
    dump(OUT/"progress.json",dict(status="COMPLETE",completed_frames=n,total_frames=n))
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    try: main()
    except BaseException:
        if OUT.exists():
            dump(OUT/"error.json",dict(status="FAILED",traceback=traceback.format_exc()))
        raise
