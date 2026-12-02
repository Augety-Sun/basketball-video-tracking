"""Streaming video decoding with original PTS, supporting MP4, AVI and MOV."""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from fractions import Fraction
from pathlib import Path
import av

SUPPORTED_SUFFIXES = {".mp4", ".avi", ".mov"}

def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def read_info(path: Path) -> dict:
    path=path.resolve()
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported format: {path.suffix}")
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("No video stream")
        stream=container.streams.video[0]
        return dict(source=str(path), source_bytes=path.stat().st_size, source_sha256=sha256(path),
            video_stream_index=stream.index,codec=stream.codec_context.name,
            width=stream.width,height=stream.height,time_base=str(stream.time_base),
            average_rate=str(stream.average_rate) if stream.average_rate else None,
            declared_frames=stream.frames,
            stream_duration_seconds=float(stream.duration*stream.time_base) if stream.duration is not None else None,
            container_duration_seconds=container.duration/av.time_base if container.duration is not None else None,
            stream_metadata=dict(stream.metadata))

def iter_frames(path: Path):
    """Yield decoded frames in display order; timestamps come from PTS, never index/fps."""
    read_suffix=path.suffix.lower()
    if read_suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported format: {read_suffix}")
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        stream.thread_type="AUTO"
        origin=None
        previous=None
        for idx,frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError(f"Missing PTS at frame {idx}")
            absolute=frame.pts*frame.time_base
            if origin is None: origin=absolute
            if previous is not None and absolute<=previous:
                raise ValueError(f"Non-increasing PTS at frame {idx}")
            previous=absolute
            relative=absolute-origin
            yield idx,frame,dict(frame_index=idx,pts=frame.pts,time_base=str(frame.time_base),
                timestamp_numerator=relative.numerator,timestamp_denominator=relative.denominator,
                timestamp_seconds=float(relative),absolute_timestamp_seconds=float(absolute))

def prepare(path: Path, output: Path) -> dict:
    started=time.perf_counter()
    info=read_info(path)
    output.mkdir(parents=True,exist_ok=False)
    frames=output/"frames"
    frames.mkdir()
    count=0
    last=None
    first=None
    sizes=set()
    total_bytes=0
    with (output/"frames.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=["frame_index","pts","time_base",
            "timestamp_numerator","timestamp_denominator","timestamp_seconds",
            "absolute_timestamp_seconds","frame_file","width","height"])
        writer.writeheader()
        for idx,frame,row in iter_frames(path):
            image=frame.to_image()
            sizes.add(image.size)
            if len(sizes)>1: raise ValueError("Changing resolution is unsupported")
            filename=f"{idx:06d}.jpg"
            file=frames/filename
            image.save(file,quality=95,subsampling=0)
            total_bytes+=file.stat().st_size
            if idx==0:
                image.save(output/"first_frame.png")
                first=row["absolute_timestamp_seconds"]
            row.update(frame_file=f"frames/{filename}",width=image.width,height=image.height)
            writer.writerow(row)
            count+=1
            last=row["timestamp_seconds"]
            if count%1000==0:
                handle.flush()
                print(json.dumps(dict(decoded_frames=count,timestamp_seconds=last)),flush=True)
    if count==0: raise ValueError("Video contains no decoded frame")
    if info["declared_frames"] and count!=info["declared_frames"]:
        raise ValueError(f"Decoded/declared frame mismatch: {count}/{info['declared_frames']}")
    info.update(decoded_frames=count,first_absolute_pts_seconds=first,last_relative_pts_seconds=last,
        extracted_bytes=total_bytes,elapsed_seconds=time.perf_counter()-started,
        extraction="all frames, no trimming, no temporal subsampling, no resizing",
        frame_encoding="JPEG quality=95, chroma subsampling=0 (lossy); first frame additionally lossless PNG",
        pts_policy="strictly increasing original PTS; rational relative timestamps retained",
        status="PASS")
    (output/"video_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)
    return info

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    prepare(args.input,args.output)
