import json,hashlib,time
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
root=Path(__file__).resolve().parents[1]
model_id="PekingU/rtdetr_r50vd"
start=time.perf_counter()
info=HfApi().model_info(model_id)
path=snapshot_download(model_id,revision=info.sha,local_dir=str(root/"checkpoints/rtdetr/r50vd"),
    allow_patterns=["config.json","preprocessor_config.json","model.safetensors"])
files={}
for p in Path(path).glob("*"):
    if p.is_file():
        files[p.name]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
report=dict(model_id=model_id,revision=info.sha,files=files,download_seconds=time.perf_counter()-start,
    source="https://huggingface.co/PekingU/rtdetr_r50vd",fine_tuning=False)
(root/"reports/scoring_model_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
