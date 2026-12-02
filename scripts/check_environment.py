"""Phase 0: actual CUDA arithmetic checks, not model inference or tracking metrics."""
import datetime, importlib.metadata, json, os, platform, subprocess, sys, time
from pathlib import Path
import torch
import torchvision
result = dict(timestamp=datetime.datetime.now().astimezone().isoformat(), python=sys.version, executable=sys.executable,
    platform=platform.platform(), torch=torch.__version__, torchvision=torchvision.__version__,
    cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    cuda_available=torch.cuda.is_available(), devices=[])
assert torch.cuda.is_available(), "CUDA unavailable"
torch.set_num_threads(4)
for idx in range(torch.cuda.device_count()):
    with torch.cuda.device(idx):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        a = torch.ones((256,256), device=f"cuda:{idx}")
        b = a @ a
        torch.cuda.synchronize()
        assert torch.all(b == 256).item()
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        result["devices"].append(dict(index=idx, name=props.name, capability=list(torch.cuda.get_device_capability(idx)),
            total_memory_bytes=total, free_memory_bytes=free, bf16_supported=torch.cuda.is_bf16_supported(),
            arithmetic_check="PASS", elapsed_seconds=time.perf_counter()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(idx)))
        del a, b
        torch.cuda.empty_cache()
result["status"]="PASS"
Path("reports/phase0_environment.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
