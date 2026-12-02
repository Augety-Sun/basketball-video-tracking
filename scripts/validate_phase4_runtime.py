import sys,json,gc,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from basketball_tracking.sam_runtime import ROOT,build,init_lazy,prompts,prune
torch.set_num_threads(4)
torch.manual_seed(0)
a=json.loads((ROOT/"annotations/initialization_multiframe.json").read_text())
results=[]
reference=[]
start=time.perf_counter()
with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
    model=build()
    state=model.init_state(str(ROOT/"outputs/phase3/multiframe/prompt_validation_prefix"),
        offload_video_to_cpu=True,offload_state_to_cpu=True)
    check=init_lazy(model,n=61)
    for f in [0,30,60]:
        assert torch.equal(state["images"][f],check["images"][f]),f"Preprocessing mismatch {f}"
    del check
    prompts(model,state,a,max_frame=60)
    for f,ids,logits in model.propagate_in_video(state,start_frame_idx=0):
        reference.append(np.packbits((logits[:,0]>0).cpu().numpy(),axis=-1))
    del state,model
    gc.collect()
    torch.cuda.empty_cache()
    model=build()
    state=init_lazy(model,n=61)
    prompts(model,state,a,max_frame=60)
    for f,ids,logits in model.propagate_in_video(state,start_frame_idx=0):
        packed=np.packbits((logits[:,0]>0).cpu().numpy(),axis=-1)
        assert np.array_equal(packed,reference[f]),f"Mask differs at frame {f}"
        prune(model,state,f)
        results.append(f)
assert len(results)==61
r=dict(status="PASS",frames_compared=61,object_ids=ids,preprocessing_exact=True,
       every_mask_bit_identical=True,cache_frames=2,nonconditioning_retention=32,
       elapsed_seconds=time.perf_counter()-start,
       scope="Official eager loader without eviction vs lazy loader with eviction on actual consecutive source frames; full-video correctness is not GT accuracy.")
(ROOT/"reports/phase4_runtime_validation.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=2),flush=True)
