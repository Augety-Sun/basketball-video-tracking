"""Only finalize this already-authorized E0 run after successful full tracking."""
import json,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/"outputs/phase4/E0"
while True:
    if (out/"error.json").exists():
        print("TRACKING_FAILED; finalization not run",flush=True)
        raise SystemExit(1)
    if (out/"summary.json").exists():
        summary=json.loads((out/"summary.json").read_text())
        assert summary["status"]=="PASS" and summary["frames"]==18156
        process=subprocess.run(["bash","scripts/finalize_phase4.sh"],cwd=root)
        print("FINALIZATION_EXIT",process.returncode,flush=True)
        raise SystemExit(process.returncode)
    time.sleep(10)
