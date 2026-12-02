#!/usr/bin/env bash
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source scripts/activate_project.sh
python -u -m basketball_tracking.video_io --input "1129视频.mp4" --output outputs/full_video > logs/phase2/full_video.log 2>&1
echo PHASE2_EXTRACTION_SUCCESS
