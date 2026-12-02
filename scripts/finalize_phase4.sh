#!/usr/bin/env bash
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source scripts/activate_project.sh
python scripts/normalize_phase4_video.py > logs/phase4/video_normalization_recheck.log 2>&1
python -u scripts/validate_phase4_outputs.py > logs/phase4/output_validation.log 2>&1
python scripts/report_phase4.py > logs/phase4/report_generation.log 2>&1
python -m pip freeze --all > reports/phase4_pip_freeze.txt
python -m pip check > logs/phase4/pip_check.log
