#!/usr/bin/env bash
# Code zip for the Classroom form: code, final model, docs, audit evidence. No raw data, no caches, no node_modules.
set -euo pipefail
cd "$(dirname "$0")"
out=outputs/feeder24_code.zip
rm -f "$out"
zip -qr "$out" src scratch/audit/*.py models/final MODEL_CARD.md VIVA.md NOTES.md pyproject.toml make_zip.sh \
  outputs/audit/AUDIT.md outputs/audit/*.json outputs/audit/agent_*.md outputs/runs/params_v2.json \
  outputs/runs/b_smooth_v1/metrics.json outputs/runs/params_v5.json outputs/runs/exp_1745/exp.json scratch/exp_1745.py outputs/runs/tune_v1/tuning.csv outputs/runs/tune_v2/tuning.csv \
  $( [ -d backend ] && echo backend ) \
  $( [ -d techno-frontend ] && echo techno-frontend ) \
  -x '*/node_modules/*' '*/dist/*' '*/.git/*' '*__pycache__*' '*.pkl' '*.npy' '*/.env*'
echo "$out: $(du -h "$out" | cut -f1), $(unzip -l "$out" | tail -1 | awk '{print $2}') files"
