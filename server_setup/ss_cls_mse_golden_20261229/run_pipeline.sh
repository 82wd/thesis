#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-2}"
EXP="/nas/liziyan103/seatrack/training_runs/20261229_ss_cls_mse_golden"
PY="/nas/liziyan103/anaconda3/envs/seatrack/bin/python"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export REGISTER_IMAGE_CACHE="/tmp/seatrack_liziyan103_ss_cls_cache_20261214"

echo "=== [$(date '+%F %T')] STAGE 1: 2-EPOCH SMOKE ON GPU $GPU_ID ===" | tee "$EXP/pipeline.log"
echo "SMOKE_RUNNING GPU=$GPU_ID" > "$EXP/status"
"$PY" -u "$EXP/train_cls_mse_golden.py" --smoke --mem-fraction 0.16 2>&1 | tee "$EXP/smoke.log"

# Verify smoke_result.json before formal 60-epoch launch
"$PY" -c "
import json
from pathlib import Path
r = json.loads(Path('$EXP/smoke_result.json').read_text())
assert r['mode'] == 'cls' and r['cls_insert_layer'] == 4 and r['ss_layers'] == [5, 7, 9]
assert r['ss_cls_token_max_update'] > 0.0
assert r['checkpoints']
print('SMOKE_VERIFIED_OK', r)
" 2>&1 | tee -a "$EXP/pipeline.log"

echo "=== [$(date '+%F %T')] STAGE 2: 60-EPOCH FORMAL TRAINING ON GPU $GPU_ID ===" | tee -a "$EXP/pipeline.log"
echo "TRAINING GPU=$GPU_ID" > "$EXP/status"
"$PY" -u "$EXP/train_cls_mse_golden.py" --mem-fraction 0.16 2>&1 | tee "$EXP/train.log"

echo "TRAIN_COMPLETE GPU=$GPU_ID" > "$EXP/status"
echo "=== [$(date '+%F %T')] PIPELINE COMPLETE ===" | tee -a "$EXP/pipeline.log"
