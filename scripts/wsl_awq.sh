#!/usr/bin/env bash
# AWQ INT4 production inside WSL2 (llm-compressor lives in ~/qb/.venv-vllm).
# Usage (from the repo root): bash scripts/wsl_awq.sh qwen3-4b [qwen3-8b ...]
set -uo pipefail
[ -f configs/profiles/core.yaml ] || { echo "run from the repo root"; exit 2; }
export PYTHONUNBUFFERED=1
export QUANTBENCH_OFFLOAD_DIR="$HOME/qb/offload"
QB="$HOME/qb/.venv-vllm/bin/quantbench"
for model in "$@"; do
  if [ -f "models/$model/$model-awq-int4.manifest.json" ]; then
    echo "skip $model (artifact exists)"; continue
  fi
  echo "start $model $(date -Is)"
  "$QB" quantize --model "$model" --formats awq:INT4 \
    --calibration calib/c4-en-validation-00000.txt > "logs/quantize-$model-awq.log" 2>&1
  echo "end   $model rc=$? $(date -Is)"
done
