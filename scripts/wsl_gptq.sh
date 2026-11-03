#!/usr/bin/env bash
# GPTQ INT4 production inside WSL2. GPTQModel lives in its own venv (~/qb/.venv-gptq): in
# the vLLM venv it would downgrade numpy and add torchao, which vLLM imports when present.
# Usage (from the repo root): bash scripts/wsl_gptq.sh qwen3-4b [qwen3-8b ...]
set -uo pipefail
[ -f configs/profiles/core.yaml ] || { echo "run from the repo root"; exit 2; }
export PYTHONUNBUFFERED=1
export QUANTBENCH_OFFLOAD_DIR="$HOME/qb/offload"
QB="$HOME/qb/.venv-gptq/bin/quantbench"
for model in "$@"; do
  if [ -f "models/$model/$model-gptq-int4.manifest.json" ]; then
    echo "skip $model (artifact exists)"; continue
  fi
  echo "start $model $(date -Is)"
  "$QB" quantize --model "$model" --formats gptq:INT4 \
    --calibration calib/c4-en-validation-00000.txt > "logs/quantize-$model-gptq.log" 2>&1
  echo "end   $model rc=$? $(date -Is)"
done
