#!/usr/bin/env bash
# The core profile's 48 vLLM runs, inside WSL2. Resumable: re-running skips runs that
# already have a record for this environment.
#   * core-vllm-main.json: latency runs + AWQ quality, workers in ~/qb/.venv-vllm
#   * core-vllm-gptq-quality.json: GPTQ quality is scored by Transformers (vLLM cannot
#     return log-probs on the reference support), which needs GPTQModel, so those two
#     workers run in ~/qb/.venv-gptq (VLLM_BIN lets the vLLM preflight find its binary)
# Usage (from the repo root): bash scripts/wsl_vllm_runs.sh
set -uo pipefail
[ -f configs/profiles/core.yaml ] || { echo "run from the repo root"; exit 2; }
export PYTHONUNBUFFERED=1
QB="$HOME/qb/.venv-vllm/bin/quantbench"
LOG=logs/core-vllm.log
"$QB" run --plan results/plans/core-vllm-main.json >> "$LOG" 2>&1
echo "main exit=$? $(date -Is)" >> "$LOG"
VLLM_BIN="$HOME/qb/.venv-vllm/bin/vllm" QUANTBENCH_PYTHON_VLLM="$HOME/qb/.venv-gptq/bin/python" \
  "$QB" run --plan results/plans/core-vllm-gptq-quality.json >> "$LOG" 2>&1
echo "gptq-quality exit=$? $(date -Is)" >> "$LOG"
