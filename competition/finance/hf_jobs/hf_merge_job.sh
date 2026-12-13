#!/usr/bin/env bash
# Runs inside a CPU job, started by hf_jobs.sh merge: merges one LoRA checkpoint into the base model and uploads it.
set -euo pipefail
STEP="${1:?checkpoint step}"
RUN="${2:?run name, e.g. run2}"
ADAPTER_REPO="${OWNER:-Ankur110}/gpt-oss-20b-finance-grpo-lora-$RUN"
MODEL_REPO="${OWNER:-Ankur110}/gpt-oss-20b-finance-grpo-$RUN-step$STEP"
export HF_HOME=/tmp/hf
echo "[merge] 1. downloading checkpoint-$STEP"
hf download "$ADAPTER_REPO" --include "checkpoints/checkpoint-$STEP/*" --local-dir /tmp/adapter
cd /workspace
echo "[merge] 2. merging"
halo run merge-peft-adapters --adapter_dir "/tmp/adapter/checkpoints/checkpoint-$STEP" --output_dir /tmp/merged --streaming
du -sh /tmp/merged
echo "[merge] 3. uploading to $MODEL_REPO"
hf upload "$MODEL_REPO" /tmp/merged . --repo-type model --private --commit-message "$RUN checkpoint-$STEP merged"
echo "[merge] DONE: $MODEL_REPO"
