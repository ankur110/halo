#!/usr/bin/env bash
# Runs inside the training job, started by hf_jobs.sh: trains, merges the LoRA and uploads the result.
set -uo pipefail
MODE="${1:?smoke or train}"
RUN="${RUN:?run name, e.g. run2}"
ADAPTER_REPO="${OWNER:-Ankur110}/gpt-oss-20b-finance-grpo-lora-$RUN"
MODEL_REPO="${OWNER:-Ankur110}/gpt-oss-20b-finance-grpo-$RUN"
CONFIG="runs/${CONFIG:-finance-lora.yaml}"
SERVER="${HF_NETWORK_GROUP_PREFIX:-}vllm"
LOGS=/tmp/run-logs
mkdir -p "$LOGS"
export HF_HOME=/tmp/hf

say() { echo "[job $(date -u +%H:%M:%S) UTC] $*" | tee -a "$LOGS/steps.log"; }
die() { say "FAILED: $*"; exit 1; }
push() { hf upload "$1" "$2" "$3" --repo-type model --private --commit-message "$4" >> "$LOGS/push.log" 2>&1; }

last_checkpoint() {
  local d
  for d in $(ls -d "$1"/checkpoint-* 2>/dev/null | sort -V -r); do
    [ -f "$d/trainer_state.json" ] && { echo "$d"; return 0; }
  done
  return 1
}

say "1. this checkout's Halo code over the image's copy"
tar xzf /code/halo-code.tgz -C /workspace || die "could not unpack the code"
cd /workspace || die "no /workspace"
grep -q "percent_forms" halo/rewards/graders/verifiable.py || die "the numeric reward change is missing from the code"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
GPUS=$(nvidia-smi -L | wc -l)

if [ "$MODE" = smoke ]; then
  say "2. Halo's tests for the reward change"
  pytest -q tests/cpu/grpo/test_rlvr_accuracy_reward.py tests/cpu/rewards/test_reward_terms.py \
    tests/cpu/rewards/test_trl_reward_functions.py || die "tests failed"
fi

say "3. waiting for vLLM at http://$SERVER:8000"
for i in $(seq 1 160); do
  curl -sf -m 5 "http://$SERVER:8000/health" > /dev/null && break
  [ "$i" = 160 ] && die "vLLM did not answer within 40 min: look at 'hf_jobs.sh logs-server'"
  sleep 15
done
say "vLLM is up"

train() {
  halo launch grpo/online "$CONFIG" -n "$GPUS" \
    --vllm_server_host="$SERVER" --vllm_server_port=8000 "$@" 2>&1 | tee "$LOGS/train.log"
  return "${PIPESTATUS[0]}"
}
merge() {
  halo run merge-peft-adapters --adapter_dir "$1" --output_dir "$2" --streaming 2>&1 | tee "$LOGS/merge.log"
  return "${PIPESTATUS[0]}"
}

if [ "$MODE" = smoke ]; then
  OUT=checkpoints/smoke
  say "4. two tiny training steps on $GPUS GPUs ($((2 * GPUS)) questions each)"
  train --max_steps=2 --gradient_accumulation_steps=16 --warmup_steps=0 --save_steps=2 --output_dir="$OUT" \
    || die "training"
  CKPT=$(last_checkpoint "$OUT") || die "no complete checkpoint was saved"
  say "5. merging $CKPT"
  merge "$CKPT" "$OUT-merged" || die "merge"
  du -sh "$OUT-merged"
  say "SMOKE OK"
  exit 0
fi

OUT="checkpoints/finance-lora-$RUN"
push_loop() {
  local last="" c
  while true; do
    sleep 300
    c=$(last_checkpoint "$OUT") || continue
    [ "$c" = "$last" ] && continue
    push "$ADAPTER_REPO" "$c" "checkpoints/$(basename "$c")" "$RUN $(basename "$c")" && { last="$c"; say "pushed $(basename "$c")"; }
  done
}
push_loop & LOOP=$!
say "4. training on $GPUS GPUs ${MAX_STEPS:+(max_steps=$MAX_STEPS)}"
train --output_dir="$OUT" --gradient_accumulation_steps=$((256 / GPUS)) ${MAX_STEPS:+--max_steps="$MAX_STEPS"}
code=$?
kill "$LOOP" 2>/dev/null
say "training ended with code $code"

[ -n "${VLLM_JOB_ID:-}" ] && hf jobs cancel "$VLLM_JOB_ID" && say "cancelled the vLLM job"

result="nothing was saved"
if CKPT=$(last_checkpoint "$OUT"); then
  if push "$ADAPTER_REPO" "$CKPT" "checkpoints/$(basename "$CKPT")" "$RUN $(basename "$CKPT") (exit $code)"; then
    result="adapter pushed"
  else result="adapter push FAILED"; fi
  say "5. merging $(basename "$CKPT")"
  if merge "$CKPT" "$OUT-merged"; then
    say "6. pushing the merged model (~42 GB) to $MODEL_REPO"
    if push "$MODEL_REPO" "$OUT-merged" . "gpt-oss-20b finance GRPO $RUN, $(basename "$CKPT")"; then
      result="$result, merged model pushed"
    else result="$result, merged model push FAILED"; fi
  else result="$result, merge FAILED"; fi
fi
cp "$CONFIG" "$LOGS/"
push "$ADAPTER_REPO" "$LOGS" logs "$RUN logs (exit $code)"
say "DONE: training exit code $code; $result"
exit "$code"
