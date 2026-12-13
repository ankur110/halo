#!/usr/bin/env bash
# Online GRPO on Hugging Face Jobs: one job for vLLM, one for the trainer. Needs uv and HF_TOKEN in .env.
#
#   check                 token, account, H200 availability
#   server                1. start the vLLM job (1x H200)
#   smoke                 2. two test steps
#   train [steps]         3. the full run (2x H200)
#   ablation              40 steps with Halo's original text reward
#   merge <step> [run]    turn a checkpoint into a full model
#   logs | logs-server | logs-merge | status | stop
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
STAGE="$HERE/stage"
STATE="$HERE/state"
mkdir -p "$STAGE" "$STATE" "$HERE/runs"
RUN="${RUN:-run2}"
OWNER="${OWNER:-Ankur110}"
GROUP="halo-grpo"
MODEL="unsloth/gpt-oss-20b-BF16"
IMG_VLLM="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
IMG_HALO="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
hf() { uvx --quiet --from 'huggingface_hub>=1.8.0' hf "$@"; }

HF_TOKEN="$(grep '^HF_TOKEN=' "$REPO/.env" | cut -d= -f2- | tr -d "\"' ")"
export HF_TOKEN
[ -n "$HF_TOKEN" ] || { echo "no HF_TOKEN in $REPO/.env"; exit 1; }

package() {
  cp "$HERE/../configs/gptoss-20b-finance-grpo.yaml" "$HERE/runs/finance-lora.yaml"
  cp "$HERE/hf_trainer_job.sh" "$HERE/hf_merge_job.sh" "$HERE/runs/"
  grep -vE '^    (match: numeric|percent_forms: true)' "$HERE/runs/finance-lora.yaml" > "$HERE/runs/finance-lora-exact.yaml"
  COPYFILE_DISABLE=1 tar czf "$STAGE/halo-code.tgz" --exclude '__pycache__' --exclude '.DS_Store' \
    -C "$REPO" halo scripts examples tests jinja-templates -C "$HERE" runs
  if tar tzf "$STAGE/halo-code.tgz" | grep -E '(^|/)\.env$|(^|/)\.git/'; then
    echo "STOP: a private file is in the code package"; exit 1
  fi
}

job_id() {
  [ -s "$STATE/$1" ] || { echo "no $1 job was started" >&2; return 1; }
  cat "$STATE/$1"
}

start_job() {
  local name="$1" out id
  shift
  out=$(hf jobs run --detach --namespace "$OWNER" "$@" 2>&1) || { echo "$out"; echo "could not start the $name job"; exit 1; }
  echo "$out"
  id=$(echo "$out" | grep -oE '[0-9a-f]{24}' | grep -vxF "${SKIP_ID:-none}" | head -1 || true)
  [ -n "$id" ] || { echo "started, but found no job id above: look at 'bash hf_jobs.sh status'"; exit 1; }
  echo "$id" > "$STATE/$name"
  echo "$name job: $id   https://huggingface.co/jobs/$OWNER/$id"
}

trainer() {
  local mode="$1" limit="$2" server
  shift 2
  server=$(job_id server) || { echo "start it first: bash hf_jobs.sh server"; exit 1; }
  package
  SKIP_ID="$server" start_job trainer --name "halo-grpo-$mode" --flavor h200x2 --timeout "$limit" --scheduling-timeout 30m \
    --network-group "$GROUP" --secrets HF_TOKEN \
    -e NCCL_NET=Socket -e NCCL_IB_DISABLE=1 -e NCCL_DEBUG=WARN \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_JOB_ID="$server" -e RUN="$RUN" -e OWNER="$OWNER" "$@" \
    -v "$STAGE:/code" "$IMG_HALO" -- \
    bash -lc "tar xzf /code/halo-code.tgz -C /workspace && bash /workspace/runs/hf_trainer_job.sh $mode"
  echo "follow it with: bash hf_jobs.sh logs"
}

case "${1:-}" in
  check)
    echo "== account (must be $OWNER)"; hf auth whoami
    package; echo "== code package: $(du -h "$STAGE/halo-code.tgz" | cut -f1)"
    for d in halo-finance-grpo-train halo-finance-eval; do
      code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/datasets/$OWNER/$d")
      echo "== dataset $d: HTTP $code (200 = OK)"
    done
    echo "== H200 price and availability"; hf jobs hardware | grep -i -E "name|h200" || true
    echo "== can this token use Jobs? (an error here means it can't)"; hf jobs ls --namespace "$OWNER" ;;
  server)
    start_job server --name halo-grpo-vllm --flavor h200 --timeout 8h --scheduling-timeout 30m \
      --network-group "$GROUP" --network-alias vllm --secrets HF_TOKEN \
      -e VLLM_SERVER_DEV_MODE=1 -e NCCL_NET=Socket -e NCCL_IB_DISABLE=1 -e NCCL_DEBUG=WARN "$IMG_VLLM" -- \
      vllm serve "$MODEL" --port 8000 --dtype auto --max-model-len 6144 --gpu-memory-utilization 0.9 \
      --moe-backend triton --weight-transfer-config '{"backend":"nccl"}' \
      --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching ;;
  smoke) trainer smoke 1h ;;
  train) if [ -n "${2:-}" ]; then trainer train 6h -e MAX_STEPS="$2"; else trainer train 6h; fi ;;
  ablation) RUN=exact; trainer train 3h -e MAX_STEPS=40 -e CONFIG=finance-lora-exact.yaml ;;
  merge)
    step="${2:?which checkpoint? e.g. bash hf_jobs.sh merge 40}"; RUN="${3:-$RUN}"
    package
    start_job merge --name "halo-merge-$RUN-step$step" --flavor cpu-xl --timeout 1h --secrets HF_TOKEN -e OWNER="$OWNER" \
      -v "$STAGE:/code" "$IMG_HALO" -- \
      bash -lc "tar xzf /code/halo-code.tgz -C /workspace && bash /workspace/runs/hf_merge_job.sh $step $RUN" ;;
  logs-merge) hf jobs logs --namespace "$OWNER" --follow "$(job_id merge)" ;;
  logs) hf jobs logs --namespace "$OWNER" --follow "$(job_id trainer)" ;;
  logs-server) hf jobs logs --namespace "$OWNER" --follow "$(job_id server)" ;;
  status) hf jobs ls --namespace "$OWNER" ;;
  stop)
    for n in trainer server; do
      id=$(job_id "$n" 2>/dev/null) || continue
      hf jobs cancel --namespace "$OWNER" "$id" && echo "cancelled $n" || echo "$n: already finished, or the cancel failed"
      : > "$STATE/$n"
    done
    echo "still running (should be empty):"; hf jobs ls --namespace "$OWNER" ;;
  *) sed -n 2,11p "$0"; exit 1 ;;
esac
