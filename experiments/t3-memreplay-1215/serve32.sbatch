#!/bin/bash
#SBATCH --account=aicloud-testgroup
#SBATCH --partition=testqueue
#SBATCH --job-name=t3memrep
#SBATCH --time=14:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --output=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/pbs/logs/%x-%j.out
# t3-memreplay-1215: serve Qwen3.8-27B (same profile as t3-present: qwen38-27b-bf16-tp1, max-num-seqs 32 for the extra jobs) and idle.
# Replay runs are started separately with `srun --overlap --jobid <this job>` only after PREREG + review + GO.
# Writes run/server.env (BASE, key file path). No experiment runs from this script.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; X=$HE/experiments/t3-memreplay-1215
cd "$HE"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0 NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
VLLM_VENV=/scratch/users/astar/cfar/yux/tangxj/envs/vllm-0.32.0-cu129
source pbs/vllm_profiles.sh
set_profile qwen38-27b-bf16-tp1 || exit 1
MODEL_ARGS+=(--max-num-seqs 32)
check_gpus "$TP" || exit 1
LOG=$X/run/server_$SLURM_JOB_ID; mkdir -p "$LOG"
KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))"); umask 077; echo "$KEY" > "$X/run/.vkey_$SLURM_JOB_ID"; umask 022
PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
"$VLLM_VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" \
  --api-key "$KEY" --max-model-len "$MAXLEN_DEFAULT" --gpu-memory-utilization "$GPU_UTIL_DEFAULT" \
  "${MODEL_ARGS[@]}" > "$LOG/vllm.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 $((READY_MIN_DEFAULT * 6))); do
  curl -sf -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$SERVED\"" && break
  kill -0 $VPID 2>/dev/null || { echo "vllm exited"; tail -40 "$LOG/vllm.log"; exit 1; }
  sleep 10
done
echo "BASE=http://127.0.0.1:$PORT/v1 SERVED=$SERVED JOB=$SLURM_JOB_ID NODE=$(hostname) READY=$(date +%F_%T)" > "$X/run/server_$SLURM_JOB_ID.env"
cat "$X/run/server_$SLURM_JOB_ID.env"
wait $VPID
