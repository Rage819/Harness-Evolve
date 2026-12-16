#!/bin/bash
#SBATCH --account=aicloud-testgroup
#SBATCH --partition=testqueue
#SBATCH --job-name=t3p075
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --output=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/pbs/logs/%x-%j.out
# t3-present075 (PREREG §7). usage: MODE=main sbatch run.sbatch  (needs GO = sha256 of FROZEN.sha256)
#   step 0 Qwen smoke gate (3 trials of task_075: A0/B/F) -> run 1 (task_075 x 60) -> run 2 (task_057 x 16); $2 cost stop
#   OVERLAP=<jobid>:<port>: run inside an existing allocation that already serves the same vLLM profile (no new server)
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
X=$HE/experiments/t3-present075-1214
TAU_PY=/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/.venv/bin/python
MODE=${MODE:-smoke}
cd "$HE"
set -a; . "$HE/.env"; set +a          # ANTHROPIC_API_KEY for the user simulator
unset LLM_MODEL LLM_BASE_URL LLM_API_KEY OPENAI_API_KEY
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TAU3_NEXAU_PYTHON=/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host/bin/python
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset TAU3_ARG_REPLACE TAU3_NATIVE_SEEDS
if [ "$MODE" = main ]; then
  [ -f "$X/GO" ] && [ "$(cat "$X/GO")" = "$(sha256sum "$X/FROZEN.sha256" | cut -d' ' -f1)" ] || { echo "main not released (GO missing or FROZEN.sha256 changed)"; exit 0; }
  ( cd "$X" && sha256sum -c FROZEN.sha256 ) || { echo "frozen files changed"; exit 1; }
fi
if [ -n "${OVERLAP:-}" ]; then   # reuse a running server of the same profile (DEVIATION if used; logged here)
  SERVED=qwen3.8-27b; BASE=http://127.0.0.1:${OVERLAP#*:}/v1; VLLM_API_KEY=$(cat "$X/run/.vkey"); VLLM_PID=0; SLURM_JOB_ID=ovl${OVERLAP%%:*}
  trap 'kill $WD_PID 2>/dev/null' EXIT
  M=$(curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/models") || { echo "overlap server not reachable"; exit 1; }
  echo "$M" | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; ok=d['id']=='qwen3.8-27b' and d['root'].rstrip('/').endswith('/models/Qwen3.8-27B') and d.get('max_model_len')==262144; print('overlap server', d['id'], d['root'], d.get('max_model_len')); sys.exit(0 if ok else 1)" \
    || { echo "overlap server is not the qwen38-27b-bf16 profile (REVIEW_1 #6a)"; exit 1; }
  pgrep -u "$USER" -f "experiments/t3-present-1214/rt/run_eval.py" >/dev/null && { echo "090 run still active on this server (REVIEW_1 #6c)"; exit 1; }
  echo "OVERLAP mode: $OVERLAP" >> "$X/run/overlap.log"
else
VLLM_VENV=/scratch/users/astar/cfar/yux/tangxj/envs/vllm-0.32.0-cu129
source pbs/vllm_profiles.sh
set_profile qwen38-27b-bf16-tp1 || exit 1
MODEL_ARGS+=(--max-num-seqs 16)
check_gpus "$TP" || exit 1
LOG=$X/run/server_$SLURM_JOB_ID; mkdir -p "$LOG"
export VLLM_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")
VLLM_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
BASE=http://127.0.0.1:$VLLM_PORT/v1
"$VLLM_VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$SERVED" --host 127.0.0.1 --port "$VLLM_PORT" \
  --api-key "$VLLM_API_KEY" --max-model-len "$MAXLEN_DEFAULT" --gpu-memory-utilization "$GPU_UTIL_DEFAULT" \
  "${MODEL_ARGS[@]}" > "$LOG/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null; kill $WD_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null' EXIT
for i in $(seq 1 $((READY_MIN_DEFAULT * 6))); do
  curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/models" | grep -q "\"$SERVED\"" && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vllm exited"; tail -40 "$LOG/vllm.log"; exit 1; }
  sleep 10
done
.venv/bin/python scripts/vllm_smoke.py --model "$SERVED" --checks "$CHECKS" --base "$BASE" --max-tokens "$SMOKE_MAX_TOKENS" > "$LOG/smoke.txt" 2>&1 || { echo "vllm smoke failed"; exit 1; }
fi
export LLM_MODEL=$SERVED LLM_BASE_URL=$BASE LLM_API_KEY=$VLLM_API_KEY
UARGS='{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "cache_control_injection_points": [{"location": "message", "index": -1}]}'
ev() {  # ev <jobs dir> <k> <seed> <tasks...>   (settings = the v9 h0 rows: bm25, max-steps 200, action-timeout 1800)
  local d=$1 k=$2 s=$3; shift 3
  "$TAU_PY" "$X/rt/run_eval.py" --workspace "$X/ws_h0" --agent-config code_agent.yaml --jobs-dir "$d" -k "$k" \
    --n-concurrent 16 --retrieval-config bm25 --seed "$s" --max-steps 200 --action-timeout 1800 \
    --user-llm anthropic/claude-haiku-5-5 --user-llm-args "$UARGS" --tasks "$@"
}
if [ "$MODE" = smoke ]; then
  python3 - <<'P' > "$X/run/smoke_cfg.json"
import json, random
random.seed(9998); s = [random.randint(0, 1000000) for _ in range(3)]
print(json.dumps({"assign": {f"task_075|{x}": a for x, a in zip(s, ["A0", "B", "F"])}}))
P
  export TAU3_PRESENT=@$X/run/smoke_cfg.json
  D=$X/run/smoke_$SLURM_JOB_ID
  ev "$D" 3 9998 task_075
  .venv/bin/python "$X/smoke_check.py" "$D" && touch "$X/run/smoke_ok_$SLURM_JOB_ID"
  exit 0
fi
# main, step 0: Qwen smoke gate (3 trials of task_075, one per arm); stop unless smoke_check passes
python3 - <<'P' > "$X/run/smoke_cfg.json"
import json, random
random.seed(9998); s = [random.randint(0, 1000000) for _ in range(3)]
print(json.dumps({"assign": {f"task_075|{x}": a for x, a in zip(s, ["A0", "B", "F"])}}))
P
if ! ls "$X"/run/smokeQ_ok_* >/dev/null 2>&1; then
  TAU3_PRESENT=@$X/run/smoke_cfg.json ev "$X/run/smokeQ_$SLURM_JOB_ID" 3 9998 task_075
  .venv/bin/python "$X/smoke_check.py" "$X/run/smokeQ_$SLURM_JOB_ID" || { echo "STOP: Qwen smoke failed"; exit 1; }
  touch "$X/run/smokeQ_ok_$SLURM_JOB_ID"
fi
# main: cost watchdog ($2 on tau2 user_cost over run/main*), then run 1 (task_075 x 60) and run 2 (task_057 x 16)
export TAU3_PRESENT=@$X/present_cfg.json
( while sleep 300; do
    usd=$(python3 -c "
import json,glob
t=0
for p in glob.glob('$X/run/main*/**/tau2/results.json', recursive=True):
    try: t+=sum(float(s.get('user_cost') or 0) for s in json.load(open(p)).get('simulations') or [])
    except Exception: pass
print(round(t,3))")
    echo "$(date +%H:%M) user_cost \$$usd" >> "$X/run/cost_$SLURM_JOB_ID.log"
    if python3 -c "import sys; sys.exit(0 if $usd > 2.0 else 1)"; then
      echo "COST STOP at \$$usd" >> "$X/run/cost_$SLURM_JOB_ID.log"; touch "$X/run/STOPPED_COST"
      pkill -TERM -u "$USER" -f "$X/rt/run_eval.py"; exit 0
    fi
  done ) &
WD_PID=$!
[ -f "$X/run/STOPPED_COST" ] && { echo "cost stop present"; exit 0; }
ev "$X/run/main1" 60 1216 task_075
[ -f "$X/run/STOPPED_COST" ] && exit 0
ev "$X/run/main2" 16 1217 task_057
echo "done $(date)"
