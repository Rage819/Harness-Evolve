#!/bin/bash
# v3 (sequential, core task first; v2 parallel thrashed KV cache). Main run inside job 252288 (SWE v9 loop frozen with SIGSTOP, user decision 12-14): uses that job's vLLM (same profile
# qwen38-27b-bf16-tp1, Qwen3.8-27B, max_num_seqs 32 instead of 16). Body = the MODE=main part of run.sbatch (frozen),
# without starting vLLM. usage: srun --overlap --jobid 252288 bash run_overlap.sh
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
X=$HE/experiments/t3-present-1214
TAU_PY=/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/.venv/bin/python
JID=ovl3_252288
cd "$HE"
[ -f "$X/GO" ] && [ "$(cat "$X/GO")" = "$(sha256sum "$X/FROZEN.sha256" | cut -d' ' -f1)" ] || { echo "main not released"; exit 0; }
( cd "$X" && sha256sum -c --quiet FROZEN.sha256 ) || { echo "frozen files changed"; exit 1; }
set -a; . "$HE/.env"; set +a
unset LLM_MODEL LLM_BASE_URL LLM_API_KEY OPENAI_API_KEY TAU3_ARG_REPLACE TAU3_NATIVE_SEEDS
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TAU3_NEXAU_PYTHON=/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host/bin/python
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export LLM_MODEL=qwen3.8-27b LLM_BASE_URL=http://127.0.0.1:42485/v1 LLM_API_KEY=$(cat "$X/run/.vkey")
curl -sf -H "Authorization: Bearer $LLM_API_KEY" "$LLM_BASE_URL/models" | grep -q '"qwen3.8-27b"' || { echo "vLLM not reachable"; exit 1; }
UARGS='{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "cache_control_injection_points": [{"location": "message", "index": -1}]}'
ev() {
  local d=$1 k=$2 s=$3; shift 3
  "$TAU_PY" "$X/rt/run_eval.py" --workspace "$X/ws_h0" --agent-config code_agent.yaml --jobs-dir "$d" -k "$k" \
    --n-concurrent 16 --retrieval-config bm25 --seed "$s" --max-steps 200 --action-timeout 1800 \
    --user-llm anthropic/claude-haiku-5-5 --user-llm-args "$UARGS" --tasks "$@"
}
python3 - <<'P' > "$X/run/smoke_cfg.json"
import json, random
random.seed(9999); s = [random.randint(0, 1000000) for _ in range(4)]
print(json.dumps({"assign": {f"task_090|{x}": a for x, a in zip(s, ["A0", "B", "D", "F"])}}))
P
if ! ls "$X"/run/smokeQ_ok_* >/dev/null 2>&1; then
  TAU3_PRESENT=@$X/run/smoke_cfg.json ev "$X/run/smokeQ_$JID" 4 9999 task_090
  "$HE/.venv/bin/python" "$X/smoke_check.py" "$X/run/smokeQ_$JID" || { echo "STOP: Qwen smoke failed"; exit 1; }
  touch "$X/run/smokeQ_ok_$JID"
fi
export TAU3_PRESENT=@$X/present_cfg.json
( while sleep 300; do
    usd=$(python3 -c "
import json,glob
t=0
for p in glob.glob('$X/run/main*/**/tau2/results.json', recursive=True):
    try: t+=sum(float(s.get('user_cost') or 0) for s in json.load(open(p)).get('simulations') or [])
    except Exception: pass
print(round(t,3))")
    echo "$(date +%H:%M) user_cost \$$usd" >> "$X/run/cost_$JID.log"
    if python3 -c "import sys; sys.exit(0 if $usd > 3.0 else 1)"; then
      echo "COST STOP at \$$usd" >> "$X/run/cost_$JID.log"; touch "$X/run/STOPPED_COST"
      pkill -TERM -u "$USER" -f "$X/rt/run_eval.py"; exit 0
    fi
  done ) &
WD_PID=$!
trap 'kill $WD_PID 2>/dev/null' EXIT
[ -f "$X/run/STOPPED_COST" ] && { echo "cost stop present"; exit 0; }
# DEVIATIONS.md #3: 32 sessions overflowed the KV cache (prefix-cache hit 7%), so back to 16 sessions, core task first
ev "$X/run/main1" 112 1214 task_090
[ -f "$X/run/STOPPED_COST" ] && exit 0
ev "$X/run/main2" 12 1215 task_079 task_080 task_086 task_092 task_091
echo "done $(date)"
