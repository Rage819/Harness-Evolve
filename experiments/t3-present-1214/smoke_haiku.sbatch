#!/bin/bash
#SBATCH --account=aicloud-testgroup
#SBATCH --partition=ioqueue
#SBATCH --job-name=t3present_smokeH
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/pbs/logs/%x-%j.out
# Plumbing smoke of the presentation rewrite with Claude Haiku 5.5 as the executor (Anthropic OpenAI-compatible endpoint,
# as configs/experiments/he-tau3-bank-plumbing-test.yaml). No GPU. task_090 x 4 trials, one per arm; then smoke_check.py.
# Not an experiment: Qwen-specific behaviour is re-checked by a 4-trial Qwen smoke at the start of the main job.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
X=$HE/experiments/t3-present-1214
TAU_PY=/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/.venv/bin/python
cd "$HE"
set -a; . "$HE/.env"; set +a
unset OPENAI_API_KEY TAU3_ARG_REPLACE TAU3_NATIVE_SEEDS
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TAU3_NEXAU_PYTHON=/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host/bin/python
export LLM_MODEL=claude-haiku-5-5 LLM_BASE_URL=https://api.anthropic.com/v1/ LLM_API_KEY="$ANTHROPIC_API_KEY"
mkdir -p "$X/run"
python3 - <<'P' > "$X/run/smoke_cfg.json"
import json, random
random.seed(9999); s = [random.randint(0, 1000000) for _ in range(4)]
print(json.dumps({"assign": {f"task_090|{x}": a for x, a in zip(s, ["A0", "B", "D", "F"])}}))
P
export TAU3_PRESENT=@$X/run/smoke_cfg.json
D=$X/run/smokeH_$SLURM_JOB_ID
UARGS='{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "cache_control_injection_points": [{"location": "message", "index": -1}]}'
"$TAU_PY" "$X/rt/run_eval.py" --workspace "$X/ws_h0" --agent-config code_agent.yaml --jobs-dir "$D" -k 4 \
  --n-concurrent 4 --retrieval-config bm25 --seed 9999 --max-steps 200 --action-timeout 1800 \
  --user-llm anthropic/claude-haiku-5-5 --user-llm-args "$UARGS" --tasks task_090
.venv/bin/python "$X/smoke_check.py" "$D" && touch "$X/run/smokeH_ok_$SLURM_JOB_ID"
python3 - "$D" <<'P'
import json, glob, sys
u = a = 0
for p in glob.glob(sys.argv[1] + '/*/tau2/results.json'):
    for s in json.load(open(p)).get('simulations') or []:
        u += float(s.get('user_cost') or 0); a += float(s.get('agent_cost') or 0)
print(f'user_cost ${u:.3f}  agent_cost (tau2 view, may be 0 for the bridge) ${a:.3f}')
P
for t in "$D"/*/task_*__*/agent; do python3 -c "
import json,sys;c=json.load(open('$t/nexau_in_memory_tracer.cleaned.json'));print('$t'.split('/')[-2],'executor tokens',c.get('total_tokens'))" 2>/dev/null; done
