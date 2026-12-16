#!/bin/bash
# Harness² (k=1, parallel mode) on tau3 banking_knowledge: library ON and library OFF arms, run concurrently.
# Assumes the executor vLLM server is already up and exported:
#   LLM_BASE_URL  LLM_MODEL  LLM_API_KEY      (the job script sets these, as pbs/tau3_vllm.pbs MODE=h0rep does)
# ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL come from the repo .env (user simulator + improver); the shell wins.
# Optional variables:
#   OUT=<root>      default $HE/experiments/h2t3-pilot-s$SEED  (both arms share it: rollout cache, spend ledger)
#   SEED=300        stream assignment, within-stream order and the tau2 --seed of every rollout
#   STREAMS=2       G
#   TASKS="task_002 task_028 task_044 task_081 task_090 task_101 task_070 task_083"
#   CONC=16         rollouts in flight across BOTH arms (cross-process slot limit; the vLLM allows 16)
#   MAX_USD=2.4     abort cap on improver + user-sim spend (both arms together)
#   SESSION_USD=0.30  per improver session cap
#   IMPROVER=haiku  (or executor: the improver runs on the same vLLM, unpriced)
#   DRY=1           print the plan and the cost estimate only
# Resume: rerun with the same OUT/SEED/TASKS. Logs: $OUT/arm_on.log, $OUT/arm_off.log.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
cd "$HE"
SEED=${SEED:-300}
STREAMS=${STREAMS:-2}
PY=$HE/.venv/bin/python
if [ -n "${TASKS_FILE:-}" ]; then
  TASKS=$("$PY" -c "import sys, yaml; d = yaml.safe_load(open(sys.argv[1])); print(' '.join(d['task_names'] if isinstance(d, dict) and 'task_names' in d else (d if isinstance(d, list) else str(d).split())))" "$TASKS_FILE")
else
  TASKS=${TASKS:-"task_002 task_028 task_044 task_081 task_090 task_101 task_070 task_083"}
  TASKS=${TASKS//:/ }
fi
CONC=${CONC:-16}
MAX_USD=${MAX_USD:-2.4}
SESSION_USD=${SESSION_USD:-0.30}
IMPROVER=${IMPROVER:-haiku}
IMPROVER_EFFORT=${IMPROVER_EFFORT:-medium}
BASE1_FROM=${BASE1_FROM:-}
RUN_OFF=${RUN_OFF:-1}
OUT=${OUT:-$HE/experiments/h2t3-pilot-s$SEED}
ARGS=(--tasks $TASKS --streams "$STREAMS" --seed "$SEED" --improver "$IMPROVER" --improver-effort "$IMPROVER_EFFORT"
      --executor real --out "$OUT" --max-usd "$MAX_USD" --session-usd-cap "$SESSION_USD" --rollout-slots "$CONC")
[ -n "$BASE1_FROM" ] && ARGS+=(--base1-from "$BASE1_FROM")
if [ "${DRY:-0}" = "1" ]; then
  "$PY" loops/harness2_tau3/run.py "${ARGS[@]}" --library on --dry-run; exit $?
fi
for v in LLM_BASE_URL LLM_MODEL LLM_API_KEY; do
  [ -n "${!v:-}" ] || { echo "h2_pilot: $v is not set (start vLLM and export it first)"; exit 1; }
done
"$PY" scripts/he_hostexec_guard.py "$HE/experiments/he-tau3-e2e-loop/runs/iteration_001/input/workspace" \
  || { echo "h2_pilot: host-exec guard failed on the seed workspace"; exit 1; }
mkdir -p "$OUT"
echo "h2_pilot start $(date)  OUT=$OUT SEED=$SEED STREAMS=$STREAMS CONC=$CONC MAX_USD=$MAX_USD IMPROVER=$IMPROVER EFFORT=$IMPROVER_EFFORT RUN_OFF=$RUN_OFF BASE1_FROM=$BASE1_FROM"
[ "${RUN_ON:-1}" = "1" ] && "$PY" loops/harness2_tau3/run.py "${ARGS[@]}" --library on --dry-run > "$OUT/plan.json"
if [ "${RUN_ON:-1}" = "1" ]; then   # RUN_ON=0: add an arm to a finished run (e.g. OFF after a 30-task ON stream)
  "$PY" loops/harness2_tau3/run.py "${ARGS[@]}" --library on  > "$OUT/arm_on.log"  2>&1 & P1=$!
else
  true & P1=$!
fi
R2=0
if [ "$RUN_OFF" = "1" ]; then
  OFFX=(); [ "${PAIR:-1}" = "1" ] && OFFX=(--pair-after-on)   # v2: OFF task waits for the same ON task
  "$PY" loops/harness2_tau3/run.py "${ARGS[@]}" --library off "${OFFX[@]}" >> "$OUT/arm_off.log" 2>&1 & P2=$!
  wait $P1; R1=$?; wait $P2; R2=$?
else
  wait $P1; R1=$?
fi
echo "h2_pilot end $(date)  on exit=$R1  off exit=$R2"
grep -h -E "^\s+\[(on|off)/" "$OUT"/arm_*.log 2>/dev/null | tail -40
cat "$OUT/spend/BUDGET_EXCEEDED" 2>/dev/null && echo "  ^ budget cap reached: unfinished tasks resume on rerun"
[ "$R1" = 0 ] && [ "$R2" = 0 ]
