#!/bin/bash
# Harness² OFF-arm A/A replicate: the original OFF arm of experiments/h2t3-30t-s300-med rerun independently with
# identical inputs (loops/harness2_tau3/run_force.py --aa-off, arm aa_off), each task in its own stream, then the
# k=4 seed-301 rerun of every adopted final harness (scripts/tau3/h2_final_rerun.sh) in the same job.
# Inside a vLLM job (pbs/tau3_vllm.pbs MODE=h2aa) LLM_BASE_URL / LLM_MODEL / LLM_API_KEY, TAU, USER_ARGS are set.
# Optional variables:
#   OUT=$HE/experiments/h2t3-off-aa   TASKS="t1 t2 ..." (colon or space; default the 15 label-valid h0 p>0.1 tasks)
#   ORIG=$HE/experiments/h2t3-30t-s300-med (base_harness/ and source/ copied)
#   BASE1_FROM=$HE/experiments/h0-orion-rep/s300/jobs/2026-11-23__11-39-28
#   SEED=300 CONC=16 MAX_USD=2.4 SESSION_USD=0.60 IMPROVER=haiku IMPROVER_EFFORT=medium EXECUTOR=real
#   RERUN=1 RERUN_K=4 RERUN_SEED=301 PAR=4 PER=4
# Resume: rerun with the same OUT. Log: $OUT/arm_aa_off.log.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
cd "$HE"
PY=$HE/.venv/bin/python
OUT=${OUT:-$HE/experiments/h2t3-off-aa}
ORIG=${ORIG:-$HE/experiments/h2t3-30t-s300-med}
BASE1_FROM=${BASE1_FROM:-$HE/experiments/h0-orion-rep/s300/jobs/2026-11-23__11-39-28}
SEED=${SEED:-300}; CONC=${CONC:-16}; MAX_USD=${MAX_USD:-2.4}; SESSION_USD=${SESSION_USD:-0.60}
IMPROVER=${IMPROVER:-haiku}; IMPROVER_EFFORT=${IMPROVER_EFFORT:-medium}; EXECUTOR=${EXECUTOR:-real}
TASKS=${TASKS:-"task_001 task_002 task_004 task_005 task_006 task_008 task_017 task_028 task_044 task_050 task_081 task_090 task_093 task_095 task_101"}
TASKS=${TASKS//:/ }
ARGS=(--aa-off --tasks $TASKS --base-from "$ORIG"
      --seed "$SEED" --improver "$IMPROVER" --improver-effort "$IMPROVER_EFFORT" --executor "$EXECUTOR"
      --out "$OUT" --max-usd "$MAX_USD" --session-usd-cap "$SESSION_USD" --rollout-slots "$CONC"
      --base1-from "$BASE1_FROM" --rerun-tsv "$OUT/runs.tsv" --rerun-dir "$OUT/rerun")
if [ "$EXECUTOR" = "real" ]; then
  for v in LLM_BASE_URL LLM_MODEL LLM_API_KEY; do
    [ -n "${!v:-}" ] || { echo "h2_aa: $v is not set (start vLLM and export it first)"; exit 1; }
  done
fi
"$PY" scripts/he_hostexec_guard.py "$HE/experiments/he-tau3-e2e-loop/runs/iteration_001/input/workspace" \
  || { echo "h2_aa: host-exec guard failed on the seed workspace"; exit 1; }
mkdir -p "$OUT"
echo "h2_aa start $(date)  OUT=$OUT ORIG=$ORIG SEED=$SEED CONC=$CONC MAX_USD=$MAX_USD SESSION_USD=$SESSION_USD IMPROVER=$IMPROVER EFFORT=$IMPROVER_EFFORT EXECUTOR=$EXECUTOR TASKS=$TASKS"
"$PY" loops/harness2_tau3/run_force.py "${ARGS[@]}" >> "$OUT/arm_aa_off.log" 2>&1; R1=$?
echo "h2_aa loop end $(date)  exit=$R1"
grep -h -E "^\s+\[aa_off\]" "$OUT/arm_aa_off.log" | tail -20
cat "$OUT/spend/BUDGET_EXCEEDED" 2>/dev/null && echo "  ^ budget cap reached: unfinished tasks resume on rerun"
R2=0
if [ "${RERUN:-1}" = "1" ] && [ -s "$OUT/runs.tsv" ]; then
  echo "h2_aa rerun: $(wc -l < "$OUT/runs.tsv") final harnesses, K=${RERUN_K:-4} SEED=${RERUN_SEED:-301}"
  RUNS_TSV="$OUT/runs.tsv" K="${RERUN_K:-4}" SEED="${RERUN_SEED:-301}" PAR="${PAR:-4}" PER="${PER:-4}" \
    bash scripts/tau3/h2_final_rerun.sh; R2=$?
fi
echo "h2_aa end $(date)  loop exit=$R1  rerun exit=$R2"
[ "$R1" = 0 ] && [ "$R2" = 0 ]
