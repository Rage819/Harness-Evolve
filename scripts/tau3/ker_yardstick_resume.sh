#!/bin/bash
# COPY of scripts/tau3/ker_yardstick.sh (running jobs use the original) for the known-effect-retention v2 yardstick
# continuation after walltime. Only change: a not-done row whose dir already holds a job dir with tau2/results.json
# is resumed in place (scripts/tau3/run_eval_resume.py, tau2 --auto-resume: same per-trial seeds, only the missing
# trials run) instead of being moved to .partial-* and restarted from scratch. Optional 7th TSV column = seed for that
# row (v1 ker rows 306, v2 rows 307); default $SEED.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
: "${TAU:?}" "${USER_ARGS:?}" "${RUNS_TSV:?}"
TSV=$RUNS_TSV; PAR=${PAR:-8}; PER=${PER:-2}; SEED=${SEED:?}
one() {
  local arm=$1 t=$2 lab=$3 ws=$4 d=$5 k=$6 SEED=${7:-$SEED}
  [ -f "$d/done" ] && { echo "skip $arm $t"; return 0; }
  .venv/bin/python scripts/he_hostexec_guard.py "$ws" > /dev/null || { echo "guard failed $ws"; return 1; }
  local jd; jd=$(ls -d "$d"/jobs/*/ 2>/dev/null | while read x; do [ -f "$x/tau2/results.json" ] && echo "$x"; done | tail -1)
  local how=fresh rc
  if [ -n "$jd" ]; then
    how=resume
    "$TAU/.venv/bin/python" scripts/tau3/run_eval_resume.py --resume-job-dir "$jd" --workspace "$ws" --tasks "$t" \
        -k "$k" --n-concurrent "$PER" --retrieval-config bm25 --seed "$SEED" --user-llm-args "$USER_ARGS" 2>&1 \
        | grep -v -E '\| DEBUG ' >> "$d/run_eval.log"; rc=${PIPESTATUS[0]}
  else
    [ -d "$d" ] && mv "$d" "$d.partial-$(date +%s)"; mkdir -p "$d"
    "$TAU/.venv/bin/python" scripts/tau3/run_eval.py --workspace "$ws" --jobs-dir "$d/jobs" --tasks "$t" \
        -k "$k" --n-concurrent "$PER" --retrieval-config bm25 --seed "$SEED" --user-llm-args "$USER_ARGS" 2>&1 \
        | grep -v -E '\| DEBUG ' > "$d/run_eval.log"; rc=${PIPESTATUS[0]}
  fi
  echo "eval $arm $t k=$k seed=$SEED $how exit=$rc $(date +%H:%M)"; [ "$rc" = "0" ] && touch "$d/done"; return $rc
}
while IFS=$'\t' read -r a t l w d k s; do
  [ -z "$k" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  one "$a" "$t" "$l" "$w" "$d" "$k" "$s" &
done < "$TSV"
wait
n=$(awk -F'\t' 'NF>=6{print $5}' "$TSV" | while read d; do [ -f "$d/done" ] && echo; done | wc -l)
echo "keryard end: $n/$(awk 'NF' "$TSV" | wc -l) done $(date)"
