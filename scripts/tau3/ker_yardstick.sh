#!/bin/bash
# Known-effect retention yardstick (docs/known_effect_retention_prereg.md §2). Copy of h2_final_rerun.sh with one
# change: a 6th TSV column = k for that row (bundle k=6, h0 k=4 in the same job). Runs inside a vLLM job
# (pbs/ker_vllm.pbs). Resumable: <out>/done.
#   RUNS_TSV rows: arm  task  label  workspace  outdir  k      PAR parallel run_eval processes, each --n-concurrent PER.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
: "${TAU:?}" "${USER_ARGS:?}" "${RUNS_TSV:?}"
TSV=$RUNS_TSV; PAR=${PAR:-8}; PER=${PER:-2}; SEED=${SEED:?}
one() {
  local arm=$1 t=$2 lab=$3 ws=$4 d=$5 k=$6
  [ -f "$d/done" ] && { echo "skip $arm $t"; return 0; }
  .venv/bin/python scripts/he_hostexec_guard.py "$ws" > /dev/null || { echo "guard failed $ws"; return 1; }
  [ -d "$d" ] && mv "$d" "$d.partial-$(date +%s)"; mkdir -p "$d"
  "$TAU/.venv/bin/python" scripts/tau3/run_eval.py --workspace "$ws" --jobs-dir "$d/jobs" --tasks "$t" \
      -k "$k" --n-concurrent "$PER" --retrieval-config bm25 --seed "$SEED" --user-llm-args "$USER_ARGS" 2>&1 \
      | grep -v -E '\| DEBUG ' > "$d/run_eval.log"; local rc=${PIPESTATUS[0]}
  echo "eval $arm $t k=$k exit=$rc $(date +%H:%M)"; [ "$rc" = "0" ] && touch "$d/done"; return $rc
}
while IFS=$'\t' read -r a t l w d k; do
  [ -z "$k" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  one "$a" "$t" "$l" "$w" "$d" "$k" &
done < "$TSV"
wait
n=$(awk -F'\t' 'NF==6{print $5}' "$TSV" | while read d; do [ -f "$d/done" ] && echo; done | wc -l)
echo "keryard end: $n/$(awk 'NF' "$TSV" | wc -l) done $(date)"
