#!/bin/bash
# Rerun each H² arm's final (adopted) harness on its own task, k=4, seed 301 (docs/harness2_tau3_pilot_prereg.md,
# "final harness rerun"). Runs inside a vLLM job (pbs/tau3_vllm.pbs MODE=h2rerun). Resumable: <out>/done.
#   RUNS_TSV rows: arm  task  label  workspace  outdir      PAR parallel run_eval processes, each --n-concurrent PER.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
: "${TAU:?}" "${USER_ARGS:?}"
TSV=${RUNS_TSV:-experiments/h2t3-final-rerun/runs.tsv}; PAR=${PAR:-4}; PER=${PER:-4}; K=${K:-4}; SEED=${SEED:-301}
one() {
  local arm=$1 t=$2 lab=$3 ws=$4 d=$5
  [ -f "$d/done" ] && { echo "skip $arm $t"; return 0; }
  .venv/bin/python scripts/he_hostexec_guard.py "$ws" > /dev/null || { echo "guard failed $ws"; return 1; }
  [ -d "$d" ] && mv "$d" "$d.partial-$(date +%s)"; mkdir -p "$d"
  "$TAU/.venv/bin/python" scripts/tau3/run_eval.py --workspace "$ws" --jobs-dir "$d/jobs" --tasks "$t" \
      -k "$K" --n-concurrent "$PER" --retrieval-config bm25 --seed "$SEED" --user-llm-args "$USER_ARGS" 2>&1 \
      | grep -v -E '\| DEBUG ' > "$d/run_eval.log"; local rc=${PIPESTATUS[0]}
  echo "eval $arm $t exit=$rc $(date +%H:%M)"; [ "$rc" = "0" ] && touch "$d/done"; return $rc
}
while IFS=$'\t' read -r a t l w d; do
  [ -z "$d" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  one "$a" "$t" "$l" "$w" "$d" &
done < "$TSV"
wait
n=$(awk -F'\t' 'NF==5{print $5}' "$TSV" | while read d; do [ -f "$d/done" ] && echo; done | wc -l)
echo "h2rerun end: $n/$(awk 'NF' "$TSV" | wc -l) done $(date)"
