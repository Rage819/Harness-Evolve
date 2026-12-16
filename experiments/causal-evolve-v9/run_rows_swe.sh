#!/bin/bash
# [swe 12-10] COPY of run_rows.sh (AppWorld); [12-10 review] one wave per row (trial slots), exit 4 = deadline; rows run by bench_swe.py run-row (harbor_local, V2 replay grading); WAVE_MIN default 60 (an SWE run takes up to the 50 min agent budget + grading).
# [causal-evolve-v6-aw] COPY 2026-12-10 of experiments/causal-evolve-v6/run_rows.sh: X -> causal-evolve-v6-aw, rows run by
# bench_swe.py run-row (scripts/appworld/run_eval.py); the ledger checks only the Haiku stages (no user simulator);
# WAVE_MIN default 8 (an AppWorld rollout takes ~2-5 min).
# [causal-evolve-v6] COPY 2026-12-09 of experiments/causal-evolve-v33-t3/run_rows.sh (untouched): X -> experiments/causal-evolve-v6.
# [causal-evolve-v31-t3] COPY 2026-12-02 of experiments/causal-evolve-t3h/run_rows.sh (untouched): paths -> experiments/causal-evolve-v33-t3, Slurm job names cevo31_t3*.
# Causal-evolve loop on τ³-Banking (experiments/causal-evolve-v33-t3/README.md): run the rows of one TSV on this job's vLLM.
# = experiments/causal-evolve/run_rows.sh (AB, frozen) with the τ³ differences (PORT_NOTES.md "Runner"):
#   [SWE 12-10] a not-done row is RESUMED trial by trial (bench_swe: jobs/t<j>, harbor resume), not rerun whole.
#   - rows have 6 columns: arm  task  workspace  dir  k  seed (tau2 --seed of the row, fixed by loop.py);
#   - one row = `bench_swe.py run-row` (guard -> AHE's τ³ command (_build_tau3_cmd on he-tau3-loop-s730, task / k /
#     n_concurrent / seed set) -> complete = job result.json finished_at and k trials -> <dir>/done); a not-done row is
#     moved to <dir>.partial-<epoch> and rerun whole (its paid simulations stay counted by the ledger);
#   - cost cap (the user simulator calls Haiku): before each row `bench_swe.py ledger --check launch` (spent + est x (runs
#     in flight + this row) <= cap of the TSV's scope: loop rows -> haiku.total_cap together with the stages' Haiku,
#     final rows -> usersim.final_cap); once it fails no row is started and the script exits 3. A watchdog runs
#     `--check hard` every WATCH_S seconds (120) and stops the running rows (SIGTERM to run-row, which ends its tau2
#     process group) once spent >= cap; exit 3.
# Env: RUNS_TSV (required), CFG (config, required for the ledger), PAR (16 rows at a time), PER (1 simulation per row at a time),
#      DEADLINE (epoch s, optional): no row starts unless ceil(k/PER) * WAVE_MIN (30) minutes remain;
#      ROW_CMD (tests only: replaces the run-row call; gets the 6 row fields).
# STOP file experiments/causal-evolve-v33-t3/STOP: no new row is started.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
X=$HE/experiments/causal-evolve-v9; PY=$HE/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
: "${RUNS_TSV:?}" "${CFG:?}"
TSV=$RUNS_TSV; PAR=${PAR:-16}; PER=${PER:-1}; WATCH_S=${WATCH_S:-120}
ROW_CMD=${ROW_CMD:-}
ROW_NAME=$( [ -n "$ROW_CMD" ] && basename "$ROW_CMD" || echo "bench_swe.py run-row")
one() {
  if [ -n "$ROW_CMD" ]; then bash "$ROW_CMD" "$@"; return $?; fi
  "$PY" "$X/bench_swe.py" run-row "$1" "$2" "$3" "$4" "$5" "$6" --per "$PER"
}
MAIN=$$
CF="$(dirname "$TSV")/.cost_stop_$$"   # watchdog -> main loop flag (removed at the end)
( while sleep "$WATCH_S"; do
    kill -0 $MAIN 2>/dev/null || exit 0
    if ! "$PY" "$X/bench_swe.py" ledger --config "$CFG" --check hard --tsv "$TSV"; then
      echo "watchdog: cost cap reached, stopping rows $(date)"; echo 1 > "$CF"
      # rows run as `one ... &` subshells of this script; their child is run-row (python), which ends its tau2 group
      for p in $(pgrep -P $MAIN); do pkill -TERM -P "$p" -f "bench_swe.py run-row|$ROW_NAME" 2>/dev/null; done
      exit 0
    fi
  done ) &
WD=$!
cost=0; dl=0
while IFS=$'\t' read -r a t w d k s; do
  [ -z "${s:-}" ] && continue
  [ -f "$d/done" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$((PAR + 1))" ]; do wait -n; done   # +1: the watchdog
  [ -s "$CF" ] && { cost=1; break; }
  [ -f "$X/STOP" ] && { echo "STOP file: no new rows $(date)"; break; }
  # [12-10 review] SWE: a row's trials run in parallel inside the job's 12 trial slots (bench_swe.acquire_slot), so a
  # row needs one wave, not ceil(k/PER) waves; stopping on the deadline is reported with exit 4 (not a failure).
  if [ -n "${DEADLINE:-}" ] && [ $(( $(date +%s) + ${WAVE_MIN:-60} * 60 )) -gt "$DEADLINE" ]; then
    echo "DEADLINE: no new rows (next: $a $t k=$k) $(date)"; dl=1; break
  fi
  "$PY" "$X/bench_swe.py" ledger --config "$CFG" --check launch --tsv "$TSV" --k "$k" || { cost=1; break; }
  one "$a" "$t" "$w" "$d" "$k" "$s" &
  sleep 2
done < "$TSV"
while [ "$(jobs -rp | wc -l)" -gt 1 ]; do wait -n; done
kill $WD 2>/dev/null
[ -s "$CF" ] && cost=1
rm -f -- "${CF:?}"
n=$(awk -F'\t' 'NF>=6{print $4}' "$TSV" | while read -r d; do [ -f "$d/done" ] && echo; done | wc -l)
echo "cevo-t3 end: $n/$(awk 'NF' "$TSV" | wc -l) rows done, cost_stop=$cost $(date)"
"$PY" "$X/bench_swe.py" ledger --config "$CFG" | tr '\n' ' '; echo
[ "$cost" = "1" ] && exit 3
[ "$dl" = "1" ] && exit 4
exit 0
