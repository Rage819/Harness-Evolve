#!/bin/bash
# [swe 12-10] COPY of run_seed.sh (AppWorld); [12-10 review] rows exit 4 (deadline) -> clean stop, no failure count; CFG default configs/swe_s1.json, rows by run_rows_swe.sh, ledger by bench_swe.py, WAVE_MIN default 60.
# [causal-evolve-v6-aw] COPY 2026-12-10 of experiments/causal-evolve-v6/run_seed.sh: X -> causal-evolve-v6-aw, CFG default
# configs/swe_s1.json, bench_swe.py ledger, WAVE_MIN default 8 (AppWorld rollouts ~2-5 min).
# [causal-evolve-v6] COPY 2026-12-09 of experiments/causal-evolve-v33-t3/run_seed.sh (untouched): X -> causal-evolve-v6; CFG
# default configs/swe_s1.json; at all_done: loop.py status instead of analyze.py (final rows are loop stages in v6).
# [causal-evolve-v31-t3] COPY 2026-12-02 of experiments/causal-evolve-t3h/run_seed.sh (untouched): paths -> experiments/causal-evolve-v33-t3, Slurm job names cevo31_t3*.
# τ³ PORT (experiments/causal-evolve-v33-t3/PORT_NOTES.md "Runner") of experiments/causal-evolve/run_seed.sh (frozen).
# Differences: directory; CFG default config_v31.json (v3; t3h: config_seedH.json); CFG is passed to run_rows_swe.sh (its cost ledger); a rows file
# that stops on the cost cap (run_rows_swe.sh exit 3) -> state/STOPPED_COST, exit 3, like a stage's cap (the cap covers the
# stages' Haiku and the user simulator); spent() shows both; WAVE_MIN default 30 (τ³ conversations are longer).
# Original header:
# Single-job seed runner of the plugin loop on AutomationBench (experiments/causal-evolve/README.md "Seed runner").
# Pattern: experiments/chain2-online-seedA/run_seed.sh + slurm/chain2_vllm.sbatch (read only, not modified). Runs inside
# a vLLM job (cevo_seed_vllm.sh, which exports LLM_MODEL / LLM_BASE_URL / LLM_API_KEY of this job's vLLM):
#   loop:  `loop.py where`  ->  all done: write the analysis, touch state/all.done, exit 0
#                           ->  final rows with final_external (config): write state/SUBMIT_FINAL, log
#                               "SUBMIT FINAL", exit 0 (the rows files run as plain cevo.sbatch jobs; then
#                               `loop.py next` = final_collect, or this runner again, finishes)
#                           ->  GPU barrier: run each rows file (round rows / gate rows / final rows) on this vLLM with
#                               run_rows_swe.sh (the same runner as a plab job; DEADLINE = job end - MARGIN_MIN), then loop
#                           ->  otherwise: `loop.py next` (exactly one CPU / Haiku stage), then loop
# Stops: STOP file (experiments/causal-evolve-v33-t3/STOP for every job of this directory, or <out>/STOP for this seed only) -> exit 0;
#        time (job end from squeue, or TOTAL_H hours over all jobs of this seed, minus MARGIN_MIN) -> exit 0;
#        Haiku cost cap (loop.py exit 3) -> state/STOPPED_COST, exit 3;  the same step failing twice -> state/STOPPED_ERROR,
#        exit 4;  any other failure -> exit 1 (the afterany follow-up job retries it once more).
# Resumable: every stage is marked done in <out>/round_XX/.done_<stage>; a plugin-changing stage restores its input
# snapshot when rerun; run_rows_swe.sh skips finished rows and reruns a not-finished row whole. Logs (timestamped, per stage):
# <out>/logs/driver.log, loop_stdout.log, rows_<round>_<stage>.log. Keys: .env is sourced only in the subshell of a
# `loop.py next` call (never into the executor runs; nothing is printed).
# Env: CFG (default experiments/causal-evolve/config.json), JOB_END (epoch; default now + 100 h), TOTAL_H (optional),
#      MARGIN_MIN (10), CPU_MIN (15: a Haiku stage starts only with this much time left), WAVE_MIN (20: minutes per
#      ceil(k/PER) wave of a row, as in run_rows_swe.sh), PAR / PER (run_rows_swe.sh, default 16 / 1), ROWS_CMD (tests only).
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
X=$HE/experiments/causal-evolve-v9; PY=$HE/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
CFG=${CFG:-$X/configs/swe_rb_v9.json}   # 12-10 default = SWE-rebench
OUT=$($PY -c "import sys; sys.path.insert(0, '$X'); import loop; print(loop.load_config('$CFG')['out'])") || { echo "bad config $CFG"; exit 1; }
SD=$OUT/state; mkdir -p "$SD" "$OUT/logs"
python3 experiments/swe-common/bench.py stamp "$OUT" || exit 1   # 12-10: SWE_BENCH pro2|rebench; a run never switches benchmark
ROUND_RUNS=$($PY -c "import json, sys; c = json.load(open(sys.argv[1])); print(int(c['n_tasks']) * int(c['train_k']))" "$CFG")
# [v6] one driver per seed: a heartbeat lock (touched every 60 s); a second driver (own job vs attach step) refuses to
# start while the lock is fresh (< 180 s), on any node.
LOCK=$SD/driver.heartbeat
. "$X/hb_lock.sh"   # [v8] alive = fresh AND its Slurm job still RUNNING (hb_lock.sh)
if hb_other_alive "$LOCK"; then
  echo "another driver of this seed is alive ($(cat "$LOCK")): not starting"; exit 0
fi
echo "$(hostname) pid $$ job ${SLURM_JOB_ID:-local}" > "$LOCK"
( while sleep 60; do touch "$LOCK"; done ) &
HB=$!
JOB_END=${JOB_END:-$(( $(date +%s) + 100*3600 ))}
MARGIN_MIN=${MARGIN_MIN:-10}; CPU_MIN=${CPU_MIN:-15}; WAVE_MIN=${WAVE_MIN:-60}; PER=${PER:-1}
ROWS_CMD=${ROWS_CMD:-$X/run_rows_swe.sh}
T_START=$(date +%s); USED0=$(cat "$SD/seconds_used" 2>/dev/null || echo 0)
if [ -n "${TOTAL_H:-}" ]; then   # hours over all jobs of this seed (counted from each runner start)
  B_END=$(( T_START + ${TOTAL_H%.*} * 3600 - USED0 )); [ "$B_END" -lt "$JOB_END" ] && JOB_END=$B_END
fi
trap 'echo $(( USED0 + $(date +%s) - T_START )) > "$SD/seconds_used"; kill $HB 2>/dev/null; echo released > "$LOCK"' EXIT
trap 'exit 143' TERM INT
NAME=$(basename "$OUT")
log() { echo "[cevo $NAME $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/logs/driver.log"; }
left() { echo $(( (JOB_END - $(date +%s)) / 60 )); }
spent() { $PY -c "import json; print(round(json.load(open('$OUT/cost_ledger.json'))['spent'], 4))" 2>/dev/null || echo 0; }
spent_all() { $PY "$X/bench_swe.py" ledger --config "$CFG" 2>/dev/null | tr -d '\n ' || echo "?"; }   # τ³: + user simulator
stopped() { [ -f "$X/STOP" ] || [ -f "$OUT/STOP" ]; }
bump() { local f="$SD/fail_$1" n; n=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$f"; echo "$n"; }
field() { $PY -c "import json, sys; w = json.loads(sys.argv[1]); v = w.get(sys.argv[2]); print('\n'.join(v) if isinstance(v, list) else (int(v) if isinstance(v, bool) else v))" "$1" "$2"; }
loop_next() { ( set -a; . "$HE/.env"; set +a; exec "$PY" "$X/loop.py" --config "$CFG" next ); }

[ -f "$SD/all.done" ] && { log "all.done present: nothing to do"; exit 0; }
[ -f "$SD/STOPPED_COST" ] && { log "cost cap reached earlier: not continuing"; exit 3; }
[ -f "$SD/STOPPED_ERROR" ] && { log "a step failed twice earlier: not continuing (see driver.log)"; exit 4; }
log "start: config $CFG, $(left) min until the time limit, PAR=${PAR:-16} PER=$PER, Haiku spent \$$(spent); spend $(spent_all)"
while true; do
  stopped && { log "STOP file present: stopping (resume later)"; exit 0; }
  W=$($PY "$X/loop.py" --config "$CFG" where) || { log "loop.py where failed"; exit 1; }
  if [ "$(field "$W" all_done)" = "1" ]; then
    $PY "$X/loop.py" --config "$CFG" status >> "$OUT/logs/driver.log" 2>&1
    touch "$SD/all.done"; log "all rounds and the delivery done (v6 runs no final eval; config final.enabled false): $OUT/delivered.json; spend $(spent_all)"
    exit 0
  fi
  R=$(field "$W" round); S=$(field "$W" stage); STEP="r${R}_${S}"
  if [ "$(field "$W" external)" = "1" ]; then
    echo "$W" > "$SD/SUBMIT_FINAL"
    log "SUBMIT FINAL: $(field "$W" runs_left) runs left in rows files (runs left per file: $($PY -c "import json, sys; print(json.loads(sys.argv[1])['runs_left_per_file'])" "$W")):"
    field "$W" rows | while read -r T; do log "  $T"; done
    log "final rows are external (final_external): run them with cevo_t3h.sbatch (README), then loop.py next; stopping"
    exit 0
  fi
  # [fix 12-10] a barrier with 0 runs left falls through to `loop.py next` (st_rows marks the stage done); before, it
  # spun on empty rows until the time limit (aw_s1 r0: 78 min lost).
  if [ "$(field "$W" barrier)" = "1" ] && [ "$(field "$W" runs_left)" != "0" ]; then
    N0=$(field "$W" runs_left); TSVS=$(field "$W" rows)
    # [v6] walltime rule (12-09): a GPU step starts only if the time left covers its estimate =
    # max(90 min, 1.2 x longest measured full round, scaled by the runs left / runs of a round); else exit cleanly
    # and the next relay resumes (done markers: nothing is lost).
    LONG=$(cat "$SD/round_minutes_max" 2>/dev/null || echo 0)
    NEED=$($PY -c "import sys; L, n, rr = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); print(int(max(90, 1.2 * L * n / rr)))" "$LONG" "$N0" "$ROUND_RUNS")
    [ "$(left)" -ge $(( NEED + MARGIN_MIN )) ] || { log "$STEP: $N0 GPU runs left need ~$NEED min (longest round $LONG min), $(left) min left: stopping for the next relay"; exit 0; }
    log "$STEP GPU start: $N0 runs left in $(echo "$TSVS" | wc -l) rows file(s)"
    t0=$(date +%s)
    while read -r T; do
      [ -n "$T" ] || continue
      stopped && break
      RUNS_TSV=$T CFG=$CFG DEADLINE=$(( JOB_END - MARGIN_MIN * 60 )) WAVE_MIN=$WAVE_MIN PER=$PER \
        bash "$ROWS_CMD" >> "$OUT/logs/rows_${STEP}.log" 2>&1
      rrc=$?
      if [ "$rrc" = "3" ]; then   # τ³: the rows stopped on the cost cap (user simulator + stages)
        touch "$SD/STOPPED_COST"; log "STOP: cost cap reached during $STEP rows (rows_${STEP}.log): $(spent_all)"; exit 3
      fi
      if [ "$rrc" = "4" ]; then   # [12-10 review] rows stopped at the deadline: the next piece resumes, not a failure
        log "$STEP: rows stopped at the time limit; the next job resumes them"; exit 0
      fi
    done <<< "$TSVS"
    N1=$(field "$($PY "$X/loop.py" --config "$CFG" where)" runs_left)
    dt=$(( $(date +%s) - t0 )); [ "$dt" -gt 0 ] || dt=1
    log "$STEP GPU end: $(( N0 - N1 )) runs in $(( dt / 60 )) min ($(( (N0 - N1) * 3600 / dt )) runs/h), $N1 left"
    if [ "$N1" = "0" ] && [ "$N0" = "$ROUND_RUNS" ]; then   # [v6] a full round measured in one piece
      $PY -c "import sys; p = sys.argv[1]; m = float(sys.argv[2]); import os; old = float(open(p).read()) if os.path.exists(p) else 0; open(p, 'w').write(str(max(old, m)))" "$SD/round_minutes_max" "$(( dt / 60 ))"
    fi
    if [ "$N1" -gt 0 ]; then
      stopped && continue
      [ "$(left)" -ge $(( 2 * WAVE_MIN + MARGIN_MIN )) ] || { log "$STEP: time limit near, $N1 runs for the next job"; exit 0; }
      n=$(bump "$STEP"); log "$STEP: $N1 runs not finished with time left (failed rows, pass $n)"
      [ "$n" -ge 2 ] && { touch "$SD/STOPPED_ERROR"; log "STOP: rows of $STEP failed twice (see rows_${STEP}.log)"; exit 4; }
    fi
    continue
  fi
  [ "$(left)" -ge $(( CPU_MIN + MARGIN_MIN )) ] || { log "$STEP needs ~$CPU_MIN min, $(left) min left: stopping for the next job"; exit 0; }
  log "$STEP start"
  t0=$(date +%s)
  echo "=== $(date '+%m-%d %H:%M:%S') $STEP" >> "$OUT/logs/loop_stdout.log"
  loop_next >> "$OUT/logs/loop_stdout.log" 2>&1; rc=$?
  log "$STEP end: exit=$rc $(( $(date +%s) - t0 )) s, Haiku spent \$$(spent)"
  case $rc in
    0) ;;
    3) touch "$SD/STOPPED_COST"; log "STOP: cost cap (Haiku stages + user simulator; loop_stdout.log): $(spent_all)"; exit 3 ;;
    *) n=$(bump "$STEP")
       [ "$n" -ge 2 ] && { touch "$SD/STOPPED_ERROR"; log "STOP: $STEP failed twice (loop_stdout.log)"; exit 4; }
       log "$STEP failed (exit $rc): stopping; the follow-up job retries once"; exit 1 ;;
  esac
done
