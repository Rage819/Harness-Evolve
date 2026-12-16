#!/bin/bash
# ALTK-Evolve on τ³ (docs/altk_tau3_prereg.md). Runs inside a vLLM job (pbs/tau3_vllm.pbs MODE=altk).
#   STAGE=A: P1 on diagnostic (k=4) and P1 on the 30 evolution tasks (k=2), in parallel on the same vLLM.
#   STAGE=B: mine the stage-A evolution trajectories into a copy of P1's store -> P2; P2 on diagnostic (k=4).
# Resumable: a finished eval leaves <dir>/done; a finished P2 build leaves <P2>/workspace_P2.
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
: "${TAU:?}" "${USER_ARGS:?}"
X=$HE/experiments/altk-tau3; P1=$HE/experiments/altk-tau3-p1; P2=$X/p2
PY=/scratch/users/astar/cfar/yux/tangxj/envs/altk-evolve/bin/python
DIAG=$(cat experiments/tau3-split/diagnostic_tasks.txt)
EVO=$(.venv/bin/python -c "import yaml; print(' '.join(yaml.safe_load(open('configs/experiments/he-tau3-e2e-loop.yaml'))['task_names']))")
SEED=${ALTK_SEED:-300}

ev() {  # ev <workspace> <out dir> <k> <conc> <tasks...>
  local ws=$1 d=$2 k=$3 c=$4; shift 4
  [ -f "$d/done" ] && { echo "skip $d (done)"; return 0; }
  .venv/bin/python scripts/he_hostexec_guard.py "$ws" || { echo "host-exec guard failed: $ws"; return 1; }
  [ -d "$d" ] && mv "$d" "$d.partial-$(date +%s)"; mkdir -p "$d"
  "$TAU/.venv/bin/python" scripts/tau3/run_eval.py --workspace "$ws" --jobs-dir "$d/jobs" --tasks "$@" \
      -k "$k" --n-concurrent "$c" --retrieval-config bm25 --seed "$SEED" --user-llm-args "$USER_ARGS" 2>&1 \
      | grep -v -E '\| DEBUG ' > "$d/run_eval.log"; local rc=${PIPESTATUS[0]}
  echo "eval $d exit=$rc $(date)"; [ "$rc" = "0" ] && touch "$d/done"; return $rc
}

mkdir -p "$X"
if [ "${STAGE:?}" = "A" ]; then
  for i in $(seq 1 ${P1_WAIT_MIN:-90}); do [ -f "$P1/workspace_P1.injection.json" ] && break; sleep 60; done  # P1 is mined on the login node
  [ -f "$P1/workspace_P1.injection.json" ] || { echo "no $P1/workspace_P1 after waiting"; exit 1; }
  ev "$P1/workspace_P1" "$X/P1-diag" 4 "${CONC_DIAG:-10}" $DIAG & a=$!
  ev "$P1/workspace_P1" "$X/P1-evo" 2 "${CONC_EVO:-6}" $EVO & b=$!
  wait $a; ra=$?; wait $b; rb=$?
  echo "stage A end rc=$ra/$rb $(date)"; [ "$ra$rb" = "00" ]; exit $?
fi
if [ "$STAGE" = "B" ]; then
  [ -f "$X/P1-evo/done" ] || { echo "stage A evolution rerun not done"; exit 1; }
  Q=$HE/experiments/altk-tau3-p1q
  if [ ! -d "$P2/workspace_P2" ]; then
    rm -rf "$P2"; mkdir -p "$P2"; cp -r "$P1/evolve_data" "$P2/evolve_data"
    export ALTK_TAU3_USD_CAP=${ALTK_P2_CAP:-0.6} ALTK_TAU3_EXTRA_GLOB="$X/P1-evo/jobs/*/task_*__*"
    ( set -e
      python3 loops/altk_tau3/convert.py --out "$P2/conv" --source extra --tasks "$(echo $EVO | tr ' ' ',')"
      $PY -I loops/altk_tau3/run_pipeline.py --workdir "$P2" mine --adapter tau3-banking --input "$P2/conv" --namespace ns \
          --processing-profile tau3-guidelines --adapter-option include_policy=true > "$P2/mine.log" 2>&1
      cp -r "$P2/evolve_data" "$P2/evolve_data_after_mine"
      $PY -I loops/altk_tau3/run_pipeline.py --workdir "$P2" consolidate --namespace ns > "$P2/consolidate.log" 2>&1
      $PY -I loops/altk_tau3/run_pipeline.py --workdir "$P2" export playbook --namespace ns --out "$P2/playbook_all.json"
      $PY -I loops/altk_tau3/run_pipeline.py --workdir "$P2" export playbook --namespace ns --out "$P2/playbook_sup2.json" --min-support 2
      $PY -I loops/altk_tau3/run_pipeline.py --workdir "$P2" lineage --namespace ns --out "$P2/lineage.json" \
          --adapter tau3-banking --input "$P2/conv" --adapter-option include_policy=true
      python3 loops/altk_tau3/trial_lineage.py --workdir "$P2" --namespace ns --snapshot "$P2/evolve_data_after_mine" || true
      python3 loops/altk_tau3/inject.py --playbook "$P2/playbook_all.json" --lineage "$P2/lineage.json" --out "$P2/workspace_P2"
    ) > "$P2/pipeline.log" 2>&1 || { echo "P2 build failed"; tail -20 "$P2/pipeline.log"; exit 1; }
    echo "P2 built $(date): $(python3 -c "import json;print(len(json.load(open('$P2/playbook_all.json'))['entries']))") entries"
  fi
  # Run P2-diag and P1Q-diag sequentially (never 16+16=32 concurrent on a 16-slot vLLM: avoids KV prefix thrashing)
  ev "$P2/workspace_P2" "$X/P2-diag" 4 "${CONC_DIAG:-12}" $DIAG; r2=$?
  rq=0
  if [ -f "$Q/workspace_P1Q.injection.json" ]; then
    ev "$Q/workspace_P1Q" "$X/P1Q-diag" 4 "${CONC_P1Q:-14}" $DIAG; rq=$?
  else
    echo "P1Q workspace missing: P1Q-diag skipped"
  fi
  echo "stage B end rc=$r2/$rq $(date)"; [ "$r2$rq" = "00" ]; exit $?
fi
if [ "$STAGE" = "C" ]; then  # clean-memory test (docs/altk_clean_memory_prereg.md): ALTK_RUNS="ws|outdir|seed;..." on label-valid 24
  T=$(cat experiments/altk-tau3-clean/valid24.txt); rc=0
  IFS=';' read -ra RR <<< "${ALTK_RUNS:?}"
  for r in "${RR[@]}"; do IFS='|' read -r ws d sd <<< "$r"
    { [ -n "$ws" ] && [ -n "$d" ] && [ -n "$sd" ]; } || { echo "bad ALTK_RUNS item: $r"; exit 1; }
    SEED=$sd ev "$HE/$ws" "$HE/$d" 4 "${CONC_C:-16}" $T || rc=1
  done
  echo "stage C end rc=$rc $(date)"; exit $rc
fi
echo "unknown STAGE=$STAGE"; exit 1
