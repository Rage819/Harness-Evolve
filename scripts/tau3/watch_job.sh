#!/bin/bash
# Wait for a tau3 adapter PBS job; exit early with a REASON line if something looks wrong. Never launches jobs.
# Usage: watch_job.sh JOBID JOB_DIR LOG [max_steps_limit=20] [stall_sec=4500]
JOB=$1; D=$2; L=$3; MS_LIMIT=${4:-20}; STALL=${5:-4500}
last_n=-1; last_t=$(date +%s)
while true; do
  st=$(qstat -x "$JOB" 2>/dev/null | tail -1 | awk '{print $5}')
  if [ "$st" = "F" ]; then echo "REASON: job finished $(date)"; break; fi
  out=$(python3 - "$D" <<'PY'
import json, glob, os, sys
d = sys.argv[1]
try:
    s = json.load(open(os.path.join(d, "tau2/results.json")))["simulations"]
except Exception:
    print(0, 0, 0, 0); sys.exit()
ov = sum(1 for x in s if any(m.get("role") == "assistant" and "Prompt too long" in (m.get("content") or "") for m in x["messages"]))
miss = sum(1 for t in glob.glob(os.path.join(d, "_traces/*/"))
           if os.path.exists(t + "bridge_meta.json") and not os.path.exists(t + "nexau_in_memory_tracer.cleaned.json"))
ms = sum(1 for x in s if x["termination_reason"] == "max_steps")
print(len(s), ov, miss, ms)
PY
)
  read n ov miss ms <<< "$out"
  tb=$(grep -c "Traceback" "$L" 2>/dev/null)
  now=$(date +%s)
  if [ "$n" != "$last_n" ]; then last_n=$n; last_t=$now; fi
  [ "${ov:-0}" -gt 0 ] && { echo "REASON: overflow sims=$ov n=$n $(date)"; break; }
  [ "${miss:-0}" -gt 0 ] && { echo "REASON: missing traces=$miss n=$n $(date)"; break; }
  [ "${tb:-0}" -gt 0 ] && { echo "REASON: traceback in log ($tb) n=$n $(date)"; break; }
  [ "${ms:-0}" -gt "$MS_LIMIT" ] && { echo "REASON: many max_steps=$ms n=$n $(date)"; break; }
  [ $((now - last_t)) -gt "$STALL" ] && { echo "REASON: no progress $((STALL / 60))min n=$n $(date)"; break; }
  sleep 300
done
qstat -xf "$JOB" | grep -E 'Exit_status|resources_used.walltime'
grep -E "^\[tau3\]|run_eval exit" "$L" | tail -4
