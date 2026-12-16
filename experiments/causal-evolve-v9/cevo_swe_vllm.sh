#!/bin/bash
# [causal-evolve-v6] COPY 2026-12-09 of experiments/causal-evolve-v33-t3/cevo_t3h_seed_vllm.sh (untouched): X -> causal-evolve-v6,
# CFG default configs/swe_s1.json, PROFILE default qwen38-27b-bf16-tp1, MAX_SEQS default 16 (PAR 16 x PER 1).
# [causal-evolve-v31-t3] COPY 2026-12-02 of experiments/causal-evolve-t3h/cevo_t3h_seed_vllm.sh (untouched): paths -> experiments/causal-evolve-v33-t3, Slurm job names cevo31_t3*.
# τ³ PORT (experiments/causal-evolve-v33-t3/PORT_NOTES.md "Runner") of experiments/causal-evolve/cevo_seed_vllm.sh (frozen):
# vLLM job body for ONE seed of the τ³ loop (run_seed.sh). Differences: directory; CFG default config_v31.json (v3; t3h: config_seedH.json); TAU,
# VLLM_PORT, VLLM_API_KEY exported for AHE's τ³ command (it reads the executor endpoint from he-tau3-loop-s730.yaml, as
# pbs/chain2_vllm.pbs); the Anthropic check also covers the user simulator. vLLM start + smoke unchanged.
# Called by cevo_t3h_seed.sbatch. Env: CFG, PROFILE, MAX_SEQS, PAR, PER, TOTAL_H, MARGIN_MIN, WAVE_MIN (see run_seed.sh).
# [causal-evolve-v6-aw] COPY 2026-12-10 of experiments/causal-evolve-v6/cevo_v6_vllm.sh: X -> causal-evolve-v6-aw, CFG
# default configs/swe_s1.json, AppWorld instead of tau2 (APPWORLD_ROOT exported for bench_aw.py -> scripts/appworld/run_eval.py;
# no user simulator: the Anthropic check is for the loop's Haiku stages only). vLLM start + smoke unchanged.
# [swe 12-10] COPY of cevo_aw_vllm.sh for SWE-bench Pro V2: CFG default configs/swe_s1.json; the container environment
# (HB_* variables, CPU pool, node-local SIF cache / staging / overlay, NodeBB verify lock) = swe_pilot.sbatch preset pro2,
# so loop runs are made exactly like the h0 pilot runs; MAX_SEQS default 32 and 12 trials in flight (trial slots,
# bench_swe.acquire_slot; pilot SWE_N_CONC 12); node-local staging cleaned at exit (pilot_state.py cleanup).
set -uo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
cd "$HE"
VLLM_VENV=${VLLM_VENV:-/scratch/users/astar/cfar/yux/tangxj/envs/vllm-0.32.0-cu129}
source pbs/vllm_profiles.sh
set_profile "${PROFILE:-qwen38-27b-bf16-tp1}" || exit 1
MAX_SEQS=${MAX_SEQS:-32}; MODEL_ARGS+=(--max-num-seqs "$MAX_SEQS")
export PAR=${PAR:-16} PER=${PER:-20} SWE_SLOTS=${SWE_SLOTS:-12}   # [12-10 review] 12 trial slots per job (= AHE / MH /
# pilot SWE_N_CONC 12) whatever the rows' k; PAR rows may wait for slots, PER = trials of a row at once (<= k)
X=$HE/experiments/causal-evolve-v9
export CFG=${CFG:-$X/configs/swe_rb_v9.json}   # 12-10: default SWE_BENCH=rebench (pro2: CFG=configs/swe_s1.json SWE_BENCH=pro2)
OUT=$(.venv/bin/python -c "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, '$X'); import loop; print(loop.load_config('$CFG')['out'])") || { echo "cevo seed: bad config $CFG"; exit 1; }
[ -f "$X/STOP" ] || [ -f "$OUT/STOP" ] && { echo "cevo seed: STOP file present, not starting $(date)"; exit 0; }
for f in all.done STOPPED_COST STOPPED_ERROR; do [ -f "$OUT/state/$f" ] && { echo "cevo seed: $f present, not starting $(date)"; exit 0; }; done
HBL=$OUT/state/driver.heartbeat   # [v6] another driver (attach step) alive -> do not start vLLM
. "$X/hb_lock.sh"
if ! hb_wait_free "$HBL"; then   # [review 12-11 #6] bounded wait, the relay chain is not burnt
  echo "cevo seed: another driver of this seed is still alive after ${HB_WAIT_MIN:-30} min ($(cat "$HBL")): not starting $(date)"; exit 0
fi
W=$(PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$X/loop.py" --config "$CFG" where) || { echo "cevo seed: loop.py where failed"; exit 1; }
echo "cevo seed: $W"
[[ "$W" == *'"external": true'* ]] && { echo "cevo seed: next = external final rows (state/SUBMIT_FINAL): not starting vLLM $(date)"; exit 0; }
check_gpus "$TP" || exit 1
[ -f "$MODEL_DIR/config.json" ] || { echo "no weights at $MODEL_DIR: not starting"; exit 1; }
LOG=pbs/logs/cevo_swe_${PBS_JOBID:-local}
mkdir -p "$LOG"
# the loop's Haiku stages and the user simulator call Anthropic from this node: check before any GPU time is used
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 https://api.anthropic.com/v1/models)
[ "$code" != "000" ] || { echo "Anthropic API not reachable from $(hostname): not starting"; exit 1; }
echo "node: $(hostname)  start: $(date)  PROFILE=${PROFILE:-qwen38-27b-bf16-tp1} CFG=$CFG PAR=$PAR PER=$PER MAX_SEQS=$MAX_SEQS"
nvidia-smi > "$LOG/nvidia-smi.txt" 2>&1; head -12 "$LOG/nvidia-smi.txt"

export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer JIT needs ninja + nvcc, which the nodes lack
export VLLM_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")
export VLLM_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
BASE=http://127.0.0.1:$VLLM_PORT/v1
"$VLLM_VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$SERVED" \
  --host 127.0.0.1 --port "$VLLM_PORT" --api-key "$VLLM_API_KEY" \
  --max-model-len "${MAXLEN:-$MAXLEN_DEFAULT}" --gpu-memory-utilization "${GPU_UTIL:-$GPU_UTIL_DEFAULT}" \
  "${MODEL_ARGS[@]}" > "$LOG/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null; echo "vllm stopped: $(date)"' EXIT
ours() {  # our process is alive and lists our served name (compute nodes are shared between jobs)
  kill -0 $VLLM_PID 2>/dev/null || return 1
  local m; m=$(curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/models") && [[ "$m" == *"\"$SERVED\""* ]]
}
READY_MIN=${READY_MIN:-$READY_MIN_DEFAULT}
for i in $(seq 1 $((READY_MIN * 6))); do
  ours && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vllm exited during startup"; tail -40 "$LOG/vllm.log"; exit 1; }
  sleep 10
done
ours || { echo "vllm not ready after $READY_MIN min"; tail -40 "$LOG/vllm.log"; exit 1; }
echo "vllm ready: $(date)"
grep -E "GPU KV cache size|Maximum concurrency|Model loading took|max_model_len" "$LOG/vllm.log" | tail -5 || true
.venv/bin/python scripts/vllm_smoke.py --model "$SERVED" --checks "$CHECKS" --base "$BASE" \
  --max-tokens "$SMOKE_MAX_TOKENS" > "$LOG/smoke.txt" 2>&1
SMOKE_RC=$?
echo "smoke exit=$SMOKE_RC"; cat "$LOG/smoke.txt"
[ "$SMOKE_RC" = "0" ] || { echo "vLLM smoke failed: not starting SWE"; exit 1; }
[ "${SMOKE:-0}" = "1" ] && exit 0

# ---- plugin loop, one seed: run_seed.sh (Haiku stages + GPU rows on this vLLM, executor + the middleware's matcher) ----
# [swe] container environment = swe_pilot.sbatch preset pro2 (read only there)
JID=${SLURM_JOB_ID:-local$$}
# 12-10: benchmark-specific part (SWE_BENCH = rebench default | pro2) = experiments/swe-common/bench_env.sh
. experiments/swe-common/bench_env.sh || exit 1
export HB_SIF_CACHE=/tmp/yux-hb/sif HB_STAGING_ROOT=/tmp/yux-hb/staging_$JID HB_OVERLAY_ROOT=/tmp/yux-hb/ovl_$JID
export HB_CPUS_PER_CONTAINER=0 HB_SAVE_PATCH_DIR= HB_FAKEROOT_FALLBACK=1 HB_MUSL_FALLBACK=1
export HB_SIF_EXTERNAL_PULL=1 HB_PULL_JOB=$JID HB_STEP_LOG_ENABLE=1
export HARBOR_CAPTURE_DELIVERABLES=0 HARBOR_AGENT_TIMEOUT_CAP_SEC=
unset E2B_API_KEY
read -r RESV POOL <<< "$(python3 -c "import os;c=sorted(os.sched_getaffinity(0));print(','.join(map(str,c[:2])),','.join(map(str,c[2:])))")"
export HB_CPU_POOL=$POOL
mkdir -p /tmp/yux-hb/sif
trap 'kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null; echo "vllm stopped: $(date)"; .venv/bin/python experiments/swe-pilot/pilot_state.py cleanup --job "$JID"' EXIT
export LLM_MODEL="$SERVED" LLM_BASE_URL="$BASE" LLM_API_KEY="$VLLM_API_KEY" PATH=$HE/.venv/bin:$PATH
if [ -n "${SLURM_JOB_ID:-}" ]; then
  E=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null); [ -n "$E" ] && export JOB_END=$(date -d "$E" +%s)
fi
bash "$X/run_seed_swe.sh"; rc=$?
echo "cevo seed exit=$rc $(date)"
grep -E "Prefix cache hit|Avg throughput" "$LOG/vllm.log" | tail -2 || true
exit $rc
