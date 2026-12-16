# [v8 2026-12-11] one driver per seed, also across the SWE attach step (attach_swe.sh) and own jobs.
# Sourced by run_seed*.sh, cevo_*_vllm.sh and submit_*.sh. The lock file state/driver.heartbeat holds
# "<host> pid <pid> job <jobid>" and is touched every 60 s by the live driver. Another driver counts as ALIVE if the
# lock is fresh (< 180 s), not "released", and the Slurm job it names is still RUNNING (or its state cannot be read:
# review 12-11 #6, a failed squeue counts as alive) and is not our own job. A job that Slurm no longer knows
# ("Invalid job id") or that is not RUNNING is dead, so a piece killed at its time limit never blocks the next relay.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export SLURM_CONF=${SLURM_CONF:-/cm/shared/apps/slurm/var/etc/slurm/slurm.conf}
hb_job() { sed -n 's/.* job \([^ ]*\).*/\1/p' "$1" 2>/dev/null; }
hb_other_alive() {   # $1 = lock path; exit 0 = another driver is alive
  local L=$1 j st err rc
  [ -f "$L" ] || return 1
  [ "$(cat "$L")" = "released" ] && return 1
  [ $(( $(date +%s) - $(stat -c %Y "$L") )) -lt 180 ] || return 1
  j=$(hb_job "$L")
  case "$j" in ''|local*) return 0 ;; esac   # no Slurm id: trust freshness
  [ "$j" = "${SLURM_JOB_ID:-}" ] && return 1
  err=$(mktemp); st=$(squeue -h -j "$j" -o %T 2>"$err"); rc=$?
  if [ $rc -ne 0 ]; then
    grep -qi "invalid job id" "$err" && { rm -f "$err"; return 1; }
    rm -f "$err"; return 0                     # squeue failed for another reason: assume alive
  fi
  rm -f "$err"
  [ "$st" = "RUNNING" ]
}
# [review 12-11 #6] a queued job that finds a live attached driver waits (bounded) instead of exiting, so the relay
# chain is not burnt; with HOST_DEP (mandatory when an attach lock exists, submit_*.sh) it normally starts after the
# host job ended and the lock is dead at once. Returns 0 = free, 1 = still alive after HB_WAIT_MIN minutes.
hb_wait_free() {   # $1 = lock path
  local L=$1 t0; t0=$(date +%s)
  while hb_other_alive "$L"; do
    [ $(( $(date +%s) - t0 )) -ge $(( ${HB_WAIT_MIN:-30} * 60 )) ] && return 1
    echo "another driver of this seed is alive ($(cat "$L")): waiting $(date)"; sleep 60
  done
  return 0
}
# submit-time guard: an attach lock that is fresh and names a job -> HOST_DEP must name that job
hb_need_host_dep() {   # $1 = lock path; prints the attach host job id if HOST_DEP is required and missing / wrong
  local L=$1 j
  [ -f "$L" ] && [ "$(cat "$L")" != "released" ] || return 1
  [ $(( $(date +%s) - $(stat -c %Y "$L") )) -lt 600 ] || return 1
  j=$(hb_job "$L"); [ -n "$j" ] || return 1
  [ "${HOST_DEP:-}" = "$j" ] && return 1
  echo "$j"; return 0
}
