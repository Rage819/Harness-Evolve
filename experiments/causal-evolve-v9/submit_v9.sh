#!/bin/bash
# Submit independent evolution chains. Each successful submission is recorded before the next.
set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
X=$HE/experiments/causal-evolve-v9
cd "$X"
case "${1:---plan}" in --plan|--go) mode=${1:---plan} ;; *) exit 2 ;; esac
sha256sum --quiet -c REVIEW.sha256
digest=$(sha256sum REVIEW.sha256 | cut -d' ' -f1)
[[ ! -e STOP && -d "$HE/pbs/logs" ]]
if [[ $mode == --go ]]; then
  exec 9>>jobs.tsv
  flock -n 9
  live=$(squeue -h -u yux -o '%i %j')
fi
for b in aw t3 swe; do
  case $b in
    aw) wall=08:00:00; relays=2; run=aw_hf_v9 ;;
    t3) wall=08:00:00; relays=3; run=t3_v9 ;;
    swe) wall=16:00:00; relays=3; run=swe_rb_v9 ;;
  esac
  prev=
  for ((i=0; i<=relays; i++)); do
    name="cevo9_$b"
    if (( i )); then name+="_r$i"; fi
    args=(--parsable --nice=0 --export=ALL --chdir="$HE" --time="$wall" --job-name="$name")
    if [[ -n $prev ]]; then args+=("--dependency=afterany:$prev"); fi
    if [[ $mode == --plan ]]; then
      echo "sbatch ${args[*]} cevo_v9.sbatch $b $digest"
      prev="<$name>"
      continue
    fi
    entry=$(awk -v n="$name" '$1==n{print $2,$3}' jobs.tsv)
    if [[ -n $entry ]]; then
      read -r prev old_digest <<< "$entry"
      [[ $old_digest == "$digest" && $prev =~ ^[0-9]+$ ]] || exit 1
      echo "already submitted $name $prev"
      continue
    fi
    if grep -qE " $name$" <<< "$live"; then echo "duplicate $name" >&2; exit 1; fi
    if (( i == 0 )) && [[ -e "runs/$run/state.json" || -e "runs/$run/state/all.done" ]]; then
      echo "existing run $run" >&2; exit 1
    fi
    result=$(sbatch "${args[@]}" "$X/cevo_v9.sbatch" "$b" "$digest")
    prev=${result%%;*}
    [[ $prev =~ ^[0-9]+$ ]] || exit 1
    printf '%s\t%s\t%s\t%s\n' "$name" "$prev" "$digest" "$wall" >&9
    echo "submitted $name $prev"
  done
done
if [[ $mode == --plan ]]; then exit 0; fi
squeue -h -u yux -o '%i %j %T %P %a %l %E %S %R' | awk '$2 ~ /^cevo9_/'
