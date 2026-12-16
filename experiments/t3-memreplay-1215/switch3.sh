#!/bin/bash
export PATH=/cm/shared/apps/slurm/current/bin:$PATH SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
X=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-memreplay-1215; HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
started=""
for i in $(seq 1 360); do
  for JJ in 254848 254849; do
    if [ -f $X/run/server_$JJ.env ] && [[ " $started " != *" $JJ "* ]]; then
      nohup srun --overlap --jobid $JJ -n 1 bash -c "set -a; source $HE/.env; set +a; cd $X; SERVER_ENV=$X/run/server_$JJ.env TSV=$X/rows_all.tsv PAR=16 PER=2 CAP=4.0 timeout 40000 $HE/.venv/bin/python drive2.py" > $X/run/main2_$JJ.log 2>&1 &
      started="$started $JJ"; echo "$(date +%T) drive2 on $JJ"; fi
  done
  [ "$(echo $started | wc -w)" = 2 ] && exit 0
  [ "$(ls -d $X/run/rows/*/task_* | wc -l)" -ge 108 ] && { echo "$(date +%T) all rows claimed, stop"; exit 0; }
  sleep 30
done
