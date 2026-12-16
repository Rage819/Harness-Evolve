#!/bin/bash
# when an extra GPU (254756/254757) has its vLLM ready: stop old drivers from starting new rows (STOP), then run drive2 (shared
# atomic claim over all rows) on every ready GPU job. Old in-flight rows finish under the old drivers.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
X=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-memreplay-1215; HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
launch(){ J=$1; nohup srun --overlap --jobid $J -n 1 bash -c "set -a; source $HE/.env; set +a; cd $X; SERVER_ENV=$X/run/server_$J.env TSV=$X/rows_all.tsv PAR=8 PER=2 CAP=4.0 timeout 40000 $HE/.venv/bin/python drive2.py" > $X/run/main2_$J.log 2>&1 & echo "$(date +%T) drive2 on $J"; }
started=""
for i in $(seq 1 480); do
  for J in 254756 254757; do
    if [ -f $X/run/server_$J.env ] && [[ " $started " != *" $J "* ]]; then
      if [ -z "$started" ]; then touch $X/STOP; sleep 15; launch 254741; launch 254742; fi
      launch $J; started="$started $J"
    fi
  done
  [ "$(echo $started | wc -w)" = 2 ] && break
  [ "$(ls $X/run/rows/*/*/done 2>/dev/null | wc -l)" -ge 100 ] && { echo "nearly done, stop waiting"; break; }
  sleep 30
done
echo "$(date +%T) switch exit, started:$started"
