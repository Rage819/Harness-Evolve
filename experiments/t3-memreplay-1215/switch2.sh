#!/bin/bash
# (switch.sh had a bug: launch() overwrote the loop variable J, so 254742 got a second drive2 and 254757 was never waited for.)
export PATH=/cm/shared/apps/slurm/current/bin:$PATH SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
X=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-memreplay-1215; HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
for i in $(seq 1 480); do
  if [ -f $X/run/server_254757.env ]; then
    nohup srun --overlap --jobid 254757 -n 1 bash -c "set -a; source $HE/.env; set +a; cd $X; SERVER_ENV=$X/run/server_254757.env TSV=$X/rows_all.tsv PAR=8 PER=2 CAP=4.0 timeout 40000 $HE/.venv/bin/python drive2.py" > $X/run/main2_254757.log 2>&1 &
    echo "$(date +%T) drive2 on 254757"; exit 0; fi
  sleep 30
done
