#!/bin/bash
# 12-14: after 090 main1 finishes, skip 090 main2 (5 tasks) and run 075 in job 252288.
# 1) wait for 090 main2 to start -> stop it at once (no trial can finish in <1 min) and move it to aborted
# 2) wait until 075 is released (GO = sha256 of FROZEN.sha256) -> launch 075 MODE=main OVERLAP=252288:42485
export PATH=/cm/shared/apps/slurm/current/bin:$PATH SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
P=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments
A=$P/t3-present-1214; X=$P/t3-present075-1214
until [ -d "$A/run/main2" ] || grep -q "^done " "$A/run/overlap3_252288.log"; do sleep 20; done
if [ -d "$A/run/main2" ]; then
  srun --overlap --jobid 252288 -n1 bash -c "pkill -TERM -u \$USER -f '$A/run/main2'; sleep 15; pkill -TERM -u \$USER -f '$A/rt/'; sleep 5; pkill -KILL -u \$USER -f '$A/rt/'"
  sleep 10; mkdir -p "$A/run/aborted_main2"; mv "$A/run/main2" "$A/run/aborted_main2/main2"
  echo "$(date +%H:%M) 090 main2 stopped at start (DEVIATIONS #4)"
fi
until [ -f "$X/GO" ] && [ "$(cat "$X/GO")" = "$(sha256sum "$X/FROZEN.sha256" 2>/dev/null | cut -d' ' -f1)" ]; do sleep 30; done
echo "$(date +%H:%M) launching 075"
srun --overlap --jobid 252288 -n1 bash -c "cd $X && OVERLAP=252288:42485 MODE=main bash run.sbatch" > "$X/run/main_ovl252288.log" 2>&1
echo "$(date +%H:%M) 075 finished: $(tail -1 $X/run/main_ovl252288.log)"
