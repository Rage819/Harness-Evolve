#!/bin/bash
# exits (-> notification) when: all srun driver clients gone, OR a row finishes incomplete, OR first 8 rows done (early sanity check)
X=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-memreplay-1215; first=${FIRST:-1}
while true; do
  n=$(ls $X/run/rows/*/*/done 2>/dev/null | wc -l)
  if grep -h "complete False\|COST CAP\|Traceback" $X/run/main*.log $X/run/drive*_25*.log >/dev/null 2>&1; then echo "$(date +%T) PROBLEM done=$n"; grep -h "complete False\|COST CAP\|Traceback" $X/run/main*.log $X/run/drive*_25*.log | head; exit 0; fi
  if [ "$first" = 1 ] && [ $n -ge 8 ]; then echo "$(date +%T) first rows done=$n"; exit 0; fi
  if ! pgrep -u $USER -f "drive[23]?\.py" >/dev/null; then echo "$(date +%T) drivers gone done=$n"; exit 0; fi
  sleep 120
done
