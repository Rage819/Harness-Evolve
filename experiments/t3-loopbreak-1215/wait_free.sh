#!/bin/bash
# exits (-> notification) when some memreplay GPU job has no driver client left (its capacity is free); prints the job id
for i in $(seq 1 600); do
  for J in 254848 254849 254756 254757 254741 254742; do
    if ! pgrep -u $USER -f "jobid $J .*drive[23]?\.py" >/dev/null; then echo "FREE $J $(date +%T)"; exit 0; fi
  done
  sleep 60
done
