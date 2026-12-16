#!/bin/bash
# P1-Qwen (same-model variant, docs/altk_tau3_prereg.md): mine the same 58 h0 trajectories as P1 with the executor
# model on an already-running vLLM. Run inside that job:  srun --jobid=<job> --overlap bash scripts/tau3/altk_mine_qwen.sh
set -euo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve; cd "$HE"
PY=/scratch/users/astar/cfar/yux/tangxj/envs/altk-evolve/bin/python
pid=$(pgrep -u "$USER" -f "vllm serve" | head -1)
port=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o -- '--port [0-9]*' | awk '{print $2}')
served=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o -- '--served-model-name [^ ]*' | awk '{print $2}')
export ALTK_OPENAI_BASE=http://127.0.0.1:$port/v1
export ALTK_OPENAI_KEY=$(tr '\0' '\n' < /proc/$pid/environ | sed -n 's/^VLLM_API_KEY=//p')
W=$HE/experiments/altk-tau3-p1q; P1=$HE/experiments/altk-tau3-p1; M=openai/$served
mkdir -p "$W"; [ -d "$W/conv" ] || cp -r "$P1/conv" "$W/conv"   # identical inputs to P1
R() { $PY -I loops/altk_tau3/run_pipeline.py --workdir "$W" --model "$M" "$@"; }
R publish-profile
R mine --adapter tau3-banking --input "$W/conv" --namespace ns --processing-profile tau3-guidelines --adapter-option include_policy=true > "$W/mine.log" 2>&1
cp -r "$W/evolve_data" "$W/evolve_data_after_mine"
R consolidate --namespace ns > "$W/consolidate.log" 2>&1
R export playbook --namespace ns --out "$W/playbook_all.json"
R export playbook --namespace ns --out "$W/playbook_sup2.json" --min-support 2
R lineage --namespace ns --out "$W/lineage.json" --adapter tau3-banking --input "$W/conv" --adapter-option include_policy=true
python3 loops/altk_tau3/trial_lineage.py --workdir "$W" --namespace ns --snapshot "$W/evolve_data_after_mine" || true
python3 loops/altk_tau3/inject.py --playbook "$W/playbook_all.json" --lineage "$W/lineage.json" --out "$W/workspace_P1Q"
echo "P1Q done $(date): $(python3 -c "import json;print(len(json.load(open('$W/playbook_all.json'))['entries']))") entries"
