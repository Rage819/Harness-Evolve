#!/bin/bash
#SBATCH --account=aicloud-testgroup
#SBATCH --partition=testqueue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --output=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/pbs/logs/%x-%j.out
set -euo pipefail
HE=/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve
X=$HE/experiments/causal-evolve-v9
cd "$HE"
export PBS_JOBID="${SLURM_JOB_ID:?}"
export VLLM_ALLREDUCE_USE_FLASHINFER=0 PYTHONDONTWRITEBYTECODE=1
export PROFILE=qwen38-27b-bf16-tp1 PAR=16
unset ROWS_CMD ROW_CMD TOTAL_H JOB_END
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]]; then export JOB_END="$SLURM_JOB_END_TIME"; fi
case "${1:?benchmark}" in
  aw)  export CFG="$X/configs/aw_hf_v9.json" AW_SPLIT=hf MAX_SEQS=16 PER=1 ;;
  t3)  export CFG="$X/configs/t3_v9.json" MAX_SEQS=16 PER=1 ;;
  swe) export CFG="$X/configs/swe_rb_v9.json" SWE_BENCH=rebench MAX_SEQS=32 SWE_SLOTS=12 PER=1 ;;
  *) exit 2 ;;
esac
cd "$X"
[[ $(sha256sum REVIEW.sha256 | cut -d' ' -f1) == "${2:?review digest}" ]] || { echo 'v9 release changed'; exit 1; }
sha256sum --quiet -c REVIEW.sha256
cd "$HE"
exec bash "$X/cevo_${1}_vllm.sh"
