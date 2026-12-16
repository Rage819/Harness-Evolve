#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"  # loops/ahe/ (scripts/he_step.sh is a symlink)
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

usage() {
    cat <<'EOF'
用法: ./scripts/he_step.sh [--config CFG] [--experiment NAME] eval|evolve <N>

把 AHE 拆成单步，在 tmux 后台运行：
  eval   N   评测当前 workspace，记为第 N 轮，评测完就停（不跑 ADB / evolve）
  evolve N   复用第 N 轮的评测结果（--skip-eval），跑 ADB + evolve，产出第 N 轮修改后停

标准顺序：eval 1 → evolve 1 → eval 2 → evolve 2 → eval 3
（eval 1 是初始 harness 的评测；eval N+1 评测第 N 轮修改）

选项:
  --config CFG       主配置（默认 configs/experiments/he-tb20-luna-med-sonnet55.yaml）
  --experiment NAME  experiments/ 下的实验名（默认取主配置文件名）
  --attach           启动后 attach 到 tmux session
EOF
}

CONFIG="configs/experiments/he-tb20-luna-med-sonnet55.yaml"
EXPERIMENT=""
AUTO_ATTACH=false
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --attach) AUTO_ATTACH=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
[[ ${#ARGS[@]} -eq 2 ]] || { usage; exit 1; }
STEP="${ARGS[0]}"; N="${ARGS[1]}"
[[ "$STEP" == eval || "$STEP" == evolve ]] || { usage; exit 1; }
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "N 必须是正整数"; exit 1; }

cd "$PROJECT_ROOT"
[[ -f "$CONFIG" ]] || { echo "配置不存在: $CONFIG"; exit 1; }
CFG_NAME="$(basename "$CONFIG" .yaml)"
EXPERIMENT="${EXPERIMENT:-$CFG_NAME}"
EXP_DIR="experiments/$EXPERIMENT"

if [[ "$STEP" == evolve && ! -d "$EXP_DIR/runs/$(printf 'iteration_%03d' "$N")/input/benchmark" ]]; then
    echo "错误: 找不到第 $N 轮的评测结果，先跑 eval $N"; exit 1
fi

# Per-step overlay: max_iterations = N makes the loop stop after iteration N.
# eval: target_pass_rate 0 makes evolve_ahe.py stop right after the eval (before ADB/evolve).
mkdir -p "$EXP_DIR"
OVERLAY="$PROJECT_ROOT/$EXP_DIR/step_${STEP}_${N}.yaml"
{
    echo "_base: \"$PROJECT_ROOT/$CONFIG\""
    echo "max_iterations: $N"
    [[ "$STEP" == eval ]] && echo "target_pass_rate: 0.0"
} > "$OVERLAY"

CMD=(uv run python evolve_ahe.py --config "$OVERLAY" --experiment "$EXPERIMENT" --start-iteration "$N")
if [[ "$STEP" == evolve ]]; then
    CMD+=(--skip-eval)
    # Log-only Anthropic usage of the proposer and the debugger (scripts/usage_hook/he_usage_hook.py).
    # The .pth line is inert unless HE_USAGE_LOG is set, which only evolve steps do.
    SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    echo "import os, sys; os.environ.get('HE_USAGE_LOG') and (sys.path.append('$PROJECT_ROOT/scripts/usage_hook') or __import__('he_usage_hook').install())" \
        > "$SITE/zz_he_usage_log.pth"
    CMD=(env "HE_USAGE_LOG=$PROJECT_ROOT/$EXP_DIR/sonnet_usage.jsonl" "HE_USAGE_STEP=evolve_$N" "${CMD[@]}")
fi

SESSION="he-${STEP}${N}"
LOG="$EXP_DIR/step_${STEP}_${N}.log"
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "错误: tmux session $SESSION 已存在"; exit 1
fi
tmux new-session -d -s "$SESSION" -c "$PROJECT_ROOT" \
    "${CMD[*]} 2>&1 | tee -a $LOG; echo; echo '[he_step] 结束，按回车关闭'; read"

echo "已启动: $SESSION"
echo "  命令: ${CMD[*]}"
echo "  日志: $LOG"
echo "  查看: tmux attach -t $SESSION"
$AUTO_ATTACH && tmux attach -t "$SESSION"
exit 0
