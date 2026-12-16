#!/usr/bin/env bash
# Build the host-side executor venv for scripts/he_nexau_host_agent.py: the same NexAU + nexau-harbor
# revision as the E2B template (scripts/build_templates.py DEFAULT_NEXAU_PACKAGES), the same usage
# patch, plus the e2b SDK (the host reaches the task sandbox through NexAU's E2BSandbox) and the
# default-user patch (commands run as root, as in the template) and the chat-reasoning patch (vLLM
# streams reasoning as delta.reasoning).
#   scripts/setup_host_executor.sh [VENV_DIR]
# NexAU's GitHub repo needs credentials; the pinned commit is taken from uv's git cache when present
# (NEXAU_GIT_SRC overrides the clone source), so no token is passed or stored.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:-/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host}
NEXAU_COMMIT=35ee1861546db3cb280a6e17e38a74060d7c96c3   # tag v0.3.9, the same as the project venv
HARBOR_COMMIT=981704263b98560071b1f7219d20dfdc64b98dba  # nexau-harbor, the same as the template
NEXAU_GIT_SRC=${NEXAU_GIT_SRC:-$HOME/scratch/.cache/uv/git-v1/db/696b2c3a8ca32f58}
[ -d "$NEXAU_GIT_SRC" ] || NEXAU_GIT_SRC=https://github.com/nex-agi/NexAU.git
SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
GIT_TERMINAL_PROMPT=0 git clone -q "$NEXAU_GIT_SRC" "$SRC/NexAU"
git -C "$SRC/NexAU" checkout -q "$NEXAU_COMMIT"
uv venv "$V" --python 3.13 --clear
uv pip install --python "$V/bin/python" "$SRC/NexAU" \
  "git+https://github.com/Curry09/NexAU-harbor.git@$HARBOR_COMMIT"
# same order as the template: sqlalchemy last so it downgrades; e2b pinned to the host harbor's version
uv pip install --python "$V/bin/python" "sqlalchemy<2.1" "e2b==2.53.1"
"$V/bin/python" scripts/template_patches/nexau_harbor_usage.py
"$V/bin/python" scripts/template_patches/nexau_e2b_default_user.py
"$V/bin/python" scripts/template_patches/nexau_e2b_upload_user.py
"$V/bin/python" scripts/template_patches/nexau_chat_reasoning_field.py
"$V/bin/python" -c "import importlib.metadata as m; print({p: m.version(p) for p in ('nexau', 'nexau-harbor', 'e2b', 'sqlalchemy')})"
test -x "$V/bin/nexau-harbor" && echo "ok: $V/bin/nexau-harbor"
