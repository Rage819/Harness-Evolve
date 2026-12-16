#!/bin/bash
# [v8.3 FINAL2 2026-12-11, NEW] executable that ahe_debug.py gives AHE as "adb" (evolve_ahe._find_adb): the venv's
# python running adb_guard.py (= adb main() + isolation guard when ADB_GUARD_ROOT is set).
D="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
exec "$D/../../.venv/bin/python" "$D/adb_guard.py" "$@"
