#!/usr/bin/env bash
set -e
kit=$(dirname "$0")
source serving-corex500/activate.sh
test -w "$TRITON_CACHE_DIR"
test -r logs/moehy-f-budget-1226/policy/sglang/srt/managers/scheduler.py
test -r logs/moehy-f-budget-1226/steps.json
d=$(mktemp -d logs/moehy-h-XXXXXXXX)
echo "H output $d"
cp "$kit"/*.py "$kit"/*.sh "$d/"
exec python -u "$d/run_qwen35_h.py" "$d" > "$d/driver.log" 2>&1
