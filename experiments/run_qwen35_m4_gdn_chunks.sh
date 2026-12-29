#!/usr/bin/env bash
# P1A: replay one real GDN extend capture through the installed chunk kernel with fixed cuts.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
capture="${1:?Provide a capture .pt file}"
out="${2:?Provide a new output directory}"
cd "$root"
source "$serving/activate.sh"
export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_PLATFORM=sglang_fl SGLANG_PLUGINS=sglang_fl SGLANG_IS_FLASHINFER_AVAILABLE=false
flock -n logs/ep16-device.lock python experiments/qwen35_m4_gdn_chunks.py "$out" --capture "$capture" \
    > "$out.driver.log" 2>&1
cat "$out/report.json"
