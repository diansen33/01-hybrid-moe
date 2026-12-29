#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?Provide a new absolute output directory}"
cd "$root"
mkdir "$out"
export M4_NUMERIC_PROBE=1 HYBRID_MOE_ONLINE_HIER_COMBINE=0
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION=0.6
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_SERVICE_MODE=mixed HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export M4_MIXED_CONCURRENCY=8 M4_MIXED_GAPS=4,0.25 M4_MIXED_LOADS=spaced,burst
authority="$root/logs/qwen35-m4-ids-20261206-120341"
for steps in 0 2; do
    HYBRID_MOE_ONLINE_MTP_STEPS="$steps" bash experiments/run_qwen35_sglang_ep.sh "$out/fixed$steps"
done
M4_ONLY=acceptance,expert bash experiments/run_qwen35_m4_mixed.sh "$out/adaptive" \
    "$root/logs/qwen35-m4-communication-probe-20261205-115835"
python experiments/summarize_qwen35_m4_followup.py numerics "$out" "$authority" > "$out/report.json"
