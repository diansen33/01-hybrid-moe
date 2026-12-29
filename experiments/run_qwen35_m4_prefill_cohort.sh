#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide the existing prefill trace output directory}"
cd "$root"
source "$serving/activate.sh"

export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION="${HYBRID_MOE_MTP_MEM_FRACTION:-0.55}"
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export M4_PAIR_VERIFY=1 M4_MIXED_LOADS=spaced,burst M4_MIXED_GAPS=4,0.25 M4_MIXED_CONCURRENCY=8
export M4_PAIR_WARMUP_GAP=0 HYBRID_MOE_HIER_MIN_TOKENS=384
export M4_COHORT_STEPS=4
export M4_HTTP_READ_TIMEOUT=1200 M4_CLIENT_TIMEOUT=3600
export M4_NUMERIC_PROBE=1

printf 'START cohort %s\n' "$(date -Is)"
M4_NUMERIC_DUMP="$out/cohort/operators" \
HYBRID_MOE_ONLINE_HIER_COMBINE=0 HYBRID_MOE_ONLINE_MTP_STEPS=4 M4_REQUEST_BUDGET=1 M4_REQUEST_COHORT=fixed_first \
    python experiments/run_service_probe.py --port 31080 \
    --client "$root/experiments/qwen35_http_gate.py" --output "$out/cohort" \
    --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
    bash "$serving/launch-qwen35.sh" --max-running-requests "${M4_MAX_RUNNING:-8}" --decode-log-interval 1 \
    --speculative-adaptive --speculative-adaptive-config "$out/adaptive.json"
printf 'END cohort %s\n' "$(date -Is)"
