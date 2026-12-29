#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?Provide a new output directory}"
export M4_MATRIX_PROMPT="${2:?Provide captured prompt IDs JSON}"
cd "$root"
serving="$root/serving-corex500"
source "$serving/activate.sh"
export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors SGLANG_IS_FLASHINFER_AVAILABLE=false
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 HYBRID_MOE_KEEP_BF16=1
export HYBRID_MOE_SGLANG_EP_TRITON=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION=0.55
export HYBRID_MOE_ONLINE_MTP_STEPS="${HYBRID_MOE_ONLINE_MTP_STEPS:-0}"
export HYBRID_MOE_ONLINE_HIER_COMBINE=0 M4_REQUEST_COHORT=0 M4_REQUEST_BUDGET=0
export M4_NUMERIC_PROBE=1 M4_NUMERIC_DUMP="$out/operators"
export M4_TRACE_RIDS="${M4_TRACE_RIDS:?Provide comma separated target rids}"
exec python experiments/run_service_probe.py --port 31080 --mode invariance \
    --startup-timeout 1200 --lock "$root/logs/ep16-device.lock" \
    --client "$root/experiments/qwen35_m4_invariance.py" --output "$out" -- \
    bash "$serving/launch-qwen35.sh" --max-running-requests 8 --decode-log-interval 1 \
    --disable-radix-cache --chunked-prefill-size 2048
