#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output prefix}"
config="${2:?Provide the communication adaptive config JSON}"

cd "$root"
source "$serving/activate.sh"

export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION=0.6
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_SERVICE_MODE=mixed HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_ONLINE_MTP_STEPS=1
export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export M4_MIXED_CONCURRENCY=128 M4_MIXED_GAPS=0.5,0.05 M4_MIXED_LOADS=burst
export M4_HTTP_READ_TIMEOUT=1200
export M4_ADAPTIVE_CONFIG="$config"

for hier in 0 1; do
    printf 'START hier%s\n' "$hier"
    HYBRID_MOE_ONLINE_HIER_COMBINE="$hier" python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_http_gate.py" --output "$out-hier$hier" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35-m4-adaptive.sh"
done
