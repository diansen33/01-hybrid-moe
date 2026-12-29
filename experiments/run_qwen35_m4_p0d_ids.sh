#!/usr/bin/env bash
# M4-P0 pinpoint: MTP-off only, both authoritative loads, minimal probe
# (LM-head input + logits) on code_review index 9 (request 3/7).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output directory}"
reps="${M4_REPS:-2}"
cd "$root"
source "$serving/activate.sh"
mkdir -p "$out"

export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION=0.6
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_SERVICE_MODE=mixed HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export M4_HTTP_READ_TIMEOUT=900 M4_CLIENT_TIMEOUT=1800
export M4_MIXED_LOADS=spaced,burst M4_MIXED_GAPS=4.0,0.25 M4_MIXED_CONCURRENCY=8
export M4_NUMERIC_PROBE=1 M4_PAIR_VERIFY=0 M4_TRACE_SCOPE=norm
export M4_REQUEST_BUDGET=0 M4_REQUEST_COHORT=0
export M4_TRACE_RIDS=m4-numerics-spaced-3,m4-numerics-spaced-7,m4-numerics-burst-3,m4-numerics-burst-7
export M4_TRACE_STEPS=12

{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'reps=%s loads=%s gaps=%s concurrency=%s mem=%s probe=%s pair=%s scope=%s rids=%s steps=%s\n' \
        "$reps" "$M4_MIXED_LOADS" "$M4_MIXED_GAPS" "$M4_MIXED_CONCURRENCY" "$HYBRID_MOE_MTP_MEM_FRACTION" \
        "$M4_NUMERIC_PROBE" "$M4_PAIR_VERIFY" "$M4_TRACE_SCOPE" "$M4_TRACE_RIDS" "$M4_TRACE_STEPS"
} > "$out/setup.log"

for rep in $(seq 1 "$reps"); do
    dir="$out/rep$rep"
    mkdir -p "$dir/config"
    printf 'START rep%s %s\n' "$rep" "$(date -Is)"
    M4_NUMERIC_DUMP="$dir/numeric" HYBRID_MOE_ONLINE_MTP_STEPS=0 \
        python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_http_gate.py" --output "$dir/service" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" \
        --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35.sh" --max-running-requests 8 --decode-log-interval 1
    printf 'END rep%s %s\n' "$rep" "$(date -Is)"
done
