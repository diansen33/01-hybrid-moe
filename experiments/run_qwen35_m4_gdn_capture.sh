#!/usr/bin/env bash
# P1A real capture: one prefill batch with the two long prompts, GDN extend tensors dumped.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output directory}"
cd "$root"
source "$serving/activate.sh"
mkdir "$out" "$out/captures"

export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION="${HYBRID_MOE_MTP_MEM_FRACTION:-0.55}"
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export HYBRID_MOE_HIER_MIN_TOKENS="${HYBRID_MOE_HIER_MIN_TOKENS:-384}"
export M4_HTTP_READ_TIMEOUT=1200 M4_CLIENT_TIMEOUT=3600
export M4_NUMERIC_PROBE=0 M4_MIXED_LOADS=spaced M4_MIXED_CONCURRENCY=2
export M4_GDN_CAPTURE="$out/captures"

{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'mode=gdn_capture capture=%s tokens=%s layer=%s chunked_prefill=%s max_tokens=%s\n' \
        "$M4_GDN_CAPTURE" "${M4_GDN_CAPTURE_TOKENS:-192}" "${M4_GDN_CAPTURE_LAYER:-0}" \
        "${M4_CHUNKED_PREFILL:-default}" "${M4_GDN_MAX_TOKENS:-24}"
} > "$out/setup.log"

chunked=()
if [[ -n "${M4_CHUNKED_PREFILL:-}" ]]; then
    chunked=(--chunked-prefill-size "$M4_CHUNKED_PREFILL")
fi

printf 'START capture %s\n' "$(date -Is)"
HYBRID_MOE_ONLINE_HIER_COMBINE=0 HYBRID_MOE_ONLINE_MTP_STEPS=0 \
    python experiments/run_service_probe.py --port 31080 \
    --client "$root/experiments/qwen35_m4_gdn_capture.py" --output "$out/service" \
    --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
    bash "$serving/launch-qwen35.sh" --max-running-requests 8 --decode-log-interval 1 "${chunked[@]}"
printf 'END capture %s\n' "$(date -Is)"
