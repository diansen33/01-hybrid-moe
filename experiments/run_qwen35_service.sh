#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
engine="${1:?Usage: run_qwen35_service.sh vllm|sglang /absolute/run-directory}"
output="${2:?Provide a new run directory}"

source "$serving/activate.sh"
case "$engine" in
    vllm)
        port=31081
        source "$serving/vendor-venv/bin/activate"
        export PYTHONPATH="$serving/cpuinfo-shim:$serving/ixformer45-probe:${PYTHONPATH:-}"
        export LD_LIBRARY_PATH="$serving/ixformer45-probe/ixformer:${LD_LIBRARY_PATH:-}"
        export VLLM_PLUGINS=iluvatar VLLM_ILUVATAR_ENABLE_STARTUP_PATCH=1
        if [[ "${HYBRID_MOE_ILU_FA_STARTUP:-0}" == 1 ]]; then
            export PYTHONPATH="$root/experiments/corex_vllm_startup:$PYTHONPATH"
            python -c 'import sys; from ixformer.contrib.vllm_flash_attn import flash_attn_varlen_func; assert sys.modules["vllm.vllm_flash_attn"].flash_attn_varlen_func is flash_attn_varlen_func'
        fi
        launcher="$serving/launch-vllm-qwen35.sh"
        ;;
    sglang)
        port=31080
        overlay="${SGLANG_FLAGOS_OVERLAY:-$serving/flagos-app-overlay}"
        [[ -d "$overlay/sglang" && -d "$overlay/sglang_fl" ]]
        export PYTHONPATH="$overlay:${PYTHONPATH:-}"
        export SGLANG_IS_FLASHINFER_AVAILABLE=false
        export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
        launcher="$serving/launch-qwen35.sh"
        ;;
    *)
        printf 'Unknown engine: %s\n' "$engine" >&2
        exit 2
        ;;
esac
mode="${HYBRID_MOE_SERVICE_MODE:-smoke}"
client="$serving/probe-http.py"
if [[ "$mode" != smoke ]]; then
    client="$root/experiments/qwen35_http_gate.py"
fi
if [[ "$mode" == diagnostic ]]; then
    export HYBRID_MOE_DIAGNOSTIC_MARKER="$output/request-started"
fi
exec python "$root/experiments/run_service_probe.py" --port "$port" \
    --client "$client" --output "$output" --mode "$mode" \
    --startup-timeout "${HYBRID_MOE_SERVICE_STARTUP_TIMEOUT:-300}" \
    --lock "$root/logs/ep16-device.lock" -- bash "$launcher"
