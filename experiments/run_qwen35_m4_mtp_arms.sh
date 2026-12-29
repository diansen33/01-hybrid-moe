#!/usr/bin/env bash
# P4: Target Greedy equivalence across MTP-off, Fixed-1/2/4 and the adaptive controller.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output directory}"
cd "$root"
source "$serving/activate.sh"
mkdir "$out"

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
export M4_NUMERIC_PROBE=1 M4_TRACE_STEPS="${M4_TRACE_STEPS:-30}"
export M4_TRACE_RIDS="m4-mtp-zh_qa,m4-mtp-code_review"
export M4_MIXED_LOADS=spaced M4_MIXED_CONCURRENCY="${M4_MIXED_CONCURRENCY:-2}"
export M4_REQUEST_BUDGET=0 M4_REQUEST_COHORT=0
export M4_PAIR_VERIFY=0

{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'mode=adaptive_mtp_arms tokens=%s trace_steps=%s hier_min=%s\n' \
        "${M4_MTP_ARM_MAX_TOKENS:-24}" "$M4_TRACE_STEPS" "$HYBRID_MOE_HIER_MIN_TOKENS"
} > "$out/setup.log"

wanted="${M4_MTP_ARMS:-reference,fixed1,fixed2,fixed4,adaptive}"

run_arm() {
    local name="$1" steps="$2" mode="$3" candidates="$4"
    if [[ ",$wanted," != *",$name,"* ]]; then
        printf 'SKIP %s\n' "$name"
        return 0
    fi
    local dir="$out/$name"
    mkdir -p "$dir/numerics"
    local adaptive=()
    if [[ -n "$mode" ]]; then
        python - "$dir/adaptive.json" "$mode" "$candidates" <<'PY'
import json
import sys
from pathlib import Path

mode, candidates = sys.argv[2], [int(step) for step in sys.argv[3].split(",")]
slot = dict(candidate_steps=candidates, warmup_batches=0, update_interval=1)
Path(sys.argv[1]).write_text(json.dumps({"1": slot, "8": slot, "mtp_budget_mode": mode}))
PY
        adaptive=(--speculative-adaptive --speculative-adaptive-config "$dir/adaptive.json")
    fi
    printf 'START %s %s\n' "$name" "$(date -Is)"
    M4_NUMERIC_DUMP="$dir/numerics" HYBRID_MOE_ONLINE_HIER_COMBINE=0 \
        HYBRID_MOE_ONLINE_MTP_STEPS="$steps" \
        python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_m4_mtp_arms.py" --output "$dir/service" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35.sh" --max-running-requests 8 --decode-log-interval 1 "${adaptive[@]}"
    printf 'END %s %s\n' "$name" "$(date -Is)"
}

run_arm reference 0 "" ""
run_arm fixed1 1 fixed 1
run_arm fixed2 2 fixed 2
run_arm fixed4 4 fixed 4
run_arm adaptive "${M4_ADAPTIVE_INIT_STEPS:-4}" acceptance 2,4

python experiments/summarize_qwen35_m4_mtp_arms.py "$out" > "$out/report.json"
cat "$out/report.json"
