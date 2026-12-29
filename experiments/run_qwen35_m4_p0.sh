#!/usr/bin/env bash
# M4-P0: four-arm correctness gate and three alternating performance pairs.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
prefix="${1:?Provide a new absolute output prefix}"
set_name="${M4_P0_SET:?gate|rep1|rep2|rep3}"
out="$prefix-$set_name"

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
export M4_NUMERIC_PROBE=0 M4_PAIR_VERIFY="${M4_PAIR_VERIFY:-1}"
export M4_PAIR_WARMUP_GAP="${M4_PAIR_WARMUP_GAP:-}"
export M4_REQUEST_BUDGET=0 M4_REQUEST_COHORT=0

{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'p0_set=%s mem=%s gaps=%s concurrency=%s probe=%s pair=%s\n' \
        "$set_name" "$HYBRID_MOE_MTP_MEM_FRACTION" "$M4_MIXED_GAPS" \
        "$M4_MIXED_CONCURRENCY" "$M4_NUMERIC_PROBE" "$M4_PAIR_VERIFY"
} > "$out/setup.log"

case "$set_name" in
    gate) arms=(fixed0 fixed2 fixed4 adaptive) ;;
    rep1) arms=(fixed0 fixed2 fixed4 adaptive) ;;
    rep2) arms=(adaptive fixed4 fixed2 fixed0) ;;
    rep3) arms=(fixed2 fixed0 adaptive fixed4) ;;
    rep4) arms=(adaptive fixed0 fixed4 fixed2) ;;
    ablation) arms=(fixed4 adaptive expert communication) ;;
    p1a) arms=(fixed4 expert communication) ;;
    p1b) arms=(communication expert fixed4) ;;
    sanity) arms=(fixed4) ;;
    *) echo "Unknown M4_P0_SET=$set_name" >&2; exit 2 ;;
esac

for arm in "${arms[@]}"; do
    case "$arm" in
        fixed0) steps=0; mode=""; candidates="" ;;
        fixed2) steps=2; mode=fixed; candidates=2 ;;
        fixed4) steps=4; mode=fixed; candidates=4 ;;
        adaptive) steps=4; mode=acceptance; candidates=2,4 ;;
        expert) steps=4; mode=expert; candidates=2,4 ;;
        communication) steps=4; mode=communication; candidates=2,4 ;;
    esac
    dir="$out/$arm"
    mkdir -p "$dir/config"
    adaptive=()
    if [[ -n "$mode" ]]; then
        config="$dir/config/adaptive.json"
        python - "$config" "$mode" "$candidates" <<'PY'
import json
import sys
from pathlib import Path

mode, candidates = sys.argv[2], [int(item) for item in sys.argv[3].split(",")]
slot = dict(candidate_steps=candidates, warmup_batches=0, update_interval=1)
Path(sys.argv[1]).write_text(json.dumps(dict(
    {"1": slot, "8": slot}, mtp_budget_mode=mode)))
PY
        adaptive=(--speculative-adaptive --speculative-adaptive-config "$config")
    fi
    printf 'START %s %s %s\n' "$arm" "$set_name" "$(date -Is)"
    HYBRID_MOE_ONLINE_MTP_STEPS="$steps" \
        python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_http_gate.py" --output "$dir/service" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" \
        --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35.sh" --max-running-requests "${M4_MAX_RUNNING:-8}" --decode-log-interval 1 \
        "${adaptive[@]}"
    printf 'END %s %s %s\n' "$arm" "$set_name" "$(date -Is)"
done
