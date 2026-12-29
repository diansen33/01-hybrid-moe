#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output directory}"
mode="${2:?Specify fixed2, fixed4, acceptance, expert, or communication}"
count="${3:?Specify client fanout and max running requests}"
threshold="${4:?Specify hierarchy threshold in Verify rows}"
order="${5:-01}"
cd "$root"
source "$serving/activate.sh"
mkdir "$out"

export PYTHONPATH="$serving/flagos-app-overlay:$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION="${HYBRID_MOE_MTP_MEM_FRACTION:-0.6}"
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export M4_PAIR_VERIFY=1 M4_MIXED_CONCURRENCY="$count" M4_MIXED_LOADS=burst
export HYBRID_MOE_HIER_MIN_TOKENS="$threshold"
export M4_PAIR_WARMUP_GAP=0 M4_MIXED_GAPS=4,0.005
export M4_HTTP_READ_TIMEOUT=1200 M4_CLIENT_TIMEOUT=3600

flags=(--max-running-requests "$count" --decode-log-interval 1)
case "$mode" in
    fixed2|fixed4)
        export HYBRID_MOE_ONLINE_MTP_STEPS="${mode#fixed}"
        (( count * (HYBRID_MOE_ONLINE_MTP_STEPS + 1) >= threshold ))
        ;;
    acceptance|expert|communication)
        export HYBRID_MOE_ONLINE_MTP_STEPS=1
        python - "$mode" "$out/adaptive.json" "$count" <<'PY'
import json
from pathlib import Path
import sys

mode, path, cap = sys.argv[1:]
slot = dict(candidate_steps=[1, 2, 4], warmup_batches=0, update_interval=1)
Path(path).write_text(json.dumps({"1": slot, cap: slot, "mtp_budget_mode": mode}))
PY
        flags+=(--speculative-adaptive --speculative-adaptive-config "$out/adaptive.json")
        ;;
    *) exit 2 ;;
esac
case "$order" in
    01) arms=(0 1) ;;
    10) arms=(1 0) ;;
    1) arms=(1) ;;  # One-arm functional trigger at a small threshold.
    *) exit 2 ;;
esac
{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'mode=%s count=%s threshold=%s order=%s cache=%s\n' "$mode" "$count" "$threshold" "$order" "$TRITON_CACHE_DIR"
    python -c 'import triton; print(triton.__version__, triton.__file__)'
} > "$out/setup.log"
for hier in "${arms[@]}"; do
    printf 'START hier%s %s\n' "$hier" "$(date -Is)"
    HYBRID_MOE_ONLINE_HIER_COMBINE="$hier" python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_http_gate.py" --output "$out/hier$hier" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35.sh" "${flags[@]}"
    printf 'END hier%s %s\n' "$hier" "$(date -Is)"
done
if [[ "$order" == 1 ]]; then
    python experiments/summarize_qwen35_m4_followup.py trigger "$out" > "$out/report.json"
else
    python experiments/summarize_qwen35_m4_followup.py pair "$out" > "$out/report.json"
fi
