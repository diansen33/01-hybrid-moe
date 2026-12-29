#!/usr/bin/env bash
# M4 frontier batch: active-batch cost curve, matched-row points, route sampling.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?output dir}
shift
server_args=("$@")
serving="$root/serving-corex500/launch-qwen35.sh"
phase=${M4_FRONTIER_PHASE:-a}
arms=${M4_FRONTIER_ARMS:-fixed0,fixed2,fixed4}
bs=${M4_FRONTIER_BS:-8,32,64}

cd "$root"
source "$root/serving-corex500/activate.sh" || exit
# Keep identical to experiments/run_qwen35_m4_p0.sh: the overlay and dep paths
# carry the FP32 reduction overlay and the sgl_kernel build.
export PYTHONPATH="$root/serving-corex500/flagos-app-overlay:$root/serving-corex500/flagos-gems-5.4:$root/serving-corex500/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1

export HYBRID_MOE_SERVICE_MODE=mixed HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export M4_HTTP_READ_TIMEOUT=${M4_HTTP_READ_TIMEOUT:-900}
if [[ "$phase" == eval ]]; then
    export M4_CLIENT_TIMEOUT=${M4_CLIENT_TIMEOUT:-14400}
else
    export M4_CLIENT_TIMEOUT=${M4_CLIENT_TIMEOUT:-1800}
fi
export M4_MIXED_LOADS=${M4_MIXED_LOADS:-spaced,burst} M4_MIXED_GAPS=4.0,0.25
export M4_REQUEST_BUDGET=0 M4_REQUEST_COHORT=0
export M4_PAIR_VERIFY=1 M4_NUMERIC_PROBE=0
export M4_MIXED_MAX_TOKENS=${M4_MIXED_MAX_TOKENS:-128}
export HYBRID_MOE_MTP_MEM_FRACTION=${HYBRID_MOE_MTP_MEM_FRACTION:-0.55}
export M4_STARTUP_TIMEOUT=${M4_STARTUP_TIMEOUT:-2700}
if [[ "$phase" == route ]]; then
    unset M4_WARMUP_MAX
else
    export M4_WARMUP_MAX=${M4_WARMUP_MAX:-2}
fi

mkdir -p "$out"
{
    hostname
    cat /proc/sys/kernel/random/boot_id
    printf 'phase=%s bs=%s arms=%s max_tokens=%s mem=%s scope=%s\n' \
        "$phase" "$bs" "$arms" "$M4_MIXED_MAX_TOKENS" "$HYBRID_MOE_MTP_MEM_FRACTION" \
        "${M4_TRACE_SCOPE:-}"
} >> "$out/setup.log"

failed=0
run_point() {
    local name=$1 B=$2 steps=$3 mode=$4 layout=$5
    local dir="$out/$name"
    mkdir -p "$dir/config"
    local adaptive=()
    if [[ -n "$mode" ]]; then
        local config="$dir/config/adaptive.json"
        python - "$config" "$mode" "$steps" "$B" <<'PY'
import json
import sys
from pathlib import Path

mode, steps, batch = sys.argv[2:]
slot = dict(candidate_steps=[int(steps)], warmup_batches=0, update_interval=1)
Path(sys.argv[1]).write_text(json.dumps(dict({batch: slot}, mtp_budget_mode=mode)))
PY
        adaptive=(--speculative-adaptive --speculative-adaptive-config "$config")
    fi
    local client=(--client "$root/experiments/qwen35_http_gate.py" --mode mixed)
    if [[ "$phase" == eval ]]; then
        client=(--client "$root/experiments/qwen35_service_eval.py" --mode service_eval
                --manifest "${M4_EVAL_MANIFEST:?absolute test manifest}"
                --warmup "${M4_EVAL_WARMUP:?absolute calibration manifest}"
                --rate "${M4_EVAL_RATE:?requests per second}")
    fi
    local launcher_steps=$steps
    if (( steps == 3 || steps > 4 )); then
        launcher_steps=0
        adaptive+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
                   --speculative-num-steps "$steps" --speculative-num-draft-tokens "$((steps + 1))"
                   --skip-server-warmup)
    fi
    printf 'START %s %s\n' "$name" "$(date -Is)"
    M4_PACKED_CONTINUOUS=$layout M4_MAX_RUNNING=$B M4_MIXED_CONCURRENCY=$B HYBRID_MOE_ONLINE_MTP_STEPS=$launcher_steps \
        python "$root/experiments/run_service_probe.py" --port 31080 \
        "${client[@]}" --output "$dir/service" \
        --startup-timeout "$M4_STARTUP_TIMEOUT" \
        --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving" --max-running-requests "$B" --decode-log-interval 1 "${adaptive[@]}" "${server_args[@]}"
    local rc=$?
    printf 'END %s rc=%s %s\n' "$name" "$rc" "$(date -Is)"
    if (( rc != 0 )); then
        failed=1
    fi
}

run_arm() {
    local arm=$1 batch=$2 steps mode=fixed layout=0
    case "$arm" in
        fixed0) steps=0; mode="" ;;
        fixed1|fixed2|fixed3|fixed4|fixed6|fixed8) steps=${arm#fixed} ;;
        packed4) steps=4; layout=1 ;;
        native5|packed5|truncate35|packed35|uniform4)
            if [[ "$phase" != a || -n "${M4_PACKED_VERIFY_WIDTHS:-}" ]]; then
                echo "$arm requires phase a without snapshot probes" >&2
                exit 2
            fi
            steps=4
            layout=$arm
            ;;
        *) echo "Unknown arm $arm" >&2; exit 2 ;;
    esac
    run_point "b$batch-$arm" "$batch" "$steps" "$mode" "$layout"
}

case "$phase" in
    a|eval)
        if [[ "$phase" == eval ]]; then
            export M4_PAIR_VERIFY=0
        fi
        IFS=, read -ra blist <<< "$bs"
        IFS=, read -ra alist <<< "$arms"
        for B in "${blist[@]}"; do
            for arm in "${alist[@]}"; do
                run_arm "$arm" "$B"
            done
        done
        ;;
    match)
        IFS=, read -ra mlist <<< "${M4_FRONTIER_MATCH_POINTS:-match-b24-fixed4,match-b40-fixed2}"
        for name in "${mlist[@]}"; do
            case "$name" in
                match-b24-fixed4) run_point "$name" 24 4 fixed 0 ;;
                match-b40-fixed2) run_point "$name" 40 2 fixed 0 ;;
            esac
        done
        ;;
    route)
        export M4_NUMERIC_PROBE=1 M4_TRACE_SCOPE=route M4_TRACE_FULL_BATCH=1 M4_PAIR_VERIFY=1
        export M4_MIXED_LOADS=burst
        export M4_TRACE_RIDS=${M4_TRACE_RIDS:-m4-numerics-spaced-1,m4-numerics-spaced-5}
        IFS=, read -ra rblist <<< "${M4_FRONTIER_ROUTE_BS:-8,32}"
        for B in "${rblist[@]}"; do
            export M4_NUMERIC_DUMP="$out/b$B-fixed4-route/numeric"
            run_point "b$B-fixed4-route" "$B" 4 fixed 0
        done
        ;;
    *)
        echo "Unknown M4_FRONTIER_PHASE=$phase" >&2
        exit 2
        ;;
esac
echo "PHASE DONE $phase $(date -Is)"
exit "$failed"
