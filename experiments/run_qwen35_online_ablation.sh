#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?Provide a fresh absolute output prefix}"
shift
if (( $# == 0 )); then
    set -- native overlap grouped_bf16 w4a16
fi
export HYBRID_MOE_SERVICE_MODE=baseline HYBRID_MOE_STEADY_BASELINE=1
export HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1 HYBRID_MOE_NAN_PROBE=0
export HYBRID_MOE_EXTRA_BATCH_WARMUPS="${HYBRID_MOE_EXTRA_BATCH_WARMUPS:-2}"
export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-1200}"

for variant in "$@"; do
    overlap=0
    hierarchical=0
    experts=native
    mtp=0
    trigger=
    case "$variant" in
        native) ;;
        overlap) overlap=1; trigger=shared_overlap ;;
        hierarchical_combine) hierarchical=1; trigger=hierarchical_combine ;;
        grouped_bf16|w4a16) experts="$variant"; trigger="$variant" ;;
        mtp1|mtp2|mtp4) mtp="${variant#mtp}" ;;
        *) echo "Unsupported ablation variant: $variant" >&2; exit 2 ;;
    esac
    result="$out-$variant"
    HYBRID_MOE_ONLINE_OVERLAP="$overlap" HYBRID_MOE_ONLINE_EXPERTS="$experts" \
        HYBRID_MOE_ONLINE_MTP_STEPS="$mtp" HYBRID_MOE_ONLINE_HIER_COMBINE="$hierarchical" \
        bash "$root/experiments/run_qwen35_sglang_ep.sh" "$result"
    if [[ -n "$trigger" ]] && ! grep -Fq "\"mechanism\": \"$trigger\"" "$result/server.log"; then
        echo "No execution trace for $variant in $result/server.log" >&2
        exit 1
    fi
    if (( mtp > 0 )) && ! grep -Eq 'accept len: [0-9]+\.[0-9]+, accept rate:' "$result/server.log"; then
        echo "No native MTP acceptance statistics in $result/server.log" >&2
        exit 1
    fi
done
