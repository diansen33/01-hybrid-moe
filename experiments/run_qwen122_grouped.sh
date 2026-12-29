#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?Provide a new absolute run directory}"
residency="${2:-paired}"
case "$residency" in
    paired|bf16|w4a16) ;;
    *) echo "Expected paired, bf16, or w4a16" >&2; exit 2 ;;
esac
source "$root/env.sh"
mkdir "$out"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYBRID_MOE_GROUPED_ONLY=1
exec flock -n "$root/logs/ep16-device.lock" python -u -m torch.distributed.run \
    --standalone --nproc-per-node=16 "$root/experiments/qwen35_grouped_e2e.py" \
    "$out" ep16 -1 "$root/models/Qwen3.5-122B-A10B" "$residency" >"$out/run.log" 2>&1
