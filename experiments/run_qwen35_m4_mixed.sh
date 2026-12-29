#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serving="$root/serving-corex500"
out="${1:?Provide a new absolute output prefix}"
probe="${2:?Provide the completed communication probe directory}"
only=",${M4_ONLY:-fixed0,fixed1,fixed2,fixed4,acceptance,expert,communication},"
want() { [[ "$only" == *",$1,"* ]]; }

cd "$root"
source "$serving/activate.sh"
python - "$probe" <<'PY'
import json
import re
import sys
from pathlib import Path

probe = Path(sys.argv[1])
rows = [json.loads(line)["results"][0]
        for line in (probe / "http.jsonl").read_text().splitlines()]
assert [row["completion_tokens"] for row in rows] == [1, 8], rows
assert all(row["stream_done"] for row in rows), rows
assert "Paris" in rows[1]["text"], rows
log = (probe / "server.log").read_text()
observations = re.findall(
    r"M4_BUDGET mode=communication batch=\d+ steps=(\d+) .*? ep_ms=([\d.]+)", log
)
assert {int(step) for step, ep_ms in observations if float(ep_ms) > 0} == {1, 2, 4}, observations
PY

export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_MTP_MEM_FRACTION=0.6
export HYBRID_MOE_MTP_SKIP_WARMUP=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1
export HYBRID_MOE_SERVICE_MODE=mixed HYBRID_MOE_NAN_PROBE=0 HYBRID_MOE_MTP_STAGE_TRACE=0
export PYTHONPATH="$serving/flagos-gems-5.4:$serving/flagos-sglang-deps:$root/experiments:${PYTHONPATH:-}"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors

for steps in 0 1 2 4; do
    want "fixed$steps" || continue
    printf 'START fixed%s\n' "$steps"
    HYBRID_MOE_ONLINE_MTP_STEPS="$steps" bash experiments/run_qwen35_sglang_ep.sh "$out-fixed$steps"
done

export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1
export HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_ONLINE_MTP_STEPS=1
export PYTHONPATH="$serving/flagos-app-overlay:$PYTHONPATH"
mkdir -p "$out-config"
for mode in acceptance expert communication; do
    want "$mode" || continue
    export M4_ADAPTIVE_CONFIG="$out-config/$mode.json"
    python - "$mode" "$M4_ADAPTIVE_CONFIG" <<'PY'
import json
import sys
from pathlib import Path

mode, path = sys.argv[1:]
slot = dict(candidate_steps=[1, 2, 4], warmup_batches=0, update_interval=1)
Path(path).write_text(json.dumps(dict(
    {"1": slot, "4": slot, "8": slot}, mtp_budget_mode=mode
)))
PY
    printf 'START %s\n' "$mode"
    python experiments/run_service_probe.py --port 31080 \
        --client "$root/experiments/qwen35_http_gate.py" --output "$out-$mode" \
        --mode mixed --startup-timeout "${M4_STARTUP_TIMEOUT:-900}" --lock "$root/logs/ep16-device.lock" -- \
        bash "$serving/launch-qwen35-m4-adaptive.sh"
done
