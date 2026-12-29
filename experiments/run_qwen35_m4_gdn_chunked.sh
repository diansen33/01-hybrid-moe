#!/usr/bin/env bash
# P1A model entry: chunked prefill at CHUNK_SIZE vs a single prefill chunk, same prompts.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?Provide a new absolute output directory}"
mkdir -p "$out"
cd "$root"
export M4_GDN_MAX_TOKENS="${M4_GDN_MAX_TOKENS:-24}"
M4_CHUNKED_PREFILL=64 bash "$root/experiments/run_qwen35_m4_gdn_capture.sh" "$out/chunked64"
bash "$root/experiments/run_qwen35_m4_gdn_capture.sh" "$out/single"
for arm in chunked64 single; do
    grep -o "#new-token: [0-9]*" "$out/$arm/service/server.log" | sort | uniq -c \
        > "$out/$arm/prefill-tokens.txt" || true
done
python "$root/experiments/summarize_qwen35_m4_gdn_chunked.py" "$out" > "$out/report.json"
cat "$out/report.json"
