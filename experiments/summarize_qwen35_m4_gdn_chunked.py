"""Compare greedy token IDs of the chunked and single-pass prefill arms."""

import json
import sys
from pathlib import Path


def load(path):
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["rid"]: row for run in runs for row in run.get("results", [])}


def main():
    root = Path(sys.argv[1])
    arms = {name: load(root / name / "service" / "http.jsonl") for name in ("chunked64", "single")}
    report = {}
    for rid in sorted(set(arms["chunked64"]) | set(arms["single"])):
        left, right = arms["chunked64"].get(rid), arms["single"].get(rid)
        if left is None or right is None:
            report[rid] = dict(missing=dict(chunked64=left is None, single=right is None))
            continue
        first = next((i for i, (a, b) in enumerate(zip(left["output_ids"], right["output_ids"]))
                      if a != b), None)
        report[rid] = dict(
            prompt_tokens=dict(chunked64=left["prompt_tokens"], single=right["prompt_tokens"]),
            completion_tokens=dict(chunked64=left["completion_tokens"],
                                   single=right["completion_tokens"]),
            first_id_diff=first,
            identical=left["output_ids"] == right["output_ids"],
            text_identical=left["text"] == right["text"],
            chunked_ids=left["output_ids"], single_ids=right["output_ids"],
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
