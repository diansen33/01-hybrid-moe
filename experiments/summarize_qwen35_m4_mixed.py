"""Compare the scored M4 mixed-arrival runs against the MTP-off run."""

import argparse
from itertools import zip_longest
import json
from math import ceil
from pathlib import Path


FIXED = ("fixed0", "fixed1", "fixed2", "fixed4")
ADAPTIVE = ("acceptance", "expert", "communication")


def read_runs(prefix, variant):
    path = Path(f"{prefix}-{variant}") / "http.jsonl"
    runs = {row["load"]: row for row in map(json.loads, path.read_text().splitlines())}
    if set(runs) != {"spaced", "burst"}:
        raise ValueError(f"Expected both arrival profiles in {path}")
    return runs


def compare_requests(reference, observed):
    requests = {row["request"]: row for row in observed}
    count = len(reference)
    expected = {row["request"] for row in reference}
    if len(observed) != count or set(requests) != expected:
        raise ValueError(f"Expected {count} distinct requests per arrival profile")
    mismatches = []
    for expected in reference:
        actual = requests[expected["request"]]
        if (actual["workload"], actual["arrival_s"]) != (expected["workload"], expected["arrival_s"]):
            raise ValueError(f"Arrival trace differs at request {expected['request']}")
        has_ids = "streamed_token_ids" in expected
        if has_ids != ("streamed_token_ids" in actual):
            raise ValueError("Cannot compare token IDs with token text")
        field = "streamed_token_ids" if has_ids else "streamed_tokens"
        for index, (before, after) in enumerate(zip_longest(expected[field], actual[field])):
            if before != after:
                mismatches.append(dict(request=actual["request"], workload=actual["workload"],
                                       token_index=index, expected=before, actual=after))
                break
    return mismatches


def p95(values):
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def summarize(prefix):
    variants = [name for name in FIXED + ADAPTIVE
                if (Path(f"{prefix}-{name}") / "http.jsonl").exists()]
    if "fixed0" not in variants:
        raise ValueError(f"Missing fixed0 reference under {prefix}")
    runs = {variant: read_runs(prefix, variant) for variant in variants}
    summary = {}
    for load, reference in runs["fixed0"].items():
        scores = {}
        for variant, profiles in runs.items():
            row = profiles[load]
            results = row["results"]
            if len(results) != 8 or len(reference["results"]) != 8:
                raise ValueError("Expected eight requests in the authority arrival profile")
            scores[variant] = dict(
                throughput_token_s=row["output_token_s"],
                goodput_token_s=row["goodput_token_s"],
                p95_ttft_ms=p95([r["ttft_ms"] for r in results]),
                p95_tpot_ms=p95([r["tpot_ms"] for r in results]),
                token_mismatches=compare_requests(reference["results"], results),
            )
            mismatches = scores[variant]["token_mismatches"]
            scores[variant]["first_divergence_index"] = (
                min(item["token_index"] for item in mismatches) if mismatches else None)
        fixed = [variant for variant in variants if variant in FIXED]
        candidates = [variant for variant in fixed if variant != "fixed0"]
        best_fixed = max(candidates or fixed,
                         key=lambda v: (scores[v]["goodput_token_s"],
                                        scores[v]["throughput_token_s"]))
        matching_fixed = [variant for variant in fixed
                          if not scores[variant]["token_mismatches"]]
        comparison = "token_ids" if "streamed_token_ids" in reference["results"][0] else "token_text"
        summary[load] = dict(best_fixed=best_fixed, matching_fixed=matching_fixed,
                             comparison=comparison, variants=scores)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.prefix), ensure_ascii=False, indent=2))
