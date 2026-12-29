"""Gate and summarize M4-P0 correctness/perf runs."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import re
from statistics import median


ARMS = ("fixed0", "fixed2", "fixed4", "adaptive")
LOADS = ("spaced", "burst")

# MTP-off sites where the same prompt and shared prefix yield the same BF16 value
# for two candidates. Candidates are MTP-off's own observed Top-1 values; margin is
# the Top-2 gap in BF16 ULP at the logit magnitude; cascade_max is the last index
# that may differ before both paths must reconverge (6,7,8 differ, 9 matches).
AMBIGUITY_SITES = {
    ("spaced", 1, 6): dict(candidates=(12, 6027), margin_ulp=0.0, top2=(6027, 12),
                           logits=(25.0, 24.625), cascade_max=8,
                           evidence="p0c rep2 spaced-5 exact tie 24.625==24.625 (vocab max hits "
                                    "{12,6027}); 214920/215656 decode+verify; "
                                    "195430/193829/220424 vs 214920/215656 MTP-off ids"),
    ("spaced", 5, 6): dict(candidates=(12, 6027), margin_ulp=0.0, top2=(6027, 12),
                           logits=(25.0, 24.625), cascade_max=8,
                           evidence="p0c rep2 spaced-5 exact tie 24.625==24.625 (vocab max hits "
                                    "{12,6027}); 214920/215656 decode+verify; "
                                    "195430/193829/220424 vs 214920/215656 MTP-off ids"),
}
# code_review index 9: two candidates tie at 24.25 in 7 of 8 captures
# (p0d 172456); one 1-row batch gave 9417 ahead by 1 ULP. Substitution is a
# single token, both paths match again from index 10.
for _load in ("spaced", "burst"):
    for _request in (3, 7):
        AMBIGUITY_SITES[(_load, _request, 9)] = dict(
            candidates=(1141, 9417), margin_ulp=0.0, top2=(9417, 1141),
            logits=(24.25, 24.25), cascade_max=9,
            evidence="p0d 172456 rep1/rep2: logits[9417]==logits[1141]==24.25 exact tie "
                     "(vocab maxima only these two); rep1 burst req7 had 1-row batch, "
                     "9417 ahead by 1 ULP; MTP-off emitted both 1141 and 9417")


def tagged(path, marker):
    return [json.loads(line.split(marker, 1)[1])
            for line in path.read_text(errors="replace").splitlines()
            if marker in line]


def scored_bounds(service):
    bounds = {}
    for line in (service / "client.log").read_text().splitlines():
        if line.startswith("M4_PAIR_WINDOW ") and " 0 " in line:
            parts = line.split()
            bounds.setdefault(parts[3], {})[parts[1]] = int(parts[4])
    return bounds


def quantile(values, fraction):
    values = sorted(values)
    return values[ceil(len(values) * fraction) - 1]


def arm_report(arm):
    service = arm / "service"
    if not (service / "http.jsonl").exists():
        return dict(complete=False)
    runs = {row["load"]: row for row in
            map(json.loads, (service / "http.jsonl").read_text().splitlines())}
    log = (service / "server.log").read_text(errors="replace")
    pair = tagged(service / "server.log", "M4_PAIR ")
    budget = []
    for match in re.finditer(
            r"M4_BUDGET mode=(\w+) batch=(\d+) steps=(\d+) next=(\d+) "
            r"accepted=(\[[^]]*\]) verify_ms=([\d.]+) expert_ms=([\d.]+) ep_ms=([\d.]+)", log):
        budget.append(dict(batch=int(match.group(2)), steps=int(match.group(3)),
                           next=int(match.group(4)), accepted=json.loads(match.group(5)),
                           verify_ms=float(match.group(6)), expert_ms=float(match.group(7)),
                           ep_ms=float(match.group(8))))
    requests = tagged(service / "client.log", "M4_PAIR_REQUEST ") if pair else []
    report = dict(complete=set(runs) == set(LOADS))
    if not report["complete"]:
        return report
    report["loads"] = {}
    for load in LOADS:
        row = runs[load]
        results = row["results"]
        bounds = scored_bounds(service).get(load, {})
        if pair:
            records = [record for record in pair
                       if "start" in bounds and bounds["start"] <= record["epoch_ns"] <= bounds["end"]]
            rids = {item["rid"] for item in requests if item["warmup"] == 0 and item["load"] == load}
            seen = {rid for record in records for rid in record["rids"]}
            bad_shape = [record["epoch_ns"] for record in records
                         if len(record["accepted"]) != len(record["rids"])
                         or len(record["accepted"]) != record["batch"]]
        else:
            records, rids, seen, bad_shape = budget, set(), set(), []
        report["loads"][load] = dict(
            requests=len(results),
            ids={str(item["request"]): item["streamed_token_ids"] for item in results},
            throughput_token_s=row["output_token_s"],
            goodput_token_s=row["goodput_token_s"],
            ttft_ms={name: quantile([item["ttft_ms"] for item in results], fraction)
                     for name, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))},
            tpot_ms={name: quantile([item["tpot_ms"] for item in results], fraction)
                     for name, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))},
            steps=Counter(record["steps"] for record in records),
            transitions=Counter(f"{record['steps']}->{record['next']}" for record in records),
            stage_ms={name: median([record[name] for record in records]) if records else None
                      for name in ("verify_ms", "expert_ms", "ep_ms")},
            accepted_per_req=median([sum(record["accepted"]) / len(record["accepted"])
                                     for record in records if record["accepted"]]) if records else None,
            batch_rows=median([record["batch"] for record in records]) if records else None,
            verify_rounds=len(records),
            stage_scope="scored_window" if pair else "all_rounds",
            rid_mismatch=sorted(seen - rids) + sorted(rids - seen)
            if pair and rids != {None} else None,
            bad_shape_rounds=len(bad_shape) if pair else None,
        )
    return report


def classify(before, after, load, request):
    strict, ambiguity, cascade = [], [], []
    state, limit = None, None
    for index, (expected, actual) in enumerate(zip(before, after)):
        if expected == actual:
            state, limit = None, None
            continue
        if state == "numerical_ambiguity":
            if index <= limit:
                cascade.append(dict(index=index, expected=expected, actual=actual, of=state))
                continue
            strict.append(dict(index=index, expected=expected, actual=actual,
                               kind="cascade_overrun"))
            state, limit = "token_mismatch", None
            continue
        if state is not None:
            cascade.append(dict(index=index, expected=expected, actual=actual, of=state))
            continue
        site = AMBIGUITY_SITES.get((load, request, index))
        if site and expected in site["candidates"] and actual in site["candidates"]:
            ambiguity.append(dict(index=index, expected=expected, actual=actual,
                                  kind="ambiguity", site=list(site["candidates"]),
                                  margin_ulp=site["margin_ulp"], top2=list(site["top2"]),
                                  logits=list(site["logits"]), evidence=site["evidence"]))
            state, limit = "numerical_ambiguity", site["cascade_max"]
        else:
            strict.append(dict(index=index, expected=expected, actual=actual))
            state = "token_mismatch"
    if len(before) != len(after):
        strict.append(dict(index=min(len(before), len(after)), expected=None, actual=None,
                           kind="length"))
    return strict, ambiguity, cascade


def compare(sets, reference):
    result = {}
    if not reference.get("complete"):
        return {name: {arm: dict(complete=False) for arm in arms} for name, arms in sets.items()}
    for name, arms in sets.items():
        result[name] = {}
        for arm, data in arms.items():
            if not data.get("complete"):
                result[name][arm] = dict(complete=False)
                continue
            per_load = {}
            for load in LOADS:
                expected = reference["loads"][load]["ids"]
                actual = data["loads"][load]["ids"]
                diffs, ambiguous, cascade = [], [], []
                for request in sorted(expected, key=int):
                    strict, soft, tail = classify(expected[request], actual[request],
                                                  load, int(request))
                    for item in strict:
                        diffs.append(dict(request=int(request), **item))
                    for item in soft:
                        ambiguous.append(dict(request=int(request), **item))
                    for item in tail:
                        cascade.append(dict(request=int(request), **item))
                per_load[load] = dict(token_mismatches=diffs,
                                      numerical_ambiguity=ambiguous,
                                      cascade=cascade,
                                      identical=not diffs and len(expected) == len(actual),
                                      strict_identical=not diffs and not ambiguous
                                      and len(expected) == len(actual))
            result[name][arm] = per_load
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    args = parser.parse_args()
    prefix = Path(args.prefix)
    sets = {}
    for name in ("gate", "rep1", "rep2", "rep3", "rep4"):
        root = Path(f"{prefix}-{name}")
        sets[name] = {arm: arm_report(root / arm) for arm in ARMS}
    gate_ref = sets["gate"]["fixed0"]
    result = dict(sets=sets, ids=compare(sets, gate_ref))
    result["ids_by_rep"] = {
        name: compare({name: arms}, arms["fixed0"])[name]
        for name, arms in sets.items()
        if name.startswith("rep") and arms["fixed0"].get("complete")
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
