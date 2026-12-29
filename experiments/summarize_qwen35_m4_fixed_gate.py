"""Compare fixed-step gate verify snapshots and token IDs across the two arms."""

import json
from pathlib import Path
import sys


def tagged(path, tag):
    prefix = tag + " "
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith(prefix):
            yield json.loads(line[len(prefix):])


def pair_map(path):
    mapping = {}
    for row in tagged(path, "M4_PAIR_REQUEST"):
        if row.get("rid"):
            mapping[row["rid"]] = dict(load=row["load"], warmup=row["warmup"],
                                       request=row["request"], workload=row["workload"])
    return mapping


def verify_runs(path, mapping):
    runs = {}
    for row in tagged(path, "M4_NUMERIC"):
        key = mapping.get(row["rid"])
        if key is None or key["warmup"]:
            continue
        index = len(row["prefix"])
        runs.setdefault((key["load"], key["workload"], key["request"]), {})[index] = row
    return runs


def compare(left, right):
    fields = ("width", "positions", "draft_ids", "accepted_drafts", "committed")
    first = None
    diffs = []
    for index in sorted(left.keys() & right.keys()):
        a, b = left[index], right[index]
        for field in fields:
            if a.get(field) != b.get(field):
                diffs.append(dict(index=index, field=field, arm_a=a.get(field), arm_b=b.get(field)))
        rows_a, rows_b = a["rows"], b["rows"]
        for node, (ra, rb) in enumerate(zip(rows_a, rows_b)):
            for field in ("top_ids", "top_scores", "predicted", "node", "candidate_scores"):
                if ra.get(field) != rb.get(field):
                    diffs.append(dict(index=index, field=f"rows[{node}].{field}",
                                      arm_a=ra.get(field), arm_b=rb.get(field)))
        if len(rows_a) != len(rows_b):
            diffs.append(dict(index=index, field="rows.length",
                              arm_a=len(rows_a), arm_b=len(rows_b)))
        first = first or (diffs[0] if diffs else None)
    return dict(first_difference=first, differences=diffs,
                common_steps=len(left.keys() & right.keys()),
                missing=[sorted(left.keys() - right.keys()), sorted(right.keys() - left.keys())])


def main(out):
    out = Path(out)
    arms = {arm: out / arm / "server.log" for arm in ("batch", "cohort")}
    maps = {arm: pair_map(out / arm / "client.log") for arm in arms}
    runs = {arm: verify_runs(log, maps[arm]) for arm, log in arms.items()}
    keys = sorted(set(runs["batch"]) & set(runs["cohort"]))
    report = dict(widths={arm: sorted({row["width"] for rows in runs[arm].values()
                                      for row in rows.values()}) for arm in arms},
                  steps={}, comparisons={})
    for arm, log in arms.items():
        steps = sorted({row["steps"] for row in tagged(log, "M4_PAIR")})
        report["steps"][arm] = steps
    for key in keys:
        report["comparisons"]["/".join(map(str, key))] = compare(runs["batch"][key], runs["cohort"][key])
    missing = sorted(set(runs["batch"]) ^ set(runs["cohort"]))
    report["unaligned"] = ["/".join(map(str, key)) for key in missing]
    return report


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), ensure_ascii=False, indent=2, allow_nan=False))
