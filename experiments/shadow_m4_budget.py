"""Offline shadow scoring of MtpBudget candidates from P0 M4_PAIR records."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

STEP_ARMS = {2: "fixed2", 4: "fixed4"}


def tagged(path, marker):
    return [json.loads(line.split(marker, 1)[1])
            for line in path.read_text(errors="replace").splitlines()
            if marker in line]


def load_windows(service):
    windows = defaultdict(dict)
    for line in (service / "client.log").read_text().splitlines():
        if not line.startswith("M4_PAIR_WINDOW ") or " 0 " not in line:
            continue
        parts = line.split()
        windows[parts[3]][parts[1]] = int(parts[4])
    return windows


def load_of(windows, epoch_ns):
    for load, span in windows.items():
        if "start" in span and "end" in span and span["start"] <= epoch_ns <= span["end"]:
            return load
    return None


def bucket_stats(records):
    if not records:
        return None
    commits, verify, expert, ep = zip(*[(r["commits"], r["verify_ms"], r["expert_ms"], r["ep_ms"])
                                        for r in records])
    return dict(samples=len(records), commits=median(commits), verify_ms=median(verify),
                expert_ms=median(expert), ep_ms=median(ep))


def score(costs, mode):
    rows = {}
    for step, cost in costs.items():
        if cost is None:
            continue
        if mode == "acceptance":
            value = cost["commits"]
        elif mode == "expert":
            value = cost["commits"] / max(cost["verify_ms"] - cost["ep_ms"], cost["expert_ms"], 0.001)
        else:
            value = cost["commits"] / max(cost["verify_ms"], cost["expert_ms"], 0.001)
        rows[step] = round(value, 6)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--reps", default="rep2,rep3,rep4")
    args = parser.parse_args()
    prefix = Path(args.prefix)

    tables = defaultdict(dict)
    for rep in args.reps.split(","):
        for step, arm in STEP_ARMS.items():
            service = prefix.parent / f"{prefix.name}-{rep}" / arm / "service"
            if not (service / "server.log").exists():
                continue
            windows = load_windows(service)
            estimates = defaultdict(list)
            for record in tagged(service / "server.log", "M4_PAIR "):
                load = load_of(windows, record["epoch_ns"])
                item = record.get("estimates", {}).get(str(step))
                if load is None or item is None:
                    continue
                estimates[(load, record["batch"])].append(item)
            for key, items in estimates.items():
                tables[(rep,) + key][step] = bucket_stats(items)

    buckets = []
    for key in sorted(tables):
        costs = tables[key]
        entry = dict(rep=key[0], load=key[1], batch=key[2],
                     costs={str(step): cost for step, cost in sorted(costs.items())})
        entry["recommend"] = {mode: max(score(costs, mode), key=score(costs, mode).get)
                              if score(costs, mode) else None
                              for mode in ("acceptance", "expert", "communication")}
        entry["score"] = {mode: score(costs, mode)
                          for mode in ("acceptance", "expert", "communication")}
        entry["covered"] = len([c for c in costs.values() if c is not None]) == len(STEP_ARMS)
        buckets.append(entry)

    pairs = [b for b in buckets if b["covered"]]
    flips = [b for b in pairs if b["recommend"]["acceptance"] != b["recommend"]["communication"]]
    print(json.dumps(dict(
        buckets=buckets,
        coverage=dict(total=len(buckets), both=len(pairs)),
        flips=len(flips),
        flip_keys=[dict(rep=b["rep"], load=b["load"], batch=b["batch"]) for b in flips],
        recommendation_counts={mode: dict(sorted({str(v): sum(
            1 for b in buckets if b["recommend"][mode] == v) for v in (2, 4)}.items()))
            for mode in ("acceptance", "expert", "communication")},
    ), indent=2))


if __name__ == "__main__":
    main()
