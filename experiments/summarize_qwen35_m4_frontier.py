"""Summarize the M4 frontier batch into frontier.json and rounds.jsonl."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median


LOADS = ("spaced", "burst")


def quantile(values, fraction):
    values = sorted(values)
    return values[max(0, ceil(len(values) * fraction) - 1)]


def load_windows(service):
    windows = {}
    for line in (service / "client.log").read_text(errors="replace").splitlines():
        if not line.startswith("M4_PAIR_WINDOW ") or " 0 " not in line:
            continue
        parts = line.split()
        windows.setdefault(parts[3], {})[parts[1]] = int(parts[4])
    return windows


def load_of(windows, epoch_ns):
    for load, span in windows.items():
        if "start" in span and "end" in span and span["start"] <= epoch_ns <= span["end"]:
            return load
    return None


def fixed4_ceiling(rounds):
    """Count feasible short prefixes on observed Fixed-4 trajectories."""
    if any(row.get("widths") and min(row["widths"]) < 5 for row in rounds):
        return {}
    buckets = {}
    for row in rounds:
        if row["steps"] != 4:
            continue
        accepted = row["accepted"]
        batch = row["batch"]
        if batch <= 0 or len(accepted) != batch or any(n not in range(5) for n in accepted):
            raise ValueError(f"Invalid Fixed-4 acceptance at epoch {row['epoch_ns']}")
        bucket = buckets.setdefault(batch, dict(
            rounds=0, request_rounds=0, estimated_commits=0, uniform4_commits=0, exchange_upper=0,
            eligible_for_step2=0, uniform_step2_lost_commits=0,
            uniform_step2_lossless_rounds=0,
        ))
        donors = sum(n <= 2 for n in accepted)
        bucket["uniform4_commits"] += sum(1 + min(n, 3) for n in accepted)
        bucket["exchange_upper"] += min(donors, accepted.count(4))
        bucket["rounds"] += 1
        bucket["request_rounds"] += batch
        bucket["estimated_commits"] += sum(1 + n for n in accepted)
        bucket["eligible_for_step2"] += donors
        bucket["uniform_step2_lost_commits"] += sum(max(0, n - 2) for n in accepted)
        bucket["uniform_step2_lossless_rounds"] += int(max(accepted) <= 2)
    for bucket in buckets.values():
        bucket["fixed4_rows"] = 5 * bucket["request_rounds"]
        bucket["packed_rows_saved"] = 2 * bucket["eligible_for_step2"]
    return buckets


def point_report(point):
    service = point / "service"
    if not (service / "http.jsonl").exists():
        return dict(complete=False), []
    windows = load_windows(service)
    rounds = []
    for line in (service / "server.log").read_text(errors="replace").splitlines():
        if "M4_PAIR " not in line:
            continue
        record = json.loads(line.split("M4_PAIR ", 1)[1])
        record["load"] = load_of(windows, record["epoch_ns"])
        rounds.append(record)
    # One host cycle ends at the next draft launch inside this same window.
    # A trailing round has no following boundary. Never span warmup/load changes.
    for current, following in zip(rounds, rounds[1:]):
        if current["load"] is None or current["load"] != following["load"]:
            continue
        start = current.get("host_stages_ns", {}).get("draft_begin")
        end = following.get("host_stages_ns", {}).get("draft_begin")
        if start is not None and end is not None:
            current["host_cycle_ms"] = (end - start) / 1e6
    loads = {}
    expected_loads = set(LOADS)
    for row in map(json.loads, (service / "http.jsonl").read_text().splitlines()):
        load = row["load"]
        expected_loads = set(row.get("expected_loads", LOADS))
        scored = [r for r in rounds if r["load"] == load]
        ttft = [item["ttft_ms"] for item in row["results"]]
        tpot = [item["tpot_ms"] for item in row["results"]]
        gaps = [g for item in row["results"] for g in (item.get("chunk_gaps_ms") or [])]
        spikes = [g for g in gaps if g > 2000]
        compiles = row.get("serving_compiles")
        combine_rows = Counter()
        physical_rows = []
        for record in scored:
            shapes = record.get("combine") or ()
            for item in shapes:
                combine_rows[item["rows"]] += item["calls"]
            sizes = {item["rows"] for item in shapes}
            if len(sizes) == 1:
                physical_rows.append(sizes.pop())
        cycles = [r["host_cycle_ms"] for r in scored if "host_cycle_ms" in r]
        loads[load] = dict(
            serving_compiles=compiles,
            compile_status=("unverified" if compiles is None else
                            "observed" if compiles else "none_observed"),
            gap_spikes=len(spikes), gap_max_ms=round(max(gaps), 1) if gaps else None,
            clean_gaps=not spikes,
            throughput_token_s=row["output_token_s"], goodput_token_s=row["goodput_token_s"],
            ttft_ms={name: quantile(ttft, f) for name, f in (("p50", .5), ("p95", .95))},
            tpot_ms={name: quantile(tpot, f) for name, f in (("p50", .5), ("p95", .95))},
            requested_concurrency=row["concurrency"], arrival_gap_s=row["arrival_gap_s"],
            wall_s=row["wall_s"], tokens=len(row["results"][0]["streamed_token_ids"]),
            rounds=len(scored),
            batch=dict(p50=median([r["batch"] for r in scored]) if scored else None,
                       max=max([r["batch"] for r in scored], default=None)),
            verify_rows=dict(n=len(physical_rows), p50=median(physical_rows) if physical_rows else None),
            host_cycle_ms=dict(n=len(cycles), p50=median(cycles) if cycles else None),
            combine_rows_by_calls=dict(sorted(combine_rows.items())),
            fixed4_ceiling_by_active_batch=(
                {} if point.name.endswith("-packed4") else fixed4_ceiling(scored)),
            steps=dict(Counter(r["steps"] for r in scored)),
            verify_ms=median([r["verify_ms"] for r in scored]) if scored else None,
            expert_ms=median([r["expert_ms"] for r in scored]) if scored else None,
            ep_ms=median([r["ep_ms"] for r in scored]) if scored else None,
            accepted_per_req=median([sum(r["accepted"]) / len(r["accepted"])
                                     for r in scored if r["accepted"]]) if scored else None,
        )
    return dict(complete=set(loads) == expected_loads,
                missing_loads=sorted(expected_loads - loads.keys()),
                loads=loads), rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    args = parser.parse_args()
    out = Path(args.out)
    points, all_rounds = {}, []
    for point in sorted(p for p in out.iterdir()
                        if p.is_dir() and p.name.startswith(("b", "match-"))):
        report, rounds = point_report(point)
        points[point.name] = report
        for record in rounds:
            all_rounds.append(dict(point=point.name, **record))
    (out / "frontier.json").write_text(json.dumps(dict(points=points), indent=2, default=str))
    with (out / "rounds.jsonl").open("w") as file:
        for record in all_rounds:
            file.write(json.dumps(record, default=str) + "\n")
    for name, report in points.items():
        for load, row in (report.get("loads") or {}).items():
            print("%-18s %-6s thr=%6.1f good=%6.1f ttft50=%5.0f tpot50=%4.0f B=%s R=%s steps=%s acc=%.2f spikes=%d compile=%s" % (
                name, load, row["throughput_token_s"], row["goodput_token_s"],
                row["ttft_ms"]["p50"], row["tpot_ms"]["p50"], row["batch"]["p50"],
                row["verify_rows"]["p50"], dict(row["steps"]), row["accepted_per_req"] or 0,
                row["gap_spikes"], row["compile_status"]))


if __name__ == "__main__":
    main()
