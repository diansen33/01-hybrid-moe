"""Offline sensitivity analysis on the two compile-free Mixed G3 windows."""
import json
import statistics
import tarfile
from pathlib import Path

import networkx as nx


ROOT = Path(__file__).resolve().parents[1] / "remote_pull_20261227"


def late(x):
    return x["ttft_ms"] > 3000


def tpot_ok(x):
    return x["tokens"] == 1 or x["tpot_ms"] is not None and x["tpot_ms"] <= 500


def rematch(rows, delay, reserve, same_replica, same_chunks):
    """Perfect assignment to frozen first-output times, preserving on-time TTFTs.

    Identity is always feasible. Only reassigned timestamps need setup time.
    This deliberately omits batch, state and completion-time feedback.
    """
    graph = nx.DiGraph()
    for i in range(len(rows)):
        graph.add_node(("request", i), demand=-1)
        graph.add_node(("time", i), demand=1)
    for i, x in enumerate(rows):
        for j, y in enumerate(rows):
            if same_replica and x["replica"] != y["replica"]:
                continue
            if same_chunks and (x["prompt_tokens"]-1)//2048 != (y["prompt_tokens"]-1)//2048:
                continue
            first = y["planned_s"] + y["ttft_ms"] / 1000
            new_ttft = first - x["planned_s"]
            if i != j and (first < x["sent_s"] + reserve or
                           new_ttft > x["ttft_ms"] / 1000 + delay or
                           (not late(x) and new_ttft > 3)):
                continue
            gain = i != j and late(x) and new_ttft <= 3 and tpot_ok(x)
            graph.add_edge(("request", i), ("time", j), weight=-int(gain), capacity=1)
    return -nx.network_simplex(graph)[0]


def headroom(rows, reserve):
    # Count earlier requests still unfinished at a first-output deadline minus reserve.
    occupancy = []
    for i, x in enumerate(rows):
        if late(x):
            cutoff = x["planned_s"] + 3 - reserve
            q = [sum(y["replica"] == side and y["end_s"] > cutoff for y in rows[:i])
                 for side in (0, 1)]
            occupancy.append((q[x["replica"]], min(q)))
    return dict(reserve_s=reserve,
                between_20_and_21=sum(20 <= chosen < 22 for chosen, _ in occupancy),
                alternate_below_20=sum(chosen >= 20 > other for chosen, other in occupancy),
                both_at_least_20=sum(other >= 20 for _, other in occupancy))


def interval(rows, left, right):
    start, stop = rows[left-1]["sent_s"], rows[right-1]["sent_s"]
    streaming = waiting = finished = 0
    for x in rows:
        first = x["planned_s"] + x["ttft_ms"] / 1000
        waiting += max(0, min(stop, first) - max(start, x["sent_s"]))
        streaming += max(0, min(stop, x["end_s"]) - max(start, first))
        finished += start < x["end_s"] <= stop
    return dict(arrivals=right-left, completions=finished,
                mean_streaming=round(streaming / (stop-start), 2),
                mean_waiting=round(waiting / (stop-start), 2))


def analyze(run, name):
    base = "long/warmready/" + name
    with tarfile.open(ROOT / run / "results.tar.gz") as archive:
        summary = json.load(archive.extractfile(base + "/summary.json"))
        rows = sorted(map(json.loads, archive.extractfile(base + "/requests.jsonl")),
                      key=lambda x: x["planned_s"])
        manifest = list(map(json.loads, archive.extractfile(base + ".jsonl")))
    assert not any(summary["compiles"]) and summary["failures"] == 0
    assert [x["id"] for x in rows] == [x["id"] for x in manifest]
    passed = [x for x in rows if not late(x) and tpot_ok(x)]
    assert len(passed) / len(rows) == summary["slo"]["500"]["attainment"]
    print(name, len(passed), "on time,", len(passed) - sum(
        any(t > 3000 for t in x["chunk_gaps_ms"]) for x in passed), "also gap-free")
    for left, right in ((100, 400), (200, 300)):
        print(left, right, interval(rows, left, right))
    if name.startswith("S16"):
        return
    print("cap hits", sum(x["tokens"] == y["max_tokens"] for x, y in zip(rows, manifest)),
          "uncongested TTFT median ms", round(statistics.median(
              x["ttft_ms"] for x in rows if max(x["inflight_before"]) < 20)))
    for reserve in (0, .5, .78, 1, 1.5):
        print(headroom(rows, reserve))
    for delay in (3, 10, 30):
        for reserve, chunks in ((0, False), (.78, False), (.78, True)):
            print(dict(delay_s=delay, reserve_s=reserve, same_prompt_chunk_count=chunks,
                       within_replica=rematch(rows, delay, reserve, True, chunks),
                       pooled=rematch(rows, delay, reserve, False, chunks)))


if __name__ == "__main__":
    analyze("moehy-g-steady63-clean-1227", "M20-steadyclean-mixed-steady-0.630")
    analyze("moehy-g-steady20-1227", "M20-steady-mixed-steady-0.665")
    analyze("moehy-g-layout16-1227", "S16-steady-mixed-steady-0.665")
