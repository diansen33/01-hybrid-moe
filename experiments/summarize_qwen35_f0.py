"""Offline F0: print paired window frontiers from local service archives."""
from collections import defaultdict
import json
from pathlib import Path
import tarfile
from math import ceil

ROOT = Path(__file__).resolve().parents[1]


def windows(tar, series):
    for path in tar.getnames():
        if not path.endswith("/summary.json"):
            continue
        folder = path.rsplit("/", 1)[0]
        name = folder.split("/")[-1]
        if series in ("long", "calibration"):
            if name not in ("chat", "mixed"):
                continue
            arm, load, stage = folder.split("/")[-2], name, "score"
            decisions = {}
        else:
            if "warm" in name:
                continue
            *prefix, load, split, _ = name.split("-")
            if split != "score":
                continue
            if series == "joint":
                arm, stage = prefix
                stage = stage.removesuffix("clean")
            elif series == "routing":
                stage, arm = prefix
            else:
                arm, stage = "4", prefix[0]
            if json.load(tar.extractfile(folder + "/capacity.json"))["verdict"] == "uncertain":
                print("排除不确定窗", name)
                continue
            decisions = json.load(tar.extractfile(folder + "/decisions.json")) if series == "joint" else {}
        s = json.load(tar.extractfile(path))
        if s["failures"] or any(s["compiles"]):
            print("排除失败或编译窗", folder)
            continue
        rows = list(map(json.loads, tar.extractfile(folder + "/requests.jsonl")))
        inputs = sorted((r["id"], r["planned_s"], r["prompt_tokens"]) for r in rows)
        n = len(rows)
        assert len({r["id"] for r in rows}) == n == s["requests"]
        hits = sum(r["ttft_ms"] <= 3000 and (r["tokens"] == 1 or
                   r["tpot_ms"] is not None and r["tpot_ms"] <= 500) for r in rows)
        assert hits / n == s["slo"]["500"]["attainment"]
        gaps = [max(r["chunk_gaps_ms"], default=0) for r in rows]
        stalls = sum(g > 3000 for g in gaps)
        ttft = sorted(r["ttft_ms"] for r in rows)[ceil(n * .95) - 1]
        goodput = hits / max(r["end_s"] for r in rows)
        if series == "routing":
            decisions["偏离最少在途"] = sum(r["replica"] != r["least_dest"] for r in rows)
        metrics = (goodput, -stalls, -ttft)
        fields = (f"{hits}/{n}", f"{goodput:.4f}", stalls, round(ttft),
                  round(s["tpot_ms"]["p95"]), round(s["drain_s"], 1),
                  sum(r["ttft_ms"] > 3000 for r in rows), decisions)
        yield (load, s["rate"], stage), inputs, arm, metrics, fields


def dominates(a, b):
    return a != b and all(x >= y for x, y in zip(a, b))


def report(series, archive):
    groups = defaultdict(dict)
    traces = {}
    with tarfile.open(archive) as tar:
        for key, inputs, arm, metrics, fields in windows(tar, series):
            assert traces.setdefault(key[:2], inputs) == inputs, (series, key)
            assert arm not in groups[key]
            groups[key][arm] = metrics, fields
    for key, group in sorted(groups.items()):
        for arm, (metrics, fields) in sorted(group.items()):
            front = len(group) > 1 and not any(dominates(m, metrics) for m, _ in group.values())
            print(series, *key, arm, "*" if front else "-", *fields)


if __name__ == "__main__":
    print("批次 负载 速率 阶段 臂 前沿 达标 达标/s 停顿数 首包P95ms TPOT-P95ms 排空s 首包超时数 决策")
    for series in ("edges", "routing", "joint"):
        report(series, ROOT / "remote_pull_20261226" / f"moehy-e-{series}-1226" / "results.tar.gz")
    for series in ("calibration", "long"):
        report(series, ROOT / "remote_pull_20261213" / f"e-{series}.tar.gz")
