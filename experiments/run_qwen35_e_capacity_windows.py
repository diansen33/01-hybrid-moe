"""Run the bounded E capacity comparison inside one warmed dual-replica service."""
import datetime
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


QUEUE_SAMPLE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*#queue-req: (\d+)")


def window(root, out, workload, split, rate, routing="least", stage=""):
    name = f"{stage}{workload}-{split}-{rate:.3f}"
    source = root / f"{workload}-{split}.jsonl"
    manifest = out / f"{name}.jsonl"
    with source.open() as original, manifest.open("x") as stream:
        for line in original:
            row = json.loads(line)
            row["cache_salt"] = name
            print(json.dumps(row), file=stream)
    subprocess.run([sys.executable, str(root / "qwen35_m4_layout.py"), str(out),
                    str(manifest), str(rate), routing, name], check=True)
    result = out / name
    summary = json.loads((result / "summary.json").read_text())
    clock = json.loads((result / "clock.json").read_text())
    origin = clock["unix_ns"] / 1e9
    span = summary["arrival_span_s"]
    queue = []
    for replica, offset in enumerate(clock["server_log_offsets"]):
        quarters = [[], [], [], []]
        with (out / f"server{replica}.log").open("rb") as log:
            log.seek(offset)
            for line in log:
                match = QUEUE_SAMPLE.match(line.decode(errors="replace"))
                if match:
                    stamp = datetime.datetime.fromisoformat(match[1]).timestamp() - origin
                    if 0 <= stamp < span:
                        quarters[int(4 * stamp / span)].append(int(match[2]))
        queue.append([statistics.median(q) if q else None for q in quarters])
    growing = any(all(x is not None for x in q[1:]) and q[1] < q[2] < q[3]
                  for q in queue)
    complete = all(None not in q[1:] for q in queue)
    clean = not any(summary["compiles"])
    verdict = ("uncertain" if not clean or not complete else
               "pass" if summary["slo"]["500"]["attainment"] >= .9 and not growing
               else "fail")
    rows = [json.loads(line) for line in (result / "requests.jsonl").open()]
    report = dict(name=name, verdict=verdict, queue_quarter_medians=queue,
                  requests_over_3s=sum(max(r["chunk_gaps_ms"], default=0) > 3000 for r in rows),
                  max_gap_ms=max(max(r["chunk_gaps_ms"], default=0) for r in rows))
    (result / "capacity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return verdict


def run_windows(root, out):
    for workload, low, target in (("chat", .40, .50), ("mixed", .32, .40)):
        window(root, out, workload, "shape", target)
        a = window(root, out, workload, "score", low)
        b = window(root, out, workload, "score", target)
        if a == b == "pass":
            window(root, out, workload, "score", round(1.2 * target, 3))
        elif a == "pass" and b == "fail":
            window(root, out, workload, "score", round((low + target) / 2, 3))
        elif a == b == "fail":
            window(root, out, workload, "score", round(.8 * low, 3))
