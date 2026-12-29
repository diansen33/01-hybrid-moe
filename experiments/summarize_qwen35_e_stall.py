"""Join long client SSE gaps to batch and tokenizer timestamps on the same host."""
import ast
import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_trace(path, offset):
    batches = []
    outputs = defaultdict(list)
    with path.open("rb") as stream:
        stream.seek(offset)
        for raw in stream:
            if b"E1_BATCH " in raw:
                payload = raw.split(b"E1_BATCH ", 1)[1].decode()
                selected, started, ended, processed, mode, queue, rids = payload.split(maxsplit=6)
                batches.append((int(selected), int(started), int(ended), int(processed),
                                mode, int(queue), set(ast.literal_eval(rids))))
            if b"E1_TOKENIZER_OUTPUT " in raw:
                stamp, rid, tokens = raw.split(b"E1_TOKENIZER_OUTPUT ", 1)[1].decode().split()
                outputs[rid].append((int(stamp), tokens))
    return batches, outputs


def summarize(window, threshold):
    clock = json.loads((window / "clock.json").read_text())
    origin = round(clock["monotonic_s"] * 1e9)
    traces = [read_trace(window.parent / f"server{i}.log", offset)
              for i, offset in enumerate(clock["server_log_offsets"])]
    for replica, (batches, outputs) in enumerate(traces):
        if not batches or not outputs:
            raise ValueError(f"Missing scheduler or tokenizer trace for replica {replica}")
    with (window / "requests.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    for row in sorted(rows, key=lambda r: r["planned_s"]):
        if not row["ok"]:
            continue
        replica = row["replica"]
        batches, outputs = traces[replica]
        rid = row["rid"]
        stamps = outputs[rid]
        times = [stamp for stamp, _ in stamps]
        start = origin + round((row["planned_s"] + row["ttft_ms"] / 1000) * 1e9)
        for gap in row["chunk_gaps_ms"]:
            end = start + round(gap * 1e6)
            if gap >= threshold:
                i = bisect.bisect_right(times, start)
                j = bisect.bisect_left(times, end)
                overlapping = [{
                    "mode": mode, "queue": queue, "contains_rid": rid in rids,
                    "select_s": (selected-origin)/1e9, "start_s": (started-origin)/1e9,
                    "select_ms": (started-selected)/1e6, "run_ms": (ended-started)/1e6,
                    "commit_ms": (processed-ended)/1e6,
                } for selected, started, ended, processed, mode, queue, rids in batches
                    if selected < end and processed > start]
                print(json.dumps(dict(rid=rid, replica=replica, id=row["id"], gap_ms=gap,
                                      start_s=(start-origin)/1e9, end_s=(end-origin)/1e9,
                                      tokenizer_outputs=[((t-origin)/1e9, n)
                                                         for t, n in stamps[max(0,i-1):j+1]],
                                      batches=overlapping)))
            start = end


if __name__ == "__main__":
    window, gap_ms = sys.argv[1:]
    summarize(Path(window), float(gap_ms))
