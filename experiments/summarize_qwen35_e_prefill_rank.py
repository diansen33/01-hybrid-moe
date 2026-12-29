"""Compare the same collective across all ranks in each traced Target batch."""
import ast
import re
import sys
from collections import defaultdict
from pathlib import Path


window = Path(sys.argv[1])
line_pattern = re.compile(r"E1_TARGET (\d+) (\d+) (\d+) ([\d.]+) (\[.*?\]) (\[.*\])")
for log in sorted(window.glob("server*.log")):
    batches = defaultdict(dict)
    for line in log.open(errors="replace"):
        match = line_pattern.search(line)
        if match:
            rank, start, end, gpu, rids, spans = match.groups()
            batches[tuple(ast.literal_eval(rids))][int(rank)] = (
                int(start), int(end), float(gpu), ast.literal_eval(spans))
    for rids, ranks in batches.items():
        print(log.name, rids)
        print("ranks (rank, host_ms, device_ms, collective_count)",
              [(r, round((b-a)/1e6, 2), round(t, 2), len(c))
               for r, (a, b, t, c) in sorted(ranks.items())])
        signatures = {tuple((op, group, shape) for op, group, shape, *_ in c)
                      for _, _, _, c in ranks.values()}
        if len(ranks) != 8 or len(signatures) != 1:
            print("unaligned rank trace")
            continue
        signature, = signatures
        spans = []
        for i, key in enumerate(signature):
            entries = sorted((c[i][3], rank) for rank, (*_, c) in ranks.items())
            enqueue_skew = (entries[-1][0] - entries[0][0]) / 1e6
            device_wait = [(c[i][6] - c[i][5], rank) for rank, (*_, c) in ranks.items()]
            preceding = [(c[i][5] - (c[i-1][6] if i else 0), rank)
                         for rank, (*_, c) in ranks.items()]
            worst_wait, waiter = max(device_wait)
            worst_preceding, preceding_rank = max(preceding)
            spans.append((i, key, round(enqueue_skew, 2), entries[-1][1],
                          round(worst_wait, 2), waiter, round(worst_preceding, 2), preceding_rank))
        print("largest spans (ordinal, op, host_arrival_skew_ms, last_host_rank, "
              "device_collective_ms, waiting_rank, preceding_device_gap_ms, preceding_rank)")
        for row in sorted(spans, key=lambda item: max(item[2], item[4], item[6]), reverse=True)[:8]:
            print(row)
