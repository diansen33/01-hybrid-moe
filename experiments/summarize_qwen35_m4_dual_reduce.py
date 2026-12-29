"""Check the layer-0 FP32 MoE sum and the ID gate across two prefill layouts."""

from collections import Counter
import json
from pathlib import Path
import sys

import torch

from summarize_qwen35_m4_followup import _client_rows
from summarize_qwen35_m4_mixed import compare_requests
from summarize_qwen35_m4_prefill_trace import delta


def arm(path):
    partials, results = [], []
    for rank in range(16):
        file, = (path / 'operators').glob(f'rank{rank:02d}-*.extend')
        snap = torch.load(file, map_location='cpu', weights_only=True)
        captured = dict(snap['captures'])
        partials.append(captured['model.layers.0.mlp.m4_prefill_moe_partial:in'][0])
        results.append(captured['model.layers.0.mlp:out'][0])
    inputs = snap['inputs']
    reference = torch.stack([value.double() for value in partials]).sum(0).to(results[0].dtype)
    return dict(tokens=len(inputs['input_ids']), rows=len(inputs['request_order']),
                target_start=inputs['target_start'], prompt=snap['prompt'],
                target_ids=inputs['target_input_ids'], target_positions=inputs['target_positions'],
                reference_diffs=[delta(value, reference) for value in results]), partials, results[0]


def main(out):
    paths = [out / f'mr{cap}' / 'cohort' for cap in (7, 8)]
    (a, ap, ao), (b, bp, bo) = map(arm, paths)
    same_input = all(a[key] == b[key] for key in ('prompt', 'target_ids', 'target_positions'))
    distinct_layout = any(a[key] != b[key] for key in ('tokens', 'rows', 'target_start'))
    partial_diffs = [delta(x, y) for x, y in zip(ap, bp, strict=True)] if same_input else None
    result_diff = delta(ao, bo) if same_input else None
    by_window = []
    for path in paths:
        grouped = {}
        for item in _client_rows(path):
            grouped.setdefault((item['warmup'], item['load']), []).append(item)
        by_window.append(grouped)
    left, right = by_window
    assert left.keys() == right.keys() == {(warm, load) for warm in (True, False) for load in ('spaced', 'burst')}
    ids = {f'{"warmup" if warm else "scored"}_{load}': compare_requests(left[warm, load], right[warm, load])
           for warm, load in left}
    snapshots = json.loads((out / 'prefill-report.json').read_text())['snapshots']
    first = Counter(str(row['first_changed_capture']) for row in snapshots)
    local_passed = (same_input and distinct_layout and partial_diffs is not None and not any(partial_diffs)
                    and result_diff is None and not any(a['reference_diffs']) and not any(b['reference_diffs']))
    return dict(arms={'mr7': a, 'mr8': b}, same_input=same_input, distinct_layout=distinct_layout,
                partial_diffs=partial_diffs, result_diff=result_diff, local_passed=local_passed,
                first_boundaries=first, id_diffs=ids, strict_ids=not any(ids.values()))


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=2, allow_nan=False))
