"""Replay the captured layer-0 attention TP partials without loading Qwen."""
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


def main(source):
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    assert dist.get_world_size() == 16
    snapshots = (torch.load(path, map_location='cpu', weights_only=True)
                 for path in source.glob(f'rank{rank:02d}-*.extend'))
    sample, = [row for row in snapshots if len(row['inputs']['input_ids']) == 83
               and row['inputs']['target_start'] == 39]
    values, = [tensors[0] for name, tensors in sample['captures']
               if name.endswith('layers.0.linear_attn:out')]
    assert values.dtype == torch.bfloat16 and values.shape == (44, 2048)
    cpu_group = dist.new_group(backend='gloo')
    parts = [torch.empty_like(values, dtype=torch.float64) for _ in range(16)]
    dist.all_gather(parts, values.double(), group=cpu_group)
    reference = torch.stack(parts).sum(0).bfloat16()
    cases = [(83, 39), (260, 39), (2048, 39), (260, 0), (260, 35), (260, 216)]
    results = {}
    for dtype in (torch.bfloat16, torch.float32):
        baseline = None
        size_reference = {}
        records = []
        for rows, offset in cases:
            buffer = torch.zeros((rows, 2048), device=device, dtype=dtype)
            target = buffer[offset:offset + 44]
            outputs = []
            timings = []
            for _ in range(3):
                buffer.zero_()
                target.copy_(values)
                dist.barrier()
                first = torch.cuda.Event(enable_timing=True)
                last = torch.cuda.Event(enable_timing=True)
                first.record()
                dist.all_reduce(buffer)
                last.record()
                last.synchronize()
                elapsed = torch.tensor(first.elapsed_time(last), device=device)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                timings.append(elapsed.item())
                outputs.append(target.bfloat16().cpu())
            result = outputs[-1]
            if baseline is None:
                baseline = result
            if offset == 39:
                size_reference[rows] = result
            records.append(dict(rows=rows, offset=offset,
                                repeat_diffs=[int((value != result).sum()) for value in outputs],
                                versus_first=int((result != baseline).sum()),
                                versus_same_size_offset39=int((result != size_reference[rows]).sum()),
                                versus_reference=int((result != reference).sum()),
                                max_abs_reference=float((result.float() - reference.float()).abs().max()),
                                max_rank_ms=timings))
        results[str(dtype)] = records
    if rank == 0:
        print(json.dumps(results, indent=2))
    dist.destroy_process_group()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
