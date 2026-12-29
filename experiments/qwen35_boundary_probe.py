"""Request-scoped Qwen35 boundary summaries, installed only for diagnosis."""

import json
import os
from pathlib import Path

import torch


marker = Path(os.environ["HYBRID_MOE_DIAGNOSTIC_MARKER"]) if "HYBRID_MOE_DIAGNOSTIC_MARKER" in os.environ else None
phase = None
forward = 0
layer = -1
previous = []
current = []
found = set()


def start():
    global phase, forward, layer, previous, current
    if marker is not None:
        phase = "request" if marker.exists() else "warmup"
        forward += 1
        layer = -1
        previous, current = [], []


def enter(layer_id):
    global layer, previous, current
    if marker is not None:
        layer = layer_id
        previous, current = current, []


def emit(record):
    print("BOUNDARY " + json.dumps({
        "phase": phase, "forward": forward, "rank": int(os.environ.get("LOCAL_RANK", "-1"))
        if not torch.distributed.is_initialized() else torch.distributed.get_rank(), **record,
    }), flush=True)


def active():
    return marker is not None and phase is not None and phase not in found


def down(output, activation, weights, ids, route, weighted):
    flat_ids = ids.reshape(-1)
    slots = torch.where(flat_ids >= 0)[0]
    rows = output.flatten(0, 1)[slots]
    record("expert_down", rows, runner="triton", active_slots=slots.numel(), weighted=weighted)
    if phase not in found or not slots.numel():
        return
    bad = slots[~torch.isfinite(rows).all(dim=-1)][:4].cpu().tolist()
    rank = torch.distributed.get_rank()
    for i, slot in enumerate(bad):
        expert = int(flat_ids[slot].item())
        sample = {
            "activation": activation.view(-1, activation.shape[-1])[slot].detach().cpu(),
            "weight": weights[expert].detach().cpu(),
            "route_weight": route.reshape(-1)[slot].detach().cpu(),
            "actual": output.flatten(0, 1)[slot].detach().cpu(),
            "weighted": weighted, "expert": expert, "slot": slot,
        }
        sample["reference"] = sample["weight"].float().mv(sample["activation"].float())
        if weighted:
            sample["reference"] *= sample["route_weight"].float()
        torch.save(sample, marker.parent / f"down-{phase}-{forward}-{rank}-{i}.pt")


def record(stage, tensor, **metadata):
    if not active() or not torch.is_tensor(tensor):
        return
    x = tensor.detach().float()
    finite = torch.isfinite(x)
    stats = torch.stack((x.isnan().sum(), x.isinf().sum(),
                         x.abs().masked_fill(~finite, 0).amax() if x.numel() else x.new_zeros(())))
    nan, inf, max_abs = stats.tolist()
    row = {"layer": layer, "stage": stage, "nan": int(nan), "inf": int(inf),
           "max_abs": max_abs, "shape": list(tensor.shape), "dtype": str(tensor.dtype), **metadata}
    current.append(row)
    if stage == "moe_input":
        emit(row)
    if nan or inf:
        found.add(phase)
        emit({"first_bad": row, "boundaries": previous + current})
