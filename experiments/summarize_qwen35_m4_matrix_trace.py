"""Compare operator snapshots of the A/D matrix pair and A's own repeats."""

import json
from pathlib import Path
import sys

import torch


def delta(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(shape=[list(a.shape), list(b.shape)], dtype=[str(a.dtype), str(b.dtype)])
    left, right = (item.contiguous().reshape(-1).view(torch.uint8) for item in (a, b))
    changed = (left != right).reshape(a.numel(), a.element_size()).any(dim=1)
    count = int(changed.sum())
    if count:
        value = dict(changed_elements=count, elements=a.numel())
        if a.is_floating_point():
            diffs = (a.float() - b.float()).abs()[changed.reshape(a.shape)]
            value["max_abs"] = float(diffs.max()) if diffs.isfinite().all() else None
        return value
    return None


def named(items):
    seen, out = {}, {}
    for name, tensors in items:
        seen[name] = seen.get(name, 0) + 1
        out[f"{name}#{seen[name]}"] = tensors
    return out


def row_values(inputs, key):
    if key in inputs:
        return inputs[key]
    return [inputs[key.rstrip("s")]]


def compare(left, right):
    ca, cb = named(left["captures"]), named(right["captures"])
    records = []
    for name in ca:
        if name not in cb:
            continue
        for label, value in ca[name].items():
            if label in cb[name] and (change := delta(value, cb[name][label])):
                records.append(dict(boundary=name, tensor=label, **change))
    gdn = dict(
        state_before=delta(left["state_before"]["recurrent"], right["state_before"]["recurrent"]),
        conv_before=[delta(a, b) for a, b in zip(left["state_before"]["conv"],
                                                 right["state_before"]["conv"], strict=True)],
        states=[dict(layer=a["layer"], recurrent=delta(a["recurrent"], b["recurrent"]),
                     conv=[delta(x, y) for x, y in zip(a["conv"], b["conv"], strict=True)])
                for a, b in zip(left["states"], right["states"], strict=True)],
    )
    la, lb = left["inputs"], right["inputs"]
    return dict(
        rid=[left["rid"], right["rid"]],
        batch=[len(la["seq_lens"]), len(lb["seq_lens"])],
        target_row=[la["target_row"], lb["target_row"]],
        request_order=[la["request_order"], lb["request_order"]],
        same_target_input=row_values(la, "target_input_ids") == row_values(lb, "target_input_ids"),
        same_target_position=row_values(la, "target_positions") == row_values(lb, "target_positions"),
        first_change=records[0] if records else None,
        changes=records,
        gdn=gdn,
    )


def load(directory):
    return {kind: torch.load(next(iter(paths)), map_location="cpu", weights_only=True)
            for kind, paths in (("extend", sorted(directory.glob("*.extend"))),
                                ("decode", sorted(directory.glob("*.decode"))))
            if paths}


def main(out):
    root = Path(out) / "operators"
    arms = {rid: load(root / rid) for rid in ("m4-matrix-A-0-0", "m4-matrix-A-1-0",
                                              "m4-matrix-A-2-0", "m4-matrix-D-0-0",
                                              "m4-matrix-D-1-0", "m4-matrix-D-2-0")
            if (root / rid).is_dir()}
    report = dict(present=sorted(arms), comparisons={})
    pairs = [("A0/A1", "m4-matrix-A-0-0", "m4-matrix-A-1-0", "control"),
             ("A0/A2", "m4-matrix-A-0-0", "m4-matrix-A-2-0", "control"),
             ("A0/D0", "m4-matrix-A-0-0", "m4-matrix-D-0-0", "size"),
             ("A0/D1", "m4-matrix-A-0-0", "m4-matrix-D-1-0", "size"),
             ("A0/D2", "m4-matrix-A-0-0", "m4-matrix-D-2-0", "size"),
             ("D0/D1", "m4-matrix-D-0-0", "m4-matrix-D-1-0", "control")]
    for label, a, b, kind in pairs:
        if a not in arms or b not in arms:
            continue
        report["comparisons"][label] = dict(kind=kind, steps={
            step: compare(arms[a][step], arms[b][step])
            for step in arms[a].keys() & arms[b].keys()})
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=2, allow_nan=False))
