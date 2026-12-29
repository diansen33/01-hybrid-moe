"""Compare target-request prefill snapshots from the fixed-width cohort run."""

import json
from pathlib import Path
import re
import sys

import torch

from qwen35_m4_operator_trace import REQUEST


LAYER = re.compile(r"layers\.(\d+)")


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


def named_boundaries(captures):
    seen = {}
    result = []
    for name, tensors in captures:
        seen[name] = seen.get(name, 0) + 1
        result.append((f"{name}#{seen[name]}", tensors))
    return result


def compare(a, b):
    ia, ib = a["inputs"], b["inputs"]
    records = []
    ca, cb = named_boundaries(a["captures"]), named_boundaries(b["captures"])
    by_name = dict(cb)
    for name, tensors in ca:
        if name not in by_name:
            records.append(dict(boundary=name, tensor="missing_peer"))
            continue
        for label, left in tensors.items():
            if label not in by_name[name]:
                records.append(dict(boundary=name, tensor=label, missing_peer=True))
                continue
            if (change := delta(left, by_name[name][label])):
                records.append(dict(boundary=name, tensor=label, **change))
    for name in by_name.keys() - dict(ca).keys():
        records.append(dict(boundary=name, tensor="missing_local"))

    state_before = []
    for name, left, right in [("recurrent", a["state_before"]["recurrent"], b["state_before"]["recurrent"]), *(
        (f"conv{idx}", l, r) for idx, (l, r) in enumerate(zip(
            a["state_before"]["conv"], b["state_before"]["conv"], strict=True))
    )]:
        state_before.extend(dict(kind=name, layer=layer, **change)
                            for layer, (l, r) in enumerate(zip(left, right, strict=True))
                            if (change := delta(l, r)) is not None)

    states = {}
    for left, right in zip(a["states"], b["states"], strict=True):
        if left["layer"] != right["layer"]:
            records.append(dict(boundary="state", tensor="layer_order",
                                local=left["layer"], peer=right["layer"]))
            continue
        change = dict(layer=left["layer"])
        conv = [delta(l, r) for l, r in zip(left["conv"], right["conv"], strict=True)]
        if any(conv):
            change["conv"] = conv
        if (value := delta(left["recurrent"], right["recurrent"])):
            change["recurrent"] = value
        if len(change) > 1:
            states[left["layer"]] = change

    def layer_of(name):
        match = LAYER.search(name)
        return int(match.group(1)) if match else -1

    state_layer = min(states, default=None)
    capture = records[0] if records else None
    capture_layer = layer_of(capture["boundary"]) if capture else None
    if state_layer is None:
        first = capture["boundary"] if capture else None
    elif capture_layer is None or state_layer <= capture_layer:
        first = f"state:layer{state_layer}"
    else:
        first = capture["boundary"]
    return dict(
        rank=a["rank"], file=[a["file"], b["file"]],
        batch=[len(ia["seq_lens"]), len(ib["seq_lens"])],
        same_request_order=ia["request_order"] == ib["request_order"],
        same_batch_input=all(ia[key] == ib[key] for key in (
            "input_ids", "positions", "seq_lens", "extend_start_loc", "extend_seq_lens")),
        target_row=[ia["target_row"], ib["target_row"]],
        target_range=[ia["target_start"], ia["target_end"], ib["target_start"], ib["target_end"]],
        target_input_same=ia["target_input_ids"] == ib["target_input_ids"],
        target_positions_same=ia["target_positions"] == ib["target_positions"],
        state_before=state_before, states=states,
        capture_count=[len(ca), len(cb)], changes=records,
        first_changed_state_layer=state_layer,
        first_changed_capture=(capture["boundary"] if capture else None),
        first_change=first,
    )


def main(out):
    paths = {arm: {p.name: p for p in (out / arm / "operators").glob("*.extend")}
             for arm in ("batch", "cohort")}
    left, right = paths.values()
    reports, different_prefix, missing = [], [], []
    for name in sorted(left.keys() & right.keys()):
        a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in (left[name], right[name])]
        if (a["prompt"], a["prefix"]) != (b["prompt"], b["prefix"]):
            different_prefix.append(name)
        else:
            a["file"], b["file"] = name, name
            reports.append(compare(a, b))
    for name in sorted(left.keys() ^ right.keys()):
        missing.append(name)
    return dict(request=REQUEST, dumps={arm: len(values) for arm, values in paths.items()},
                missing=sorted(missing), different_prefix=different_prefix, snapshots=reports)


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=2, allow_nan=False))
