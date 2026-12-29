"""Compare exact per-rank snapshots from the focused fixed-width cohort run."""

from itertools import takewhile
import json
from pathlib import Path
import sys

import torch

from qwen35_m4_operator_trace import POSITION, REQUEST
from summarize_qwen35_m4_followup import numeric_runs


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


def target_tree(inputs):
    i, width = inputs["target_row"], inputs["width"]
    first = i * width
    return list(zip(inputs["draft_ids"][first:first + width],
                    inputs["draft_positions"][first:first + width], strict=True))


def target_mask(inputs):
    mask = inputs["custom_mask"]
    i, width = inputs["target_row"], inputs["width"]
    cols = [length + width for length in inputs["seq_lens"]]
    if mask.dtype != torch.bool or mask.numel() != width * sum(cols):
        return None
    start = width * sum(cols[:i])
    return mask.reshape(-1)[start:start + width * cols[i]].reshape(width, cols[i])


def named_boundaries(captures):
    seen = {}
    result = {}
    for name, tensors in captures:
        seen[name] = seen.get(name, 0) + 1
        result[f"{name}#{seen[name]}"] = tensors
    return result


def compare(a, b):
    ia, ib = a["inputs"], b["inputs"]
    common = len(list(takewhile(lambda pair: pair[0] == pair[1], zip(target_tree(ia), target_tree(ib)))))
    ma, mb = target_mask(ia), target_mask(ib)
    mask_checked = ma is not None and mb is not None and common > 0
    mask_delta = delta(ma[:common], mb[:common]) if mask_checked else None
    ga, gb = a["state_before"], b["state_before"]
    gdn = {}
    for name, left, right in [("recurrent", ga["recurrent"], gb["recurrent"]), *(
        (f"conv{idx}", l, r) for idx, (l, r) in enumerate(zip(ga["conv"], gb["conv"], strict=True))
    )]:
        gdn[name] = [dict(layer_index=layer, **change)
                     for layer, (l, r) in enumerate(zip(left, right, strict=True))
                     if (change := delta(l, r)) is not None]
    assert a["kv_before"].keys() == b["kv_before"].keys()
    kv = [dict(layer=layer, kind=kind, **change)
          for layer, left in a["kv_before"].items()
          for kind, l, r in zip(("K", "V"), left, b["kv_before"][layer], strict=True)
          if (change := delta(l, r)) is not None]
    ca, cb = (named_boundaries(item["captures"]) for item in (a, b))
    records = []
    for name in ca:
        if name in cb:
            for label, left in ca[name].items():
                if label in cb[name] and common and (change := delta(left[:common], cb[name][label][:common])):
                    records.append(dict(boundary=name, tensor=label, **change))
    return dict(
        rank=a["rank"], prefix_tokens=len(a["prefix"]),
        batch=[len(ia["seq_lens"]), len(ib["seq_lens"])], width=[ia["width"], ib["width"]],
        target_row=[ia["target_row"], ib["target_row"]], matching_draft_rows=common,
        same_request_order=ia["request_order"] == ib["request_order"],
        same_batch_input=all(ia[key] == ib[key] for key in ("input_ids", "positions", "seq_lens")),
        mask_checked=mask_checked, mask_delta=mask_delta,
        gdn_before=gdn, kv_before=kv, boundary_count=[len(ca), len(cb)],
        unmatched_boundaries=sorted(ca.keys() ^ cb.keys()), changes=records,
    )


def main(out):
    paths = {arm: {p.name: p for p in (out / arm / "operators").glob("*.pt")}
             for arm in ("batch", "cohort")}
    left, right = paths.values()
    reports, different_prefix = [], []
    for name in sorted(left.keys() & right.keys()):
        a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in (left[name], right[name])]
        if (a["prompt"], a["prefix"]) != (b["prompt"], b["prefix"]):
            different_prefix.append(name)
        else:
            report = compare(a, b)
            commits = [path.with_suffix(".commit") for path in (left[name], right[name])]
            report["commit_present"] = [path.is_file() for path in commits]
            if all(report["commit_present"]):
                x, y = [torch.load(path, map_location="cpu", weights_only=True) for path in commits]
                report["commit"] = {key: [x[key], y[key]] for key in ("before", "after", "emitted")}
                report["commit"]["accepted_nodes"] = [
                    [index - shot["inputs"]["target_row"] * shot["inputs"]["width"]
                     for index in commit["accepted"]]
                    for shot, commit in ((a, x), (b, y))
                ]
                if x["emitted"] == y["emitted"] and (x["before"], x["after"]) == (y["before"], y["after"]):
                    report["commit"]["gdn"] = {
                        "recurrent": delta(x["state"]["recurrent"], y["state"]["recurrent"]),
                        "conv": [delta(a, b) for a, b in zip(x["state"]["conv"], y["state"]["conv"], strict=True)],
                    }
                    report["commit"]["kv"] = {layer: [delta(a, b) for a, b in zip(pair, y["kv"][layer], strict=True)]
                                               for layer, pair in x["kv"].items()}
            reports.append(report)
    traces = [numeric_runs(out / arm / "server.log").get(REQUEST, {}).get("logits", {}) for arm in paths]
    a, b = traces
    logits = [dict(index=len(key[1]), prefix=list(key[1]), batch=a[key], cohort=b[key])
              for key in sorted(a.keys() & b.keys(), key=lambda key: len(key[1]))
              if len(key[1]) <= POSITION]
    return dict(request=REQUEST, dumps={arm: len(values) for arm, values in paths.items()},
                missing_peer=sorted(left.keys() ^ right.keys()), different_prefix=different_prefix,
                snapshots=reports, sampling=logits)


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=2, allow_nan=False))
