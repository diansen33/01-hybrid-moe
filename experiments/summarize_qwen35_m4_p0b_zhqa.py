"""Align the fixed0/fixed4 pinpoint batch at the zh_qa near-tie and dump same-prefix evidence."""

import json
import sys
from pathlib import Path

import torch


ARMS = ("fixed0", "fixed4")
PAIR = (12, 6027)


def records(path, marker):
    for line in path.read_text(errors="replace").splitlines():
        if marker in line:
            try:
                yield json.loads(line.split(marker, 1)[1])
            except json.JSONDecodeError:
                continue


def rows_of(path, arm, rid):
    root = path / arm / "numeric" / rid
    output = []
    for file in sorted(root.glob("rank00-p*.logits")):
        blob = torch.load(file, map_location="cpu", weights_only=False)
        logits = blob["logits"]
        top = logits.topk(2, dim=-1)
        output.append(dict(
            file=file.name, prefix=len(blob["prefix"]), width=blob.get("width", 1),
            positions=blob["positions"],
            batch=len(blob["order"]) if "order" in blob else None,
            seq_lens=(blob["seq_lens"] if "seq_lens" in blob else None),
            pair_scores={str(token): logits[:, token].tolist() for token in PAIR},
            top_ids=top.indices.tolist(), top_scores=top.values.tolist(),
            argmax=logits.argmax(dim=-1).tolist(),
        ))
    return output


def arm_report(path, arm):
    service = path / arm / "service"
    if not (service / "http.jsonl").exists():
        return dict(complete=False)
    runs = [json.loads(line) for line in (service / "http.jsonl").read_text().splitlines() if line.strip()]
    ids = {str(row["request"]): row["streamed_token_ids"] for run in runs for row in run["results"]}
    prompts = {str(row["request"]): row["prompt_tokens"] for run in runs for row in run["results"]}
    numeric = list(records(service / "server.log", "M4_NUMERIC "))
    rids = sorted({item["rid"] for item in numeric})
    return dict(
        complete=True, load=runs[0]["load"], ids=ids, prompt_tokens=prompts,
        numeric={rid: [dict(path=item["path"], prefix=len(item["prefix"]), positions=item["positions"],
                            width=item.get("width"), accepted=item.get("accepted_drafts"),
                            committed=item.get("committed"), draft_ids=item.get("draft_ids"),
                            batch=item.get("batch_size"), seq_len_before=item.get("seq_len_before"),
                            predicted=[row.get("predicted") for row in item["rows"]],
                            top_ids=[row.get("top_ids") for row in item["rows"]],
                            top_scores=[row.get("top_scores") for row in item["rows"]],
                            nodes=[row.get("node") for row in item["rows"]])
                       for item in numeric if item["rid"] == rid]
                   for rid in rids},
        prompt_ids={rid: next(item["prompt_ids"] for item in numeric if item["rid"] == rid) for rid in rids},
        dumps={rid: rows_of(path, arm, rid) for rid in rids},
    )


def main():
    path = Path(sys.argv[1])
    arms = {arm: arm_report(path, arm) for arm in ARMS}
    report = dict(setup=(path / "setup.log").read_text().splitlines(), arms={}, compare={})
    for arm, data in arms.items():
        report["arms"][arm] = dict(complete=data["complete"])
        if not data["complete"]:
            continue
        report["arms"][arm].update(load=data["load"], ids=data["ids"], prompt_tokens=data["prompt_tokens"])
    reference = arms["fixed0"]
    if reference["complete"] and arms["fixed4"]["complete"]:
        diffs = []
        for request in sorted(reference["ids"], key=int):
            before, after = reference["ids"][request], arms["fixed4"]["ids"][request]
            index = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), None)
            if index is not None or len(before) != len(after):
                diffs.append(dict(request=int(request), index=index,
                                  fixed0=before[index] if index is not None else None,
                                  fixed4=after[index] if index is not None else None))
        report["compare"] = dict(identical=not diffs, mismatches=diffs)
    for rid in sorted(set(arms["fixed0"].get("prompt_ids", {}))):
        values = [arms[arm].get("prompt_ids", {}).get(rid) for arm in ARMS]
        report.setdefault("prompt_ids", {})[rid] = dict(
            consistent=all(value == values[0] for value in values), length=len(values[0]), ids=values[0])
    report["rounds"] = {arm: dict(numeric=arms[arm].get("numeric", {}), dumps=arms[arm].get("dumps", {}))
                        for arm in ARMS}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
