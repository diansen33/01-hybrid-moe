"""Compare final IDs and per-round verify bookkeeping across the MTP arms.

The numeric records are emitted inside verify, before the scheduler appends the
accepted tokens to ``req.output_ids``, so ``prefix`` is the pre-commit prefix.
"""

import json
import re
import sys
from pathlib import Path


ARMS = ("reference", "fixed1", "fixed2", "fixed4", "adaptive")
BUDGET = re.compile(r"M4_BUDGET mode=(\w+) batch=(\d+) steps=(\d+) next=(\d+)")


def marker_records(path, marker):
    for line in path.read_text(errors="replace").splitlines():
        if marker in line:
            try:
                yield json.loads(line.split(marker, 1)[1])
            except json.JSONDecodeError:
                continue


def final_rows(path):
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["rid"]: row for run in runs for row in run.get("results", [])}


def verify_rounds(records, rid, final_ids):
    rounds, previous = [], None
    for record in records:
        if record.get("path") != "verify" or record["rid"] != rid:
            continue
        predicted = [row.get("predicted") for row in record["rows"]]
        committed = record["committed"]
        length = len(record["prefix"])
        start, stop = length, length + committed
        if stop <= len(final_ids):
            ids_ok, truncated = final_ids[start:stop] == predicted, False
        else:
            keep = max(0, len(final_ids) - start)
            ids_ok, truncated = final_ids[start:] == predicted[:keep], True
        rounds.append(dict(
            prefix_len=length, width=record["width"], accepted=record["accepted_drafts"],
            committed=committed, positions=record["positions"], draft_ids=record["draft_ids"],
            predicted=predicted, top_ids=[row.get("top_ids") for row in record["rows"]],
            top_scores=[row.get("top_scores") for row in record["rows"]],
            candidates=[row.get("candidate_scores") for row in record["rows"]],
            batch=record["batch_size"], seq_len_before=record["seq_len_before"],
            mask_numel=record.get("mask_numel"), topk=record.get("topk"),
            draft_topk_ids=record.get("draft_topk_ids"),
            count_ok=committed == record["accepted_drafts"] + 1 == len(predicted),
            chain_ok=(True if previous is None
                      else length == previous[0] + previous[1]),
            ids_ok=ids_ok, truncated=truncated,
        ))
        previous = (length, committed)
    return rounds


def decode_rounds(records, rid, final_ids):
    rounds = []
    for record in records:
        if record.get("path") != "decode" or record["rid"] != rid:
            continue
        length = len(record["prefix"])
        rounds.append(dict(prefix_len=length, predicted=record["rows"][0].get("predicted"),
                           position=record["positions"][0],
                           chain_ok=(True if not rounds else length == rounds[-1]["prefix_len"] + 1),
                           ids_ok=(None if length >= len(final_ids)
                                   else final_ids[length] == record["rows"][0].get("predicted"))))
    return rounds


def main():
    root = Path(sys.argv[1])
    report = dict(arms={}, compare={}, prompt_ids={})
    for arm in ARMS:
        service = root / arm / "service"
        if not (service / "server.log").exists() or not (service / "http.jsonl").exists():
            report["arms"][arm] = dict(complete=False)
            continue
        log = (service / "server.log").read_text(errors="replace")
        records = list(marker_records(service / "server.log", "M4_NUMERIC "))
        budget = [[int(batch), int(steps), int(next_steps)]
                  for line in log.splitlines()
                  for match in [BUDGET.search(line)] if match
                  for _, batch, steps, next_steps in [match.groups()]]
        final = final_rows(service / "http.jsonl")
        rids = sorted({record["rid"] for record in records})
        rounds = {rid: verify_rounds(records, rid, final[rid]["output_ids"])
                  for rid in rids if rid in final}
        decode = {rid: decode_rounds(records, rid, final[rid]["output_ids"])
                  for rid in rids if rid in final}
        errors = []
        for rid in rounds:
            for index, item in enumerate(rounds[rid]):
                if not item["count_ok"]:
                    errors.append(f"{rid} verify {index}: committed {item['committed']} "
                                  f"accepted {item['accepted']} predicted {len(item['predicted'])}")
                if not item["chain_ok"]:
                    errors.append(f"{rid} verify {index}: prefix {item['prefix_len']} breaks the commit chain")
                if item["ids_ok"] is False:
                    errors.append(f"{rid} verify {index}: committed ids != final output ids")
            for index, item in enumerate(decode[rid]):
                if not item["chain_ok"] or item["ids_ok"] is False:
                    errors.append(f"{rid} decode {index}: prefix/prediction mismatch")
        report["arms"][arm] = dict(
            complete=True, rids=rids, final=final, budget_steps=budget, errors=errors,
            widths={rid: sorted({item["width"] for item in rounds[rid]}) for rid in rounds},
            round_widths={rid: [item["width"] for item in rounds[rid]] for rid in rounds},
            rounds=rounds, decode=decode,
        )
        for record in records:
            report["prompt_ids"].setdefault(record["rid"], {}).setdefault(arm, record["prompt_ids"])

    reference = report["arms"].get("reference", {}).get("final", {})
    for rid in sorted(reference):
        per_arm = {}
        for arm in ARMS[1:]:
            final = report["arms"].get(arm, {}).get("final", {}).get(rid)
            if final is None:
                per_arm[arm] = dict(present=False)
                continue
            ids = final["output_ids"]
            reference_ids = reference[rid]["output_ids"]
            first = next((i for i, (a, b) in enumerate(zip(ids, reference_ids)) if a != b), None)
            per_arm[arm] = dict(present=True, identical=ids == reference_ids, first_diff=first,
                                ids=ids, completion_tokens=final["completion_tokens"])
        values = [report["prompt_ids"].get(rid, {}).get(arm) for arm in ARMS]
        present = [value for value in values if value is not None]
        report["compare"][rid] = dict(
            reference_ids=reference[rid]["output_ids"], arms=per_arm,
            prompt_ids_consistent=len(present) > 1 and all(value == present[0] for value in present),
        )

    report["acceptance"] = dict(
        fixed_all_equal=all(value.get("identical")
                            for rid in report["compare"]
                            for arm, value in report["compare"][rid]["arms"].items()
                            if arm != "adaptive"),
        adaptive_equal=all(value.get("identical")
                           for rid in report["compare"]
                           for arm, value in report["compare"][rid]["arms"].items()
                           if arm == "adaptive"),
        prompt_ids_consistent=all(item["prompt_ids_consistent"] for item in report["compare"].values()),
        commit_errors=[error for arm in ARMS for error in report["arms"].get(arm, {}).get("errors", [])],
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
