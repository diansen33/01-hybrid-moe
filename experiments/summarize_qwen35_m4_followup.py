"""Report instrumented M4 Verify windows or same-prefix numeric comparisons."""

from collections import Counter
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

from summarize_qwen35_m4_mixed import compare_requests, p95


def tagged(path, marker):
    return [json.loads(line.split(marker, 1)[1])
            for line in path.read_text(errors="replace").splitlines() if marker in line]


def window_bounds(arm):
    endpoints = {}
    for line in (arm / "client.log").read_text().splitlines():
        if line.startswith("M4_PAIR_WINDOW "):
            _, edge, warmup, load, stamp, *_ = line.split()
            endpoints.setdefault((warmup, load), {})[edge] = int(stamp)
    return {f"{'warmup' if warmup == '1' else 'scored'}_{load}": bounds
            for (warmup, load), bounds in endpoints.items()}


def in_window(records, bounds):
    return [row for row in records if bounds["start"] <= row["epoch_ns"] <= bounds["end"]]


def windows(arm):
    records = tagged(arm / "server.log", "M4_PAIR ")
    return {name: describe(in_window(records, bounds))
            for name, bounds in window_bounds(arm).items()}


def describe(records):
    steps = Counter(row["steps"] for row in records)
    shapes = Counter()
    for row in records:
        for item in row["combine"]:
            shapes[item["path"], item["rows"], item["tensor_bytes"]] += item["calls"]
    mature = [row for row in records if len(row["estimates"]) == 3 and row["sample_next"] is None]
    reordered = [row for row in mature if
                 max(row["estimates"], key=lambda step: row["estimates"][step]["with_ep"]) !=
                 max(row["estimates"], key=lambda step: row["estimates"][step]["without_ep"])]
    return dict(
        verify_rounds=len(records), actual_steps=steps,
        hier_rounds=sum(any(item["path"] == "hier" for item in row["combine"]) for row in records),
        combine_shapes=[dict(path=path, rows=rows, tensor_bytes=size, calls=calls)
                        for (path, rows, size), calls in sorted(shapes.items())],
        hier_cross_domain_logical_bytes_estimate=sum(
            2 * size * calls for (path, _, size), calls in shapes.items() if path == "hier"),
        mature_rounds=len(mature), cost_reorders=reordered,
        next_step_transitions={f"{step}->{nxt}": count for (step, nxt), count in
                               Counter((row["steps"], row["next"]) for row in records).items()},
    )


def metrics(path):
    row, = map(json.loads, path.read_text().splitlines())
    results = row["results"]
    assert all(item["stream_done"] and len(item["streamed_token_ids"]) == item["completion_tokens"]
               for item in results)
    return row, dict(
        requests=len(results), output_token_s=row["output_token_s"],
        goodput_token_s=row["goodput_token_s"],
        p95_ttft_ms=p95([item["ttft_ms"] for item in results]),
        p95_tpot_ms=p95([item["tpot_ms"] for item in results]),
    )


def pressure(out, trigger_only):
    ranked = {}
    all_metrics = {}
    by_window = {}
    for arm in ("hier1",) if trigger_only else ("hier0", "hier1"):
        ranked[arm], all_metrics[arm] = metrics(out / arm / "http.jsonl")
        by_window[arm] = windows(out / arm)
    value = dict(http=all_metrics, windows=by_window,
                 hier_scored_triggered=bool(by_window["hier1"]["scored_burst"]["hier_rounds"]))
    if trigger_only:
        return value
    value["raw_id_comparison"] = compare_requests(ranked["hier0"]["results"], ranked["hier1"]["results"])
    groups = {}
    for arm in ranked:
        matching = {}
        # Compare per-Verify observations only inside the scored client window.
        starts = (out / arm / "client.log").read_text().splitlines()
        begin = next(int(s.split()[4]) for s in starts if s.startswith("M4_PAIR_WINDOW start 0 "))
        end = next(int(s.split()[4]) for s in starts if s.startswith("M4_PAIR_WINDOW end 0 "))
        for row in tagged(out / arm / "server.log", "M4_PAIR "):
            if begin <= row["epoch_ns"] <= end:
                shape = tuple(sorted((item["rows"], item["tensor_bytes"], item["calls"])
                                     for item in row["combine"]))
                matching.setdefault((row["steps"], row["batch"], shape), []).append(row)
        groups[arm] = matching
    value["matched_verify_shapes"] = [
        dict(steps=step, batch=batch, shape=shape, arms={
            arm: dict(rounds=len(rows), ep_ms=median(row["ep_ms"] for row in rows),
                      expert_ms=median(row["expert_ms"] for row in rows),
                      verify_ms=median(row["verify_ms"] for row in rows),
                      accepted_drafts=median(sum(row["accepted"]) / len(row["accepted"]) for row in rows))
            for arm, data in groups.items() for rows in (data[(step, batch, shape)],)
        }) for step, batch, shape in sorted(groups["hier0"].keys() & groups["hier1"].keys()) if shape
    ]
    return value


def numeric_runs(path):
    traces = {}
    for record in tagged(path, "M4_NUMERIC "):
        item = traces.setdefault(record["rid"], dict(logits={}, states={}, rejected_after=[]))
        prompt = tuple(record["prompt_ids"])
        prefix = tuple(record["prefix"])
        rows = record["rows"]
        for i, row in enumerate(rows):
            key = prompt, prefix + tuple(entry["predicted"] for entry in rows[:i])
            item["logits"][key] = dict(
                **row, width=record["width"], positions=record["positions"],
                draft_ids=record.get("draft_ids"), accepted_drafts=record.get("accepted_drafts"),
                committed=record.get("committed", 1),
                top2_gap=row["top_scores"][0] - row["top_scores"][1],
            )
        state = record["state"]
        # The last predicted token is emitted as a bonus. Its KV is written by the next forward.
        key = prompt, prefix + tuple(row["predicted"] for row in rows[:-1])
        item["states"][key] = state
        if record["path"] == "verify" and record["committed"] < record["width"]:
            item["rejected_after"].append((prompt, prefix + tuple(row["predicted"] for row in rows)))
    return traces


def authority_requests(prefix, variant):
    path = Path(f"{prefix}-{variant}", "http.jsonl")
    return {(run["load"], row["request"]): row["streamed_token_ids"]
            for run in map(json.loads, path.read_text().splitlines()) for row in run["results"]}


def numeric(out, authority):
    paths = dict(fixed0="fixed0", fixed2="fixed2",
                 acceptance="adaptive-acceptance", expert="adaptive-expert")
    traces = {name: numeric_runs(out / path / "server.log") for name, path in paths.items()}
    original = {name: authority_requests(authority, name) for name in paths}
    comparisons = []
    for name, load, request, position in [
        ("fixed0", "spaced", 2, 12), ("fixed0", "spaced", 6, 12),
        ("fixed0", "burst", 7, 9),
        *((name, "spaced", request, 9) for name in ("acceptance", "expert") for request in (3, 7)),
    ]:
        rid = f"m4-numerics-{load}-{request}"
        ids = original["fixed2"][load, request]
        other = original[name][load, request]
        assert ids[:position] == other[:position] and ids[position] != other[position]
        pair = {variant: traces[variant].get(rid, dict(logits={}, states={}))
                for variant in ("fixed2", name)}
        ref, alt = pair.values()
        common = ref["logits"].keys() & alt["logits"].keys()
        key = next((key for key in common if key[1] == tuple(ids[:position])), None)
        first_state_delta = None
        for state_key in sorted(ref["states"].keys() & alt["states"].keys(), key=lambda item: len(item[1])):
            a, b = ref["states"][state_key], alt["states"][state_key]
            if state_key[1] != tuple(ids[:len(state_key[1])]):
                continue
            changed = {field: [i for i, (x, y) in enumerate(zip(a[field], b[field], strict=True)) if x != y]
                       for field in ("recurrent",)}
            changed["conv"] = [[i for i, (x, y) in enumerate(zip(a_conv, b_conv, strict=True)) if x != y]
                               for a_conv, b_conv in zip(a["conv"], b["conv"], strict=True)]
            if a["seq_len"] != b["seq_len"] or changed["recurrent"] or any(changed["conv"]):
                first_state_delta = dict(prefix_tokens=len(state_key[1]), changed_layers=changed,
                                         reference_seq_len=a["seq_len"], observed_seq_len=b["seq_len"])
                break
        comparisons.append(dict(
            rid=rid, variant=name, index=position, authority_ids=[ids[position], other[position]],
            matching_prefix_logits={variant: data["logits"][key]
                                    for variant, data in pair.items()} if key is not None else None,
            replicated_authority_choices=key is not None
            and [ref["logits"][key]["predicted"], alt["logits"][key]["predicted"]]
            == [ids[position], other[position]],
            first_rank0_committed_summary_delta=first_state_delta,
            next_after_rejection={
                variant: [dict(index=len(rejected_key[1]),
                               reference_id=peer["logits"][rejected_key]["predicted"],
                               observed_id=data["logits"][rejected_key]["predicted"])
                          for rejected_key in data.get("rejected_after", [])
                          if rejected_key in common]
                for variant, data, peer in (("fixed2", ref, alt), (name, alt, ref))
            },
        ))
    return dict(authority=str(authority), comparisons=comparisons)


def comm_probe(out, reference=None):
    arms = {}
    groups = {}
    for arm in ("online", "fixed4"):
        base = out / arm
        pairs = tagged(base / "server.log", "M4_PAIR ")
        probes = [(name, row["probe"]) for name, bounds in window_bounds(base).items()
                  for row in in_window(pairs, bounds) if row.get("probe") is not None]
        row, http = metrics(base / "http.jsonl")
        arms[arm] = dict(probe_rounds=len(probes), verify_rounds=len(pairs),
                         steps=sorted({pair["steps"] for pair in pairs}),
                         http=http, windows=windows(base),
                         raw_id_comparison=None)
        for name, probe in probes:
            key = (arm, name, probe["steps"], probe["batch"], probe["rows"],
                   probe["tensor_bytes"], probe["layers"])
            groups.setdefault(key, []).append(probe)
        if reference is not None:
            ref = json.loads((reference / "http.jsonl").read_text().splitlines()[0])["results"]
            arms[arm]["raw_id_comparison"] = compare_requests(ref, row["results"])
    shapes = []
    for key, rows in sorted(groups.items()):
        flat_first = [row for row in rows if row["order"] == "flat-first"]
        hier_first = [row for row in rows if row["order"] == "hier-first"]
        first = dict(flat=[row["flat_ms"] for row in flat_first],
                     hier=[row["hier_ms"] for row in hier_first])
        second = dict(hier=[row["hier_ms"] for row in flat_first],
                      flat=[row["flat_ms"] for row in hier_first])
        first_delta = (median(first["hier"]) - median(first["flat"])
                       if first["flat"] and first["hier"] else None)
        second_delta = (median(second["hier"]) - median(second["flat"])
                        if second["flat"] and second["hier"] else None)
        shapes.append(dict(
            arm=key[0], window=key[1], steps=key[2], batch=key[3], rows=key[4], tensor_bytes=key[5],
            layers=key[6], flat_first_rounds=len(flat_first), hier_first_rounds=len(hier_first),
            deltas_flat_first=[row["hier_ms"] - row["flat_ms"] for row in flat_first],
            deltas_hier_first=[row["hier_ms"] - row["flat_ms"] for row in hier_first],
            position_first=dict(flat_ms=first["flat"], hier_ms=first["hier"],
                                delta_ms=first_delta),
            position_second=dict(flat_ms=second["flat"], hier_ms=second["hier"],
                                 delta_ms=second_delta),
            position_adjusted_ms=(median([first_delta, second_delta])
                                  if first_delta is not None and second_delta is not None else None),
        ))
    return dict(reference=str(reference) if reference else None, arms=arms, shapes=shapes)


def request_budget(out, shadow=False):
    rows, arms = {}, {}
    for arm in ("request",) if shadow else ("batch", "request"):
        data = [json.loads(line) for line in (out / arm / "http.jsonl").read_text().splitlines()]
        for row in data:
            assert all(item["stream_done"]
                       and len(item["streamed_token_ids"]) == item["completion_tokens"]
                       for item in row["results"])
        rows[arm] = data
        arms[arm] = dict(
            loads={row["load"]: dict(
                requests=len(row["results"]), output_token_s=row["output_token_s"],
                goodput_token_s=row["goodput_token_s"],
                p95_ttft_ms=p95([item["ttft_ms"] for item in row["results"]]),
                p95_tpot_ms=p95([item["tpot_ms"] for item in row["results"]]),
                ttft_pass=sum(item["ttft_ms"] <= 3000 for item in row["results"]),
                tpot_pass=sum(item["tpot_ms"] <= 500 for item in row["results"]),
            ) for row in data},
            windows=windows(out / arm))
    diffs = []
    comparison = () if shadow else zip(rows["batch"], rows["request"], strict=True)
    for ref_row, obs_row in comparison:
        if ref_row["load"] != obs_row["load"]:
            raise ValueError("Load order differs between arms")
        diffs.extend(dict(load=ref_row["load"], **item)
                     for item in compare_requests(ref_row["results"], obs_row["results"]))
    steps = tagged(out / "request" / "server.log", "M4_REQ_STEP ")
    rounds = tagged(out / "request" / "server.log", "M4_REQ_BUDGET ")
    by_window = {}
    for name, bounds in window_bounds(out / "request").items():
        observed = in_window([row for row in rounds if "epoch_ns" in row], bounds)
        by_window[name] = dict(rounds=len(observed), differing=sum(row["differing"] for row in observed),
                               scored=sum(sum(row["chosen_counts"].values()) for row in observed),
                               unscored=sum(row["unscored"] for row in observed))
    round_window = {row["round"]: name for name, bounds in window_bounds(out / "request").items()
                    for row in rounds if "epoch_ns" in row
                    and bounds["start"] <= row["epoch_ns"] <= bounds["end"]}
    candidates = {}
    for row in steps:
        name = round_window.get(row["round"])
        if name is None:
            continue
        window = candidates.setdefault(name, dict(records=0, covered=0, steps={}))
        window["records"] += 1
        estimates = row.get("estimates") or {}
        window["covered"] += int(len(estimates) == 3)
        for step, item in estimates.items():
            entry = window["steps"].setdefault(str(step), dict(records=0, samples=[], commits=[], score=[]))
            entry["records"] += 1
            entry["samples"].append(item["samples"])
            entry["commits"].append(item["commits"])
            entry["score"].append(item["score"])
    for window in candidates.values():
        for entry in window["steps"].values():
            for field in ("samples", "commits", "score"):
                entry[field] = round(mean(entry[field]), 6)
        window["coverage"] = round(window["covered"] / window["records"], 3)
    return dict(
        arms=arms,
        request_execution="shadow_scoring",
        request_steps=dict(rounds=len(rounds), per_request=len(steps),
                           executed=dict(sorted(Counter(row["executed"] for row in steps).items())),
                           chosen=dict(sorted(Counter(str(row["chosen"]) for row in steps).items())),
                           differing=sum(row["differing"] for row in rounds),
                           scored=sum(value for row in rounds
                                      for value in row["chosen_counts"].values()),
                           unscored=sum(row["unscored"] for row in rounds),
                           per_round=rounds, by_window=by_window),
        candidate_stats=candidates,
        raw_id_comparison=None if shadow else diffs,
    )


def _client_rows(arm):
    return [json.loads(line.split("M4_PAIR_REQUEST ", 1)[1])
            for line in (arm / "client.log").read_text(errors="replace").splitlines()
            if "M4_PAIR_REQUEST " in line]


def _load_metrics(data):
    return {row["load"]: dict(
        requests=len(row["results"]), output_token_s=row["output_token_s"],
        goodput_token_s=row["goodput_token_s"],
        p95_ttft_ms=p95([item["ttft_ms"] for item in row["results"]]),
        p95_tpot_ms=p95([item["tpot_ms"] for item in row["results"]]),
        ttft_pass=sum(item["ttft_ms"] <= 3000 for item in row["results"]),
        tpot_pass=sum(item["tpot_ms"] <= 500 for item in row["results"]),
    ) for row in data}


def request_cohort(out):
    arms, rows = {}, {}
    for arm in ("batch", "cohort"):
        data = [json.loads(line) for line in (out / arm / "http.jsonl").read_text().splitlines()]
        for row in data:
            assert all(item["stream_done"]
                       and len(item["streamed_token_ids"]) == item["completion_tokens"]
                       for item in row["results"])
        rows[arm] = data
        arms[arm] = dict(loads=_load_metrics(data), windows=windows(out / arm))

    scored = []
    for ref_row, obs_row in zip(rows["batch"], rows["cohort"], strict=True):
        if ref_row["load"] != obs_row["load"]:
            raise ValueError("Load order differs between arms")
        scored.extend(dict(load=ref_row["load"], **item)
                      for item in compare_requests(ref_row["results"], obs_row["results"]))

    warmup = []
    ref_warm = {(row["load"], row["request"]): row for row in _client_rows(out / "batch")
                if row["warmup"]}
    obs_warm = {(row["load"], row["request"]): row for row in _client_rows(out / "cohort")
                if row["warmup"]}
    if set(ref_warm) != set(obs_warm):
        raise ValueError("Warmup request set differs between arms")
    for key in ref_warm:
        warmup.extend(dict(window=f"warmup_{key[0]}", load=key[0], **item)
                      for item in compare_requests([ref_warm[key]], [obs_warm[key]]))

    dispatches = tagged(out / "cohort" / "server.log", "M4_COHORT ")
    per_step = tagged(out / "cohort" / "server.log", "M4_REQ_STEP ")
    round_epoch = {row["round"]: row["epoch_ns"] for row in dispatches}
    for row in per_step:
        row["epoch_ns"] = round_epoch[row["round"]]
    bounds = window_bounds(out / "cohort")
    by_window = {}
    for name, bound in bounds.items():
        window = in_window(dispatches, bound)
        steps = Counter(row["step"] for row in window)
        by_window[name] = dict(
            dispatches=len(window), steps=dict(sorted(steps.items())), widths=len(steps),
            sub_bs=sum(row["sub_bs"] for row in window),
            padding=sum(row["padding"] for row in window),
            rows=sum(row["rows"] for row in window),
            phases=dict(sorted(Counter(row["phase"] for row in window).items())),
            wait_max=max((item["wait_rounds"] for row in window for item in row["reqs"]), default=0),
        )

    per_req = {}
    for row in dispatches:
        for item in row["reqs"]:
            per_req.setdefault(item["rid"], []).append(
                dict(round=row["round"], phase=row["phase"], **item))
    kv_findings = []
    ownership = []
    for rid, seq in per_req.items():
        offsets = {item["seq_len"] - item["prompt_len"] - item["output_len"] for item in seq}
        if len(offsets) != 1 or not offsets <= {-1, 0}:
            kv_findings.append(dict(rid=rid, kind="seq_offset", values=sorted(offsets)))
        indices = [item["decode_batch_idx"] for item in seq]
        if any(nxt - prev != 1 for prev, nxt in zip(indices, indices[1:])):
            kv_findings.append(dict(rid=rid, kind="decode_batch_idx", values=indices))
        kv = [item["kv_committed_len"] for item in seq]
        if any(nxt < prev for prev, nxt in zip(kv, kv[1:])):
            kv_findings.append(dict(rid=rid, kind="kv_not_monotonic", values=kv))
        accepted = [row["accepted"] for row in per_step if row["rid"] == rid]
        grown = [nxt["output_len"] - prev["output_len"] for prev, nxt in zip(seq, seq[1:])]
        if len(accepted) != len(seq) or any(g != a + 1 for g, a in zip(grown, accepted)):
            ownership.append(dict(rid=rid, dispatched=len(seq), accepted=accepted, grown=grown))

    cohort_steps = [int(step) for step in os.environ.get("M4_COHORT_STEPS", "1,4").split(",")]
    executed = [row for row in per_step if row.get("phase") == "fixed"]
    mismatched = [row for row in executed
                  if row.get("assigned") is not None and row["executed"] != row["assigned"]]
    fixed_windows = {name: dict(
        steps=dict(sorted(Counter(row["step"] for row in in_window(dispatches, bound)
                                  if row["phase"] == "fixed").items())),
        dispatched=sum(len(row["reqs"]) for row in in_window(dispatches, bound)
                       if row["phase"] == "fixed"),
    ) for name, bound in bounds.items() if name.startswith("warmup")}
    covered = sorted({row["executed"] for row in executed})
    coverage = {}
    for name, bound in bounds.items():
        records = in_window(per_step, bound)
        stats = {}
        for row in records:
            for step, item in (row.get("estimates") or {}).items():
                stats.setdefault(step, dict(records=0, samples=[]))
                stats[step]["records"] += 1
                stats[step]["samples"].append(item["samples"])
        coverage[name] = dict(
            records=len(records),
            full=sum(len(row.get("estimates") or {}) == 3 for row in records),
            steps={step: dict(records=item["records"],
                              samples=round(mean(item["samples"]), 3))
                   for step, item in sorted(stats.items())},
        )

    acceptance = dict(
        fixed_window_steps=fixed_windows,
        fixed_executed=covered,
        fixed_both=all(step in covered for step in cohort_steps),
        assigned_mismatches=len(mismatched),
        first_mismatch=mismatched[0] if mismatched else None,
        kv_findings=kv_findings,
        ownership=ownership,
        structure_passed=bool(all(step in covered for step in cohort_steps)
                              and not mismatched and not kv_findings and not ownership),
        warmup_raw_id_diffs=warmup,
        passed=bool(all(step in covered for step in cohort_steps)
                    and not mismatched and not kv_findings and not ownership and not warmup),
    )
    reasons = []
    if not acceptance["fixed_both"]:
        reasons.append("fixed widths not all executed")
    if mismatched:
        reasons.append("assigned width mismatch")
    if kv_findings:
        reasons.append("kv/seq alignment")
    if ownership:
        reasons.append("result ownership")
    if warmup:
        reasons.append("warmup raw id divergence")
    if scored:
        reasons.append("scored raw id divergence")
    if os.environ.get("M4_NUMERIC_PROBE") == "1":
        reasons.append("numeric probe timing")
    return dict(
        arms=arms,
        raw_id_comparison=scored,
        acceptance=acceptance,
        cohort_execution=dict(
            by_window=by_window, requests=len(per_req),
            steps=dict(sorted(Counter(item["step"] for seq in per_req.values()
                                      for item in seq).items())),
            coverage=coverage,
        ),
        first_divergence=(warmup or scored or kv_findings or ownership or [None])[0],
        scoring=dict(valid=not reasons, reasons=reasons),
    )


if __name__ == "__main__":
    mode, directory, *args = sys.argv[1:]
    out = Path(directory)
    if mode == "numerics":
        result = numeric(out, Path(args[0]))
    elif mode == "comm_probe":
        result = comm_probe(out, Path(args[0]) if args else None)
    elif mode == "request_budget":
        result = request_budget(out, args == ["shadow"])
    elif mode == "request_cohort":
        result = request_cohort(out)
    else:
        result = pressure(out, mode == "trigger")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
