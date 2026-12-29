"""Send pretokenized batches to the native SGLang endpoint and compare target scores."""
import argparse
import json
import os
from pathlib import Path

import requests


def first_delta(ref, row):
    if ref["output_ids"] == row["output_ids"]:
        token_delta = None
    else:
        overlap = zip(ref["output_ids"], row["output_ids"])
        token_delta = next((i for i, (a, b) in enumerate(overlap) if a != b),
                           min(len(ref["output_ids"]), len(row["output_ids"])))
    scores = zip(ref["top2"], row["top2"])
    score_delta = next((i for i, (a, b) in enumerate(scores)
                        if (token_delta is None or i <= token_delta) and a != b), None)
    return {"first_id_delta": token_delta, "first_same_prefix_top2_logprob_delta": score_delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--mode", choices=["invariance"], required=True)
    args = parser.parse_args()
    ids = json.loads(Path(os.environ["M4_MATRIX_PROMPT"]).read_text())
    peers = [ids[i:] + ids[:i] for i in range(1, 8)]
    cases = {"A": (1, 0), "B": (4, 0), "C": (4, 2), "D": (8, 0)}
    wanted = set(os.environ.get("M4_MATRIX_CASES", "ABCD"))
    cases = {name: spec for name, spec in cases.items() if name in wanted}
    runs = {name: [] for name in cases}
    repeat = int(os.environ.get("M4_MATRIX_REPEAT", "10"))
    session = requests.Session()
    print(json.dumps(dict(kind="fixture", target=ids, peers=peers, cases=cases)), flush=True)
    for i in range(repeat):
        for name, (size, target) in cases.items():
            prompts = peers[:size - 1]
            prompts.insert(target, ids)
            rids = [f"m4-matrix-{name}-{i}-{j}" for j in range(size)]
            res = session.post(f"{args.base_url}/generate", json=dict(
                input_ids=prompts, rid=rids, return_logprob=True, top_logprobs_num=2,
                sampling_params=dict(temperature=0, max_new_tokens=24, ignore_eos=True),
            ), timeout=(10, 600))
            res.raise_for_status()
            values = {row["meta_info"]["id"]: row for row in res.json()}
            assert set(values) == set(rids)
            row = values[rids[target]]
            info = row["meta_info"]
            assert len(row["output_ids"]) == len(info["output_top_logprobs"]) == 24
            result = dict(kind="trial", case=name, repeat=i, target_rid=rids[target],
                          requested_order=rids, output_ids=row["output_ids"],
                          top2=info["output_top_logprobs"], sampled=info["output_token_logprobs"],
                          cached_tokens=info.get("cached_tokens"))
            runs[name].append(result)
            print(json.dumps(result), flush=True)
    controls = {name: [first_delta(values[0], trial) for trial in values[1:]] for name, values in runs.items()}
    comparisons = {f"{a}/{b}": first_delta(runs[a][0], runs[b][0])
                   for a, b in (("A", "B"), ("B", "C"), ("A", "D"))
                   if runs.get(a) and runs.get(b)}
    print(json.dumps(dict(kind="summary", repeats=repeat, controls=controls, comparisons=comparisons)), flush=True)


if __name__ == "__main__":
    main()
