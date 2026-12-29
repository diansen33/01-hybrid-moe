"""Build disjoint Hybrid-MoE evaluation manifests from public text datasets."""

import argparse
import csv
from datetime import datetime
import json
from math import log1p
from pathlib import Path
from random import Random

from transformers import AutoTokenizer


def chats(path):
    for item in json.loads(path.read_text(encoding="utf-8")):
        turns = item["conversations"]
        if len(turns) < 2 or turns[0]["from"] != "human" or turns[1]["from"] != "gpt":
            continue
        yield str(item["id"]), [dict(role="user", content=turns[0]["value"])], turns[1]["value"]


def speed_rows(paths):
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            category, sub_category = row["category"], row.get("sub_category")
            if category in {"coding", "reasoning", "math"} or sub_category in {"code_completion", "Math"}:
                kind = "code_reasoning"
            elif category in {"summarization", "rag"} or sub_category in {"open_books", "NIAH", "sort"}:
                kind = "document"
            else:
                continue
            prompt = row["turns"][0]
            if "FULL BENCHMARK DATA SHOULD BE FETCHED" in prompt:
                continue
            # Share source IDs across dataset subsets to keep related examples together.
            group = row["source"] + ":" + str(row["src_id"])
            yield group, kind, [dict(role="user", content=prompt)]


def length(tokenizer, messages, thinking=False):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return len(tokenizer.encode(prompt, add_special_tokens=False))


def distribute(pool, calibration, test, rng, kind):
    rng.shuffle(pool)
    if len(pool) < calibration + test:
        raise ValueError(f"Need {calibration+test} unique {kind} prompts, found {len(pool)}")
    return pool[:calibration], pool[calibration:calibration+test]


def write_manifest(path, rows, rng):
    rng.shuffle(rows)
    elapsed = 0.0
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            elapsed += rng.expovariate(1)
            stream.write(json.dumps(dict(row, arrival_units=elapsed), ensure_ascii=False) + "\n")


def azure_manifest(manifest, source, skip):
    # Preserve the time sequence and paired context/output lengths of one window.
    with source.open(encoding="utf-8-sig", newline="") as stream:
        trace = sorted((datetime.fromisoformat(r["TIMESTAMP"].replace("Z", "+00:00")),
                        int(r["ContextTokens"]), int(r["GeneratedTokens"]))
                       for r in csv.DictReader(stream))
    window = trace[skip:skip + len(manifest)]
    if len(window) != len(manifest) or window[-1][0] <= window[0][0]:
        raise ValueError("Azure window must cover the full manifest over a positive interval")
    scale = (len(window) - 1) / (window[-1][0] - window[0][0]).total_seconds()
    remaining = list(manifest)
    for timestamp, input_tokens, output_tokens in window:
        def distance(row):
            return (abs(log1p(row["prompt_tokens"]) - log1p(input_tokens)) +
                    abs(log1p(row["max_tokens"]) - log1p(output_tokens)))
        row = min(remaining, key=distance)
        remaining.remove(row)
        yield dict(row, arrival_units=(timestamp-window[0][0]).total_seconds()*scale,
                   trace_context_tokens=input_tokens, trace_generated_tokens=output_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--speed", type=Path, nargs="+", required=True,
                        help="Qualitative and throughput records exported as JSONL")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--azure-conversation", type=Path)
    parser.add_argument("--azure-code", type=Path)
    args = parser.parse_args()
    rng = Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    pools = {"chat": [], "document": [], "code_reasoning": []}
    seen = set()
    # Use a shared key for the resulting model-visible prefixes.
    for group, messages, answer in chats(args.sharegpt):
        key = messages[0]["content"].strip()
        tokens = length(tokenizer, messages)
        if key in seen or not 32 <= tokens <= 1024:
            continue
        seen.add(key)
        cap = min(384, max(48, len(tokenizer.encode(answer, add_special_tokens=False))))
        pools["chat"].append(dict(id="chat:" + group, category="chat", messages=messages,
                                  max_tokens=cap, prompt_tokens=tokens, thinking=False))
    for group, kind, messages in speed_rows(args.speed):
        key = (group, messages[0]["content"].strip())
        if key[0] in seen or key[1] in seen:
            continue
        thinking = kind == "code_reasoning"
        tokens = length(tokenizer, messages, thinking)
        lo, hi = (1024, 8192) if kind == "document" else (64, 4096)
        if not lo <= tokens <= hi:
            continue
        seen.update(key)
        cap = rng.choice((96, 128, 192, 256) if not thinking else (384, 512, 768, 1024))
        pools[kind].append(dict(id=kind+":"+group, category=kind, messages=messages,
                                max_tokens=cap, prompt_tokens=tokens, thinking=thinking))
    short_cal, short_test = distribute(pools["chat"], 200, 1000, rng, "short chat")
    mix_cal, mix_test = distribute(pools["chat"][1200:], 120, 600, rng, "mixed chat")
    for kind in ("document", "code_reasoning"):
        cal, test = distribute(pools[kind], 40, 200, rng, kind)
        mix_cal.extend(cal)
        mix_test.extend(test)
    args.out.mkdir(parents=True)
    for name, rows in (("chat-calibration", short_cal), ("chat-test", short_test),
                       ("mixed-calibration", mix_cal), ("mixed-test", mix_test)):
        write_manifest(args.out / (name + ".jsonl"), rows, rng)
    azure_rows = short_test + pools["document"][240:] + pools["code_reasoning"][240:]
    for name, rows, source in (("azure-conversation", azure_rows, args.azure_conversation),
                               ("azure-code", azure_rows, args.azure_code)):
        if source:
            with (args.out / (name + ".jsonl")).open("x", encoding="utf-8") as stream:
                for row in azure_manifest(rows, source, 0):
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "sources.json").write_text(json.dumps(
        dict(tokenizer=args.tokenizer, revision=args.revision, seed=args.seed,
             sharegpt=str(args.sharegpt), speed=list(map(str, args.speed)),
             azure_conversation=str(args.azure_conversation), azure_code=str(args.azure_code)), indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
