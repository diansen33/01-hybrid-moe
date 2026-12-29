"""Run a one-token diagnostic or verify meaningful Qwen35 SSE output."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter, sleep, time_ns

import requests


PROMPT = "What is the capital of France? Answer in one short sentence."
MIXED_GAPS = {"spaced": 4.0, "burst": 0.25}
MIXED_TTFT_MS = int(os.environ.get("M4_SLO_TTFT_MS") or 3000)
MIXED_TPOT_MS = int(os.environ.get("M4_SLO_TPOT_MS") or 500)
MIXED_MAX_TOKENS = int(os.environ.get("M4_MIXED_MAX_TOKENS") or 24)
READ_TIMEOUT_S = int(os.environ.get("M4_HTTP_READ_TIMEOUT") or 300)
TRITON_SERVING_COMPILE = re.compile(
    rb"Triton kernel '([^']+)' took [0-9.]+ s to compile after serving started"
)


def serving_compiles(log_path, offset):
    with log_path.open("rb") as log:
        log.seek(offset)
        return sorted({match.group(1).decode("utf-8")
                       for match in TRITON_SERVING_COMPILE.finditer(log.read())})


def mixed_shape(prompt_count):
    selected = os.environ.get("M4_MIXED_LOADS", "spaced,burst").split(",")
    loads = [name for name in ("spaced", "burst") if name in selected]
    override = os.environ.get("M4_MIXED_GAPS")
    gaps = (dict(zip(("spaced", "burst"), map(float, override.split(","))))
            if override else MIXED_GAPS)
    fanout = int(os.environ.get("M4_MIXED_CONCURRENCY", "0")) or 2 * prompt_count
    return [(load, gaps[load], fanout) for load in loads]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--mode", choices=("diagnostic", "acceptance", "baseline", "mtp_probe", "mixed"), required=True)
    args = parser.parse_args()
    diagnostic = args.mode == "diagnostic"
    baseline = args.mode == "baseline"
    mtp_probe = args.mode == "mtp_probe"
    mixed = args.mode == "mixed"
    prompts = [("reference", PROMPT)]
    if baseline or mixed:
        corpus = Path("/private/aiinfra/assets/moe-fixed-corpus-v1-20261108")
        with (corpus / "chinese/documents.jsonl").open(encoding="utf-8") as file:
            article = json.loads(next(file))["text"][:1600]
        with (corpus / "code/documents.jsonl").open(encoding="utf-8") as file:
            code = json.loads(next(file))["text"][:3500]
        prompts = [
            ("debug", "My Python service sometimes returns duplicate records when a client retries after a timeout. Suggest a concrete database-backed fix."),
            ("zh_qa", "为什么同一台双路服务器上，跨 NUMA 的 GPU 通信通常比同一 NUMA 节点内更慢？请用中文举一个例子。"),
            ("document", "根据资料，概述数学由哪些实际问题发展而来，用中文回答。\n\n" + article),
            ("code_review", "Read this CPython source and explain what _Feature.getOptionalRelease() and getMandatoryRelease() are used for.\n\n" + code),
        ]
    base = args.base_url.rstrip("/")
    inventory = requests.get(f"{base}/v1/models", timeout=15)
    inventory.raise_for_status()
    model = inventory.json()["data"][0]["id"]
    query = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 1 if diagnostic else MIXED_MAX_TOKENS,
        "stream": not diagnostic,
        "chat_template_kwargs": {"enable_thinking": False},
        "logprobs": True,
    }
    if not diagnostic:
        query["stream_options"] = {"include_usage": True}
    if mixed:
        query["return_token_ids"] = True

    def generate(index, rid=None):
        name, prompt = prompts[index % len(prompts)]
        request = dict(query, messages=[{"role": "user", "content": prompt}])
        if rid is not None:
            request["rid"] = rid
        start = perf_counter()
        parts, times = [], []
        streamed_tokens = []
        streamed_token_ids = []
        first_logprob = None
        usage = None
        done = False
        errors, finish_reasons = [], []
        submitted_ns = time_ns()
        with requests.post(f"{base}/v1/chat/completions", json=request,
                           stream=not diagnostic, timeout=(10, READ_TIMEOUT_S if baseline or mixed else 160)) as response:
            response.raise_for_status()
            if diagnostic:
                data = response.json()
                choice = data["choices"][0]
                parts.append(choice["message"].get("content") or "")
                usage = data.get("usage")
                logprobs = (choice.get("logprobs") or {}).get("content") or []
                first_logprob = logprobs[0]["logprob"] if logprobs else None
            else:
                for line in response.iter_lines():
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    data = json.loads(payload)
                    if "error" in data:
                        errors.append(data["error"])
                    usage = data.get("usage") or usage
                    for choice in data.get("choices", []):
                        if choice.get("finish_reason") is not None:
                            finish_reasons.append(choice["finish_reason"])
                        logprobs = (choice.get("logprobs") or {}).get("content") or []
                        if first_logprob is None and logprobs:
                            first_logprob = logprobs[0]["logprob"]
                        if mixed:
                            streamed_tokens.extend(item["token"] for item in logprobs)
                            streamed_token_ids.extend(item["token_id"] for item in logprobs)
                        content = (choice.get("delta") or {}).get("content")
                        if content:
                            parts.append(content)
                            times.append(perf_counter())
        tokens = (usage or {}).get("completion_tokens", 0)
        return {
            "request": index, "text": "".join(parts), "completion_tokens": tokens,
            "workload": name, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "chunk_gaps_ms": [1000 * (b - a) for a, b in zip(times, times[1:])],
            "first_token_logprob": first_logprob, "stream_done": done,
            "submitted_ns": submitted_ns, "terminal_ns": time_ns(),
            "sse_errors": errors, "finish_reasons": finish_reasons,
            **({
                "streamed_tokens": streamed_tokens,
                "streamed_token_ids": streamed_token_ids,
            } if mixed else {}),
            "elapsed_s": perf_counter() - start,
            "ttft_ms": 1000 * (times[0] - start) if times else None,
            "tpot_ms": 1000 * (times[-1] - times[0]) / (tokens - 1)
            if len(times) > 1 and tokens > 1 else None,
        }

    if mixed:
        pair = os.environ.get("M4_PAIR_VERIFY") == "1"
        numeric = os.environ.get("M4_NUMERIC_PROBE") == "1"
        cohort = os.environ.get("M4_REQUEST_COHORT", "0") not in ("", "0")
        compile_log = os.environ.get("M4_COMPILE_LOG")
        compile_log = Path(compile_log) if compile_log else None

        # Replay the same request-to-width mapping across the frontier arms.
        frozen = os.environ.get("M4_PACKED_CONTINUOUS", "0") not in ("0", "1")

        rid_probe = os.environ.get("M4_RID_PROBE") == "1"
        window_number = 0

        def arriving(index, epoch, gap, load, warmup):
            offset = index * gap
            sleep(max(0, epoch + offset - perf_counter()))
            arrival = perf_counter() - epoch
            if frozen and (not rid_probe or window_number > 2):
                rid = f"m4-frontier-w{window_number:04d}-{load}-{index:02d}"
            elif frozen or cohort or (numeric and pair):
                rid = f"m4-cohort-{int(warmup)}-{load}-{index}"
            else:
                rid = f"m4-numerics-{load}-{index}" if numeric and not warmup else None
            row = generate(index, rid)
            row["arrival_s"] = offset
            row["actual_arrival_s"] = arrival
            if pair:
                print("M4_PAIR_REQUEST " + json.dumps(dict(load=load, warmup=warmup, window=window_number, rid=rid, **row)),
                      file=sys.stderr, flush=True)
            return row

        def run_window(load, gap, count, warmup):
            nonlocal window_number
            window_number += 1
            if pair and warmup and os.environ.get("M4_PAIR_WARMUP_GAP"):
                gap = float(os.environ["M4_PAIR_WARMUP_GAP"])
            start_ns = time_ns()
            compile_offset = compile_log.stat().st_size if compile_log else None
            if pair:
                print(f"M4_PAIR_WINDOW start {int(warmup)} {load} {start_ns} gap={gap}",
                      file=sys.stderr, flush=True)
            epoch = perf_counter()
            with ThreadPoolExecutor(max_workers=count) as pool:
                futures = [pool.submit(arriving, i, epoch, gap, load, warmup) for i in range(count)]
                results = [future.result() for future in futures]
            wall = perf_counter() - epoch
            if pair:
                print(f"M4_PAIR_WINDOW end {int(warmup)} {load} {time_ns()}",
                      file=sys.stderr, flush=True)
            good_tokens = 0
            invalid = []
            for row in results:
                tokens = row["completion_tokens"]
                if (row["sse_errors"] or not row["stream_done"] or not row["text"].strip()
                        or tokens != len(row["streamed_tokens"])
                        or tokens != len(row["streamed_token_ids"])
                        or row["ttft_ms"] is None or row["tpot_ms"] is None
                        or row["first_token_logprob"] is None
                        or not math.isfinite(row["first_token_logprob"])):
                    if not rid_probe:
                        raise ValueError(f"Invalid mixed-load SSE for {load}, request {row['request']}: {row}")
                    invalid.append(row["request"])
                    continue
                if row["ttft_ms"] <= MIXED_TTFT_MS and row["tpot_ms"] <= MIXED_TPOT_MS:
                    good_tokens += tokens
            compiles = serving_compiles(compile_log, compile_offset) if compile_log else None
            print(json.dumps(dict(
                concurrency=count, load=load, results=results, wall_s=wall,
                expected_loads=[window[0] for window in windows],
                output_token_s=sum(row["completion_tokens"] for row in results) / wall,
                goodput_token_s=good_tokens / wall, arrival_gap_s=gap,
                serving_compiles=compiles,
            )), file=sys.stderr if warmup else sys.stdout, flush=True)
            if rid_probe:
                print(f"M4_RID_WINDOW window={window_number} invalid={invalid}", file=sys.stderr, flush=True)
                return invalid
            return compiles

        windows = mixed_shape(len(prompts))
        if rid_probe:
            (load, _, count), = windows
            results = [run_window(load, 0, count, True) for _ in range(4)]
            if any(results[2:]):
                raise ValueError(f"Unique RID windows failed: {results[2:]}")
            return
        pending = windows
        warmup_max = int(os.environ["M4_WARMUP_MAX"]) if compile_log else 1
        if warmup_max < 1:
            raise ValueError("M4_WARMUP_MAX must be positive")
        for _ in range(warmup_max):
            pending = [window for window in pending if run_window(*window, True)]
            if not pending:
                break
        if os.environ.get("M4_WARMUP_ONLY") == "1":
            return
        failed = []
        for window in windows:
            if window in pending:
                print(f"M4_WARMUP_EXHAUSTED {window[0]}", file=sys.stderr, flush=True)
                failed.append(window[0])
            elif run_window(*window, False):
                failed.append(window[0])
        if failed:
            raise RuntimeError(f"Serving compilation blocked valid scoring for {', '.join(failed)}")
        return

    sequence = (1, 4, 4, 1) if baseline else (1,) if diagnostic else (1, 4)
    steady = baseline and os.environ.get("HYBRID_MOE_STEADY_BASELINE") == "1"
    warmup_trials = ()
    if steady:
        extra = int(os.environ.get("HYBRID_MOE_EXTRA_BATCH_WARMUPS", "0"))
        warmup_trials = (1,) + (4,) * (1 + extra)
        sequence = warmup_trials + sequence
    if mtp_probe:
        sequence = (1, 1)
    for rep, count in enumerate(sequence):
        if diagnostic and os.environ.get("HYBRID_MOE_DIAGNOSTIC_MARKER"):
            Path(os.environ["HYBRID_MOE_DIAGNOSTIC_MARKER"]).touch(exist_ok=False)
        if steady:
            cache = requests.post(f"{base}/flush_cache", params={"timeout": 10}, timeout=15)
            cache.raise_for_status()
        if mtp_probe:
            query["max_tokens"] = (1, 8)[rep]
            print(f"MTP_PROBE start max_tokens={query['max_tokens']}", file=sys.stderr, flush=True)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(generate, range(len(prompts) if baseline else count)))
        wall = perf_counter() - start
        warmup = rep < len(warmup_trials)
        print(json.dumps({
            "concurrency": count, "trial": rep, "wall_s": wall, "results": results,
            "warmup": warmup,
            "output_token_s": sum(row["completion_tokens"] for row in results) / wall,
        }), file=sys.stderr if warmup else sys.stdout, flush=True)
        if not diagnostic:
            for row in results:
                score = row["first_token_logprob"]
                single_token_probe = mtp_probe and rep == 0
                valid_text = (any(ch.isalnum() for ch in row["text"]) if baseline or single_token_probe
                              else re.search(r"\bParis\b", row["text"], re.I))
                if (not row["stream_done"] or not valid_text
                        or score is None or not math.isfinite(score) or not -3.4e38 < score <= 0
                        or row["ttft_ms"] is None
                        or (not single_token_probe and row["tpot_ms"] is None)):
                    raise ValueError(f"Reference answer failed at concurrency {count}, request {row['request']}")


if __name__ == "__main__":
    main()
