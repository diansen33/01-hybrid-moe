"""Run the two historical sensitive prompts for the Adaptive MTP arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import requests


CORPUS = Path("/private/aiinfra/assets/moe-fixed-corpus-v1-20261108")
READ_TIMEOUT_S = int(os.environ.get("M4_HTTP_READ_TIMEOUT") or 300)
MAX_TOKENS = int(os.environ.get("M4_MTP_ARM_MAX_TOKENS") or 24)
LOW_ACC_SINKS = int(os.environ.get("M4_MTP_LOW_ACC_SINKS") or 0)
SINK_MAX_TOKENS = int(os.environ.get("M4_MTP_LOW_ACC_TOKENS") or MAX_TOKENS)


def samples():
    with (CORPUS / "code/documents.jsonl").open(encoding="utf-8") as file:
        code = json.loads(next(file))["text"][:3500]
    items = [
        ("zh_qa", "m4-mtp-zh_qa",
         "为什么同一台双路服务器上，跨 NUMA 的 GPU 通信通常比同一 NUMA 节点内更慢？请用中文举一个例子。"),
        ("code_review", "m4-mtp-code_review",
         "Read this CPython source and explain what _Feature.getOptionalRelease() "
         "and getMandatoryRelease() are used for.\n\n" + code),
    ]
    for index in range(LOW_ACC_SINKS):
        items.append((f"lowacc{index}", f"m4-mtp-lowacc-{index}",
                      "请随机写 24 个互不相同的中文词语，不要解释，不要重复，不要组成句子。"))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--mode", default="mixed")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    model = requests.get(f"{base}/v1/models", timeout=15).json()["data"][0]["id"]

    def generate(item):
        name, rid, prompt = item
        temperature = 0
        request = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=MAX_TOKENS if name in ("zh_qa", "code_review") else SINK_MAX_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
            chat_template_kwargs={"enable_thinking": False},
            logprobs=True, return_token_ids=True, rid=rid,
        )
        start = perf_counter()
        parts, token_ids = [], []
        usage, done = None, False
        with requests.post(f"{base}/v1/chat/completions", json=request,
                           timeout=(10, READ_TIMEOUT_S)) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                data = json.loads(payload)
                usage = data.get("usage") or usage
                for choice in data.get("choices", []):
                    for item_logprob in (choice.get("logprobs") or {}).get("content") or []:
                        token_ids.append(item_logprob["token_id"])
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        parts.append(content)
        row = dict(request=name, rid=rid, temperature=temperature, text="".join(parts),
                   completion_tokens=(usage or {}).get("completion_tokens", 0),
                   prompt_tokens=(usage or {}).get("prompt_tokens"),
                   output_ids=token_ids, stream_done=done,
                   elapsed_s=perf_counter() - start)
        print("M4_MTP_ARM " + json.dumps(row), file=sys.stderr, flush=True)
        return row

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(samples())) as pool:
        results = list(pool.map(generate, samples()))
    wall = perf_counter() - start
    print(json.dumps(dict(
        concurrency=len(results), load="spaced", results=results, wall_s=wall,
        output_token_s=sum(row["completion_tokens"] for row in results) / wall,
        arrival_gap_s=0.0,
    )), flush=True)


if __name__ == "__main__":
    main()
