"""Issue the two long prompts once for the P1A GDN extend capture."""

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


def prompts():
    with (CORPUS / "chinese/documents.jsonl").open(encoding="utf-8") as file:
        article = json.loads(next(file))["text"][:1600]
    with (CORPUS / "code/documents.jsonl").open(encoding="utf-8") as file:
        code = json.loads(next(file))["text"][:3500]
    return [
        ("document", "m4-gdn-document",
         "根据资料，概述数学由哪些实际问题发展而来，用中文回答。\n\n" + article),
        ("code_review", "m4-gdn-code_review",
         "Read this CPython source and explain what _Feature.getOptionalRelease() "
         "and getMandatoryRelease() are used for.\n\n" + code),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--mode", default="mixed")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    model = requests.get(f"{base}/v1/models", timeout=15).json()["data"][0]["id"]

    def generate(item):
        name, rid, prompt = item
        request = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": int(os.environ.get("M4_GDN_MAX_TOKENS") or 24),
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "logprobs": True,
            "return_token_ids": True,
            "rid": rid,
        }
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
        row = dict(request=name, rid=rid, text="".join(parts),
                   completion_tokens=(usage or {}).get("completion_tokens", 0),
                   prompt_tokens=(usage or {}).get("prompt_tokens"),
                   output_ids=token_ids, stream_done=done,
                   elapsed_s=perf_counter() - start)
        print("M4_GDN_CAPTURE_REQUEST " + json.dumps(row), file=sys.stderr, flush=True)
        return row

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts())) as pool:
        results = list(pool.map(generate, prompts()))
    wall = perf_counter() - start
    print(json.dumps(dict(
        concurrency=len(results), load="spaced", results=results, wall_s=wall,
        output_token_s=sum(row["completion_tokens"] for row in results) / wall,
        arrival_gap_s=0.0,
    )), flush=True)


if __name__ == "__main__":
    main()
