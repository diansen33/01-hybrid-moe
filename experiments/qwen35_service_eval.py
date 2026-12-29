"""Replay a frozen Hybrid-MoE request manifest against an OpenAI-compatible service."""

import argparse
import asyncio
import json
from math import ceil
from pathlib import Path
import sys
import time

import aiohttp

from qwen35_http_gate import serving_compiles


def read_rows(path):
    # splitlines() also splits on U+2028/U+2029/NEL, which appear raw in document prose.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


async def request(session, base, model, row, origin, offset, *, rid=None, on_first=None):
    await asyncio.sleep(max(0, origin + offset - time.monotonic()))
    sent = time.monotonic()
    result = dict(id=row["id"], category=row["category"], planned_s=offset,
                  sent_s=sent-origin, tokens=0, done=False, error=None)
    chunks = []
    request_id = {"rid": rid} if rid is not None else {}
    if "cache_salt" in row:
        request_id["cache_salt"] = row["cache_salt"]
    if rid is not None:
        result["rid"] = rid
    try:
        async with session.post(base + "/v1/chat/completions", json=dict(
                model=model, messages=row["messages"], temperature=0,
                max_tokens=row["max_tokens"], stream=True,
                chat_template_kwargs={"enable_thinking": row.get("thinking", False)},
                stream_options={"include_usage": True}, **request_id)) as response:
            response.raise_for_status()
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    result["done"] = True
                    break
                event = json.loads(payload)
                if event.get("error"):
                    result["error"] = event["error"]
                    break
                if event.get("usage"):
                    result["tokens"] = event["usage"]["completion_tokens"]
                    result["prompt_tokens"] = event["usage"]["prompt_tokens"]
                if any(choice["delta"].get("content") or choice["delta"].get("reasoning_content")
                       for choice in event.get("choices", [])):
                    chunks.append(time.monotonic() - origin)
                    if len(chunks) == 1 and on_first is not None:
                        on_first()
    except (aiohttp.ClientError, TimeoutError, ValueError) as error:
        result["error"] = str(error)
    result["end_s"] = time.monotonic() - origin
    result["ttft_ms"] = (chunks[0] - offset) * 1000 if chunks else None
    result["tpot_ms"] = ((chunks[-1] - chunks[0]) * 1000 / (result["tokens"] - 1)
                         if len(chunks) > 1 and result["tokens"] > 1 else None)
    result["chunk_gaps_ms"] = [(b - a) * 1000 for a, b in zip(chunks, chunks[1:])]
    result["ok"] = result["done"] and result["error"] is None and bool(chunks) and result["tokens"] > 0
    return result


async def burst(session, base, model, rows, stage, rate):
    started = time.monotonic()
    results = await asyncio.gather(*(request(session, base, model, row, started, 0) for row in rows))
    if not results or any(not row["ok"] for row in results):
        raise RuntimeError(stage + " requests failed")
    wall = time.monotonic() - started
    ttft = sorted(row["ttft_ms"] for row in results)
    print(json.dumps(dict(stage=stage, requests=len(results), wall_s=round(wall, 1),
                          tokens_s=round(sum(row["tokens"] for row in results) / wall, 1),
                          demand_tokens_s=round(rate * sum(row["max_tokens"] for row in rows)
                                                / len(rows), 1),
                          ttft_p95_ms=round(ttft[int(0.95 * len(ttft))], 1))),
          file=sys.stderr, flush=True)
    return results


def summarize(results, arrival_end):
    def quantiles(values):
        ordered = sorted(value for value in values if value is not None)
        return {f"p{q}": ordered[ceil(q / 100 * len(ordered))-1] if ordered else None
                for q in (50, 95, 99)}

    def good(row, tpot):
        return (row["ok"] and row["ttft_ms"] <= 3000 and
                (row["tokens"] == 1 or
                 row["tpot_ms"] is not None and row["tpot_ms"] <= tpot))

    wall = max(row["end_s"] for row in results)
    counts = {}
    for threshold in (500, 200):
        passed = [row for row in results if good(row, threshold)]
        counts[str(threshold)] = dict(attainment=len(passed) / len(results),
                                      requests_s=len(passed) / wall,
                                      tokens_s=sum(r["tokens"] for r in passed) / wall)
    categories = {}
    for name in sorted({r["category"] for r in results}):
        group = [r for r in results if r["category"] == name]
        categories[name] = dict(requests=len(group), attainment=sum(good(r, 500) for r in group)/len(group),
                                failures=sum(not r["ok"] for r in group))
    # Window-end backlog is reported over consecutive arrival quarters.
    backlog = [sum(r["planned_s"] <= edge < r["end_s"] for r in results)
               for edge in (arrival_end * part / 4 for part in (1, 2, 3, 4))]
    return dict(requests=len(results), failures=sum(not r["ok"] for r in results),
                arrival_span_s=arrival_end, wall_s=wall, drain_s=wall-arrival_end,
                arrival_lag_ms=quantiles((r["sent_s"]-r["planned_s"])*1000 for r in results),
                backlog=backlog, slo=counts, categories=categories,
                ttft_ms=quantiles(r["ttft_ms"] for r in results if r["ok"]),
                tpot_ms=quantiles(r["tpot_ms"] for r in results if r["ok"]),
                chunk_gap_ms=quantiles(g for r in results if r["ok"] for g in r["chunk_gaps_ms"]),
                tokens_s=sum(r["tokens"] for r in results if r["ok"]) / wall)


async def replay(args, rows, offsets):
    base = args.base_url.rstrip("/")
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=900)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(base + "/v1/models") as response:
            response.raise_for_status()
            model = (await response.json())["data"][0]["id"]
        if args.warmup:
            warmup = read_rows(args.warmup)
            # Scored rows stay uncached: the cache is never flushed because
            # /flush_cache aborts the hybrid pools on this build.
            if len(warmup) < 64:
                raise ValueError("Warmup manifest needs 32 warmup and 32 preflight rows")
            if {r["id"] for r in warmup} & {r["id"] for r in rows}:
                raise ValueError("Warmup and scored manifests share request IDs")
            await burst(session, base, model, warmup[:32], "warmup", args.rate)
            # Full-width shapes only appear under load; compiles here are one-off.
            for attempt in range(3):
                offset = args.server_log.stat().st_size if args.server_log else None
                await burst(session, base, model, warmup[32:64], "preflight", args.rate)
                compiled = serving_compiles(args.server_log, offset) if offset is not None else []
                if not compiled:
                    break
                print("preflight compiled", compiled, file=sys.stderr, flush=True)
            else:
                raise RuntimeError("Serving-time compilation persists after preflight")
        args.out.mkdir(parents=True)
        compile_offset = args.server_log.stat().st_size if args.server_log else None
        origin = time.monotonic()
        futures = [request(session, base, model, row, origin, offset)
                   for row, offset in zip(rows, offsets)]
        with (args.out / "requests.jsonl").open("x", encoding="utf-8") as stream:
            results = []
            for future in asyncio.as_completed(futures):
                result = await future
                results.append(result)
                stream.write(json.dumps(result) + "\n")
    report = summarize(results, offsets[-1])
    report.update(model=model, rate=args.rate, manifest=str(args.manifest))
    report["serving_compiles"] = (serving_compiles(args.server_log, compile_offset)
                                  if args.server_log else None)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rate", required=True, type=float)
    parser.add_argument("--warmup", type=Path)
    parser.add_argument("--server-log", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    if not rows or args.rate <= 0:
        parser.error("A nonempty manifest and positive rate are required")
    offsets = [row["arrival_units"] / args.rate for row in rows]
    if offsets[0] < 0 or offsets != sorted(offsets):
        parser.error("Manifest arrivals must be nonnegative and sorted")
    asyncio.run(replay(args, rows, offsets))


if __name__ == "__main__":
    main()
