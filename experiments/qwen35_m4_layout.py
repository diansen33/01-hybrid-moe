"""E layout replay. One global arrival clock, one POST per request."""
import asyncio
import json
from pathlib import Path
import sys
import time

import aiohttp

from qwen35_service_eval import read_rows, request, serving_compiles, summarize


def route(policy, preferred, active, waiting, pending_tokens):
    if policy == "static":
        return preferred
    # Bound the extra load to two requests relative to the least busy replica.
    low = min(active)
    def cost(j):
        if policy == "least":
            return active[j]
        if policy == "first":
            return waiting[j]
        if policy == "prefill":
            return pending_tokens[j]
        if policy == "joint":
            # Heuristic: a pending request plus one load unit per 512 prompt tokens.
            return active[j] + pending_tokens[j] / 512
        raise ValueError(policy)
    return min((j for j, n in enumerate(active) if n <= low + 1),
               key=lambda j: (cost(j), active[j], j != preferred))


async def replay(directory, manifest, rate, routing, name):
    logs = sorted(directory.glob("server*.log"))
    bases = [f"http://127.0.0.1:{31080+i}" for i in range(len(logs))]
    rows = read_rows(manifest)
    out = directory / name
    out.mkdir()
    active = [0] * len(bases)
    waiting = [0] * len(bases)
    pending_tokens = [0] * len(bases)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=900)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        models = []
        for base in bases:
            async with session.get(base + "/v1/models") as response:
                response.raise_for_status()
                models.append((await response.json())["data"][0]["id"])
        if len(set(models)) != 1:
            raise ValueError(models)
        offsets = [(row["arrival_units"] - rows[0]["arrival_units"]) / rate for row in rows]
        marks = [log.stat().st_size for log in logs]
        wall_ns = time.time_ns()
        origin = time.monotonic()
        (out / "clock.json").write_text(json.dumps(
            dict(monotonic_s=origin, unix_ns=wall_ns, server_log_offsets=marks)) + "\n")

        async def send(i, row, offset):
            await asyncio.sleep(max(0, origin + offset - time.monotonic()))
            # Flip first replica every four requests to balance the four burst categories.
            preferred = (i + i // 4) % len(bases)
            dest = route(routing, preferred, active, waiting, pending_tokens)
            before = dict(inflight_before=active.copy(), waiting_before=waiting.copy(),
                          pending_tokens_before=pending_tokens.copy(),
                          least_dest=route("least", preferred, active, waiting, pending_tokens))
            active[dest] += 1
            waiting[dest] += 1
            pending_tokens[dest] += row["prompt_tokens"]
            pending = True

            def first():
                nonlocal pending
                waiting[dest] -= 1
                pending_tokens[dest] -= row["prompt_tokens"]
                pending = False

            # Keep every suffix the same length because server cancellation matches prefixes.
            rid = f"moehy-e-{wall_ns}-{i:06d}"
            result = await request(session, bases[dest], models[dest], row, origin, offset, rid=rid, on_first=first)
            if pending:
                first()
            active[dest] -= 1
            return dict(result, replica=dest, **before)

        tasks = [send(i, row, offsets[i]) for i, row in enumerate(rows)]
        results = []
        with (out / "requests.jsonl").open("x") as stream:
            for task in asyncio.as_completed(tasks):
                result = await task
                results.append(result)
                print(json.dumps(result), file=stream, flush=True)
    report = summarize(results, offsets[-1])
    report.update(manifest=str(manifest), rate=rate, routing=routing, model=models[0],
                  per_replica=[sum(r["replica"] == j for r in results) for j in range(len(bases))],
                  compiles=[serving_compiles(log, mark) for log, mark in zip(logs, marks)])
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(name, json.dumps(report), flush=True)
    if report["failures"]:
        raise RuntimeError(f"Failed requests in {out}")


if __name__ == "__main__":
    directory, manifest, rate, routing, name = sys.argv[1:]
    asyncio.run(replay(Path(directory), Path(manifest), float(rate), routing, name))

