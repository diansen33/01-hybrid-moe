"""G: compare admission limits with a single shared TP8/EP8 pair, PP=1."""
import json
import re
from urllib.request import Request, urlopen

from run_qwen35_e_capacity_windows import window


def measure(root, out, cap, stage, split="score", *, rate=.63):
    tag = f"M{cap}-{stage}-"
    for i, _ in enumerate(sorted(out.glob("server*.log"))):
        port = 31080 + i
        body = json.dumps({"server_args": {"pp_max_micro_batch_size": cap}}).encode()
        req = Request(f"http://127.0.0.1:{port}/set_internal_state", body,
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as resp:
            updated = json.load(resp)
        print(tag, port, updated, flush=True)
        if not updated or not all(updated):
            raise RuntimeError("Admission change rejected")

    verdict = window(root, out, "mixed", split, rate, stage=tag)
    name = f"{tag}mixed-{split}-{rate:.3f}"
    folder = out / name
    summary = json.loads((folder / "summary.json").read_text())
    capacity = json.loads((folder / "capacity.json").read_text())
    offsets = json.loads((folder / "clock.json").read_text())["server_log_offsets"]
    replicas = []
    for i, offset in enumerate(offsets):
        with (out / f"server{i}.log").open("rb") as f:
            f.seek(offset)
            log = f.read().decode(errors="replace")
        batches = [int(b) for b in re.findall(r"E_DECODE " + re.escape(name) + r" (\d+) 4 0", log)]
        if not batches or max(batches) > cap:
            raise RuntimeError((name, i, "unexpected active batch size", batches[:10]))
        replicas.append(dict(peak=max(batches), above16=sum(b > 16 for b in batches),
                             above20=sum(b > 20 for b in batches),
                             above22=sum(b > 22 for b in batches),
                             queue_peak=max(map(int, re.findall(r"#queue-req: (\d+)", log)))))
    slo = summary["slo"]["500"]
    result = dict(cap=cap, replicas=replicas, verdict=verdict, slo=slo,
                  tokens_s=summary["tokens_s"], compiles=summary["compiles"],
                  stalls=capacity["requests_over_3s"], ttft95=summary["ttft_ms"]["p95"])
    print(name, result, flush=True)
    (folder / "admission.json").write_text(json.dumps(result, indent=2))
    return result


def run_windows(root, out):
    measure(root, out, 20, "warm")
    pairs = []
    for stage, order in (("screen", (16, 20)), ("reverse", (20, 16))):
        pair = {}
        for cap in order:
            r = measure(root, out, cap, stage)
            if r["verdict"] == "uncertain":
                r = measure(root, out, cap, stage+"clean")
            pair[cap] = r
        pairs.append(pair)
        if not any(r["above16"] for r in pair[20]["replicas"]):
            print("No exposure above 16; stop", flush=True)
            return
    for pair in pairs:
        a, b = pair[16], pair[20]
        if ("uncertain" in (a["verdict"], b["verdict"])
                or b["slo"]["requests_s"] <= a["slo"]["requests_s"]
                or b["slo"]["attainment"] < a["slo"]["attainment"]):
            print("No repeatable goodput gain; stop", flush=True)
            return
    for cap in (16, 20):
        measure(root, out, cap, "holdout", "hold")
