"""Paired routing screen for one warmed dual-replica service."""
import json
from run_qwen35_e_capacity_windows import window

ARMS = {"A": "least", "B": "first", "C": "prefill", "D": "joint"}


def run_windows(root, out):
    finalists = {}
    def measure(load, hz, stage, arm, split="score"):
        tag = f"{stage}-{arm}-"
        verdict = window(root, out, load, split, hz, ARMS[arm], tag)
        path = out / f"{tag}{load}-{split}-{hz:.3f}"
        slo = json.loads((path / "summary.json").read_text())["slo"]["500"]
        changed = sum(r["least_dest"] != r["replica"] for r in
                      map(json.loads, (path / "requests.jsonl").open()))
        print(path.name, "choices differing from least", changed, flush=True)
        return verdict, slo["attainment"], slo["requests_s"]

    for load, rate, upper in (("chat", .60, .66), ("mixed", .44, .48)):
        measure(load, rate, "warm", "A")
        screen = {a: measure(load, rate, "screen", a) for a in ARMS}
        clean = [a for a in "BCD" if screen[a][0] != "uncertain"]
        if not clean:
            print(load, "no clean candidate", flush=True)
            continue
        best = max(clean, key=lambda a: screen[a][1:])
        trial = measure(load, rate, "reverse", best)
        base = measure(load, rate, "reverse", "A")
        pairs = [(screen[best], screen["A"]), (trial, base)]
        if any(x[0] == "uncertain" for pair in pairs for x in pair):
            print(load, "incomplete comparison", flush=True)
            continue
        if sum(x[1] - y[1] for x,y in pairs) <= 0 or sum(x[2] - y[2] for x,y in pairs) <= 0:
            print(load, "no aggregate gain", flush=True)
            continue
        finalists[load] = (best, rate, upper, pairs)

    for load, (best, rate, upper, pairs) in finalists.items():
        base = measure(load, rate, "confirm", "A")
        trial = measure(load, rate, "confirm", best)
        pairs.append((trial, base))
        if ("uncertain" in (base[0], trial[0]) or
                sum(x[1] > y[1] and x[2] > y[2] for x,y in pairs) < 2):
            print(load, "gain not replicated", flush=True)
            continue
        measure(load, rate, "holdwarm", "A", "hold")
        valid = measure(load, rate, "holdout", best, "hold")
        ref = measure(load, rate, "holdout", "A", "hold")
        if valid[0] == "pass" and ref[0] != "uncertain" and valid[1:] > ref[1:] and valid[2] >= ref[2]:
            measure(load, upper, "upper", "A", "hold")
            measure(load, upper, "upper", best, "hold")
