"""Compare native fixed tiers and scheduling interventions near measured saturation."""
import json
from run_qwen35_e_capacity_windows import window


def measure(root, out, load, hz, arm, stage, split="score"):
    tag = f"{arm}-{stage}-"
    verdict = window(root, out, load, split, hz, stage=tag)
    name = f"{tag}{load}-{split}-{hz:.3f}"
    path = out / name
    summary = json.loads((path / "summary.json").read_text())
    clock = json.loads((path / "clock.json").read_text())
    counts = dict(short=0, full=0, yields=0, prefill_plans=0)
    for i, offset in enumerate(clock["server_log_offsets"]):
        with (out / f"server{i}.log").open("rb") as f:
            f.seek(offset)
            for raw in f:
                line = raw.decode(errors="replace")
                if f"E_DECODE {name} " in line:
                    _, steps, yielded = line.rsplit(maxsplit=2)
                    counts["short" if steps == "3" else "full"] += 1
                    counts["yields"] += int(yielded)
                if f"E_PREFILL {name} " in line:
                    counts["prefill_plans"] += 1
    (path / "decisions.json").write_text(json.dumps(counts))
    print(name, counts, flush=True)
    if not counts["short"] + counts["full"]:
        raise RuntimeError(f"No scheduler evidence for {name}")
    if arm in ("A", "P") and counts["short"] or arm == "T" and counts["full"]:
        raise RuntimeError(f"Fixed step mismatch in {name}")
    return verdict, summary["slo"]["500"]["attainment"], summary["slo"]["500"]["requests_s"]


def run_windows(root, out):
    edges = root.parent / "moehy-e-edges-1226"
    promote = []
    for load in ("chat", "mixed"):
        bracket = json.loads((edges / f"{load}-edges.json").read_text())
        hz = bracket["high"] or bracket["low"]
        if hz is None:
            print(load, "no clean pressure point", flush=True)
            continue
        print(load, hz, bracket, flush=True)
        measure(root, out, load, hz, "J", "warm")
        trials = {}
        for phase, order in (("screen", "ATSPJ"), ("reverse", "JPSTA")):
            for arm in order:
                score = measure(root, out, load, hz, arm, phase)
                if score[0] == "uncertain":
                    score = measure(root, out, load, hz, arm, phase+"clean")
                trials.setdefault(arm, []).append(score)
        clean = [a for a,v in trials.items() if all(x[0] != "uncertain" for x in v)]
        if "A" not in clean or "T" not in clean:
            print(load, "fixed reference incomplete", flush=True)
            continue
        def wins(a, b):
            return all(x[1] >= y[1] and x[2] > y[2] for x,y in zip(trials[a], trials[b]))
        winners = [a for a in "SPJ" if a in clean and wins(a,"A") and wins(a,"T")]
        if winners:
            best = max(winners, key=lambda a: sum(x[2] for x in trials[a]))
            ref = max("AT", key=lambda a: sum(x[2] for x in trials[a]))
            promote.append((load, hz, ref, best))
        print(load, "paired screen", trials, winners, flush=True)
    for load, hz, ref, best in promote:
        measure(root, out, load, hz, best, "holdwarm", "hold")
        measure(root, out, load, hz, ref, "holdout", "hold")
        measure(root, out, load, hz, best, "holdout", "hold")
