"""Short Mixed screen. Only promote a repeatable tradeoff to unseen requests."""
import json
from run_qwen35_e_joint import measure


def run_windows(root, out):
    load, rate = "mixed", .63
    def run(arm, stage, split="score"):
        v = measure(root, out, load, rate, arm, stage, split)
        path = out / f"{arm}-{stage}-{load}-{split}-{rate:.3f}"
        cap = json.loads((path / "capacity.json").read_text())
        decisions = json.loads((path / "decisions.json").read_text())
        return (*v, cap["requests_over_3s"], decisions["yields"])

    run("B", "warm")
    pairs = []
    for stage, order in (("screen", "ABY"), ("reverse", "YBA")):
        scores = {a:run(a,stage) for a in order}
        print(stage, scores, flush=True)
        pairs.append(scores)
    for s in pairs:
        a,b,y = s["A"],s["B"],s["Y"]
        if any(x[0] == "uncertain" for x in s.values()) or not b[4]:
            print("Insufficient clean or triggered comparisons", flush=True)
            return
        if b[3] >= a[3] or b[2] <= y[2] or b[1] < y[1]:
            print("No repeated intermediate benefit", flush=True)
            return
    for arm in "ABY":
        run(arm,"holdout","hold")
