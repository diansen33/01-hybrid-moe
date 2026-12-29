"""Bracket Mixed capacity with twenty admission slots per replica."""
import json

from run_qwen35_g_admission import measure


def run_windows(root, out):
    lower = .63
    upper = None
    rate = .70
    trials = []
    measure(root, out, 20, "warm", rate=rate)
    for index in range(5):
        verdicts = []
        for split in ("score", "hold"):
            label = f"edge{index}"
            result = measure(root, out, 20, label, split, rate=rate)
            if result["verdict"] == "uncertain":
                result = measure(root, out, 20, label + "clean", split, rate=rate)
            verdicts.append(result["verdict"])
            if result["verdict"] == "uncertain":
                break
        trials.append(dict(rate=rate, verdicts=verdicts))
        if verdicts == ["pass", "pass"]:
            lower = rate
        elif verdicts == ["fail", "fail"]:
            upper = rate
        else:
            break
        if upper is not None:
            if upper <= lower * 1.10:
                break
            rate = round((lower + upper) / 2, 3)
        else:
            rate = round(lower * 1.15, 3)
    report = dict(confirmed_pass=lower, confirmed_fail=upper, trials=trials)
    (root / "mixed-edges.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
