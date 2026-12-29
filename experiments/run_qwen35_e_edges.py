"""Bracket the SLO crossing and independently repeat the two edges."""
import json
from run_qwen35_e_capacity_windows import window


def run_windows(root, out):
    for load, anchor, start in (("chat", .60, .78), ("mixed", .44, .56)):
        def measure(stage, hz):
            result = window(root, out, load, "score", hz, stage=stage+"-")
            if result == "uncertain":
                result = window(root, out, load, "score", hz, stage=stage+"-clean-")
            return result

        window(root, out, load, "score", start, stage="warm-")
        lo = hi = None
        rate = start
        for i in range(6):
            verdict = measure(f"step{i}", rate)
            if verdict == "uncertain":
                break
            if verdict == "pass":
                lo = rate
            else:
                hi = rate
            if lo and hi:
                if hi <= lo * 1.10:
                    break
                rate = round((lo + hi) / 2, 3)
            elif lo:
                rate = round(lo * 1.25, 3)
            else:
                rate = anchor if i == 0 else round(hi * .8, 3)
        result = dict(low=lo, high=hi)
        if lo and hi:
            result["repeat_high"] = measure("repeat", hi)
            result["repeat_low"] = measure("repeat", lo)
        (root / f"{load}-edges.json").write_text(json.dumps(result))
        print(load, result, flush=True)
