import json
from run_qwen35_e_capacity_windows import window


def run_windows(root, out):
    for load, hz in (("chat", .69), ("mixed", .63)):
        for stage, split, arms in (("warm", "score", "J"), ("fit", "score", "AT"),
                                   ("test", "new", "TA")):
            for arm in arms:
                tag = f"{arm}-{stage}-"
                verdict = window(root, out, load, split, hz, stage=tag)
                if verdict == "uncertain" and stage != "warm":
                    tag = f"{arm}-{stage}clean-"
                    window(root, out, load, split, hz, stage=tag)
                name = f"{tag}{load}-{split}-{hz:.3f}"
                clock = json.loads((out / name / "clock.json").read_text())
                for i, mark in enumerate(clock["server_log_offsets"]):
                    with (out / f"server{i}.log").open("rb") as f:
                        f.seek(mark)
                        rows = [json.loads(s.split(b"F_ROW ",1)[1]) for s in f if b"F_ROW {" in s]
                    dec = [r for r in rows if r["phase"] == "decode" and r["window"] == name]
                    ks = {r["k"] for r in dec}
                    print(name, i, len(rows), len(dec), ks, flush=True)
                    if not dec or (arm != "J" and ks != {4 if arm == "A" else 3}):
                        raise RuntimeError("Missing or mismatched decode evidence")
