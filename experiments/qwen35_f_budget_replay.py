"""Look for avoidable gaps in the previously recorded fixed-4 host timeline."""
import json
from pathlib import Path
import tarfile
from install_qwen35_f_budget import should_yield

archive = Path(__file__).resolve().parents[1]/"remote_pull_20261226/moehy-f-cost-1226/results.tar.gz"
base = "long/warmready/"
with tarfile.open(archive) as tar:
    for replica in range(2):
        rows = [json.loads(line.split(b"F_ROW ")[1]) for line in tar.extractfile(base+f"server{replica}.log")
                if b"F_ROW {" in line]
        for w in ("A-fit-mixed-score-0.630", "A-fit-chat-score-0.690", "A-test-chat-new-0.690"):
            requests = {r["rid"]:r for r in map(json.loads, tar.extractfile(base+w+"/requests.jsonl"))}
            origin = json.load(tar.extractfile(base+w+"/clock.json"))["monotonic_s"]
            last = None
            run = []
            for row in rows:
                if row["window"] != w:
                    continue
                if row["phase"] == "prefill":
                    run.append(row)
                    continue
                if last and run and set(last["rids"]).intersection(row["rids"]):
                    gap = (row["end"]-last["end"])/1e9
                    votes = []
                    for i, r in enumerate(run[1:], 2):
                        head = requests[r["rids"][0]]
                        # Offline proxies: client planned arrival and actual matched prefix.
                        if should_yield((r["ts"]-last["end"])/1e9,
                                        r["ts"]/1e9-origin-head["planned_s"],
                                        head["prompt_tokens"]-r["ctx"]):
                            votes.append(i)
                    if gap >= 3 or votes:
                        print(replica,w,last["b"],round(gap,3),[r["new"] for r in run],votes)
                last,run = row,[]
