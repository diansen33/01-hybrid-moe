"""Fit F costs in long/warmready. Online predict() needs only the standard library."""
import json
from collections import defaultdict
from math import exp, log1p
from pathlib import Path
from statistics import mean, median
import sys


def features(b, ctx, new, wait, hist, method):
    x = [b / 16, log1p(ctx / b) / 8, new / 2048, log1p(wait) / 4, hist / 4]
    if method == "quadratic":
        x += [u*v for i, u in enumerate(x) for v in x[i:]]
    return [1.] + x


def predict(model, phase, k, b, ctx, new, wait, hist, method="linear"):
    """Return expected host action ms and total emitted tokens. Prefill uses k=0."""
    part = model[f"{phase}{k}"]
    if method == "table":
        return tuple(part["table"][str(b)][:2])
    x = features(b, ctx, new, wait, hist, method)
    cost, per_req = (sum(a*w for a,w in zip(x, weights)) for weights in part[method])
    return exp(cost), b * min(k+1, max(0., per_req))


def inputs(row):
    return [row[key] for key in ("b", "ctx", "new", "wait", "hist")]


def train(rows):
    import numpy as np
    by_b = defaultdict(list)
    for r in rows:
        by_b[r["b"]].append(r)
    part = {"table": {str(b): [median(r["ms"] for r in group),
                                mean(r["total"] for r in group), len(group)]
                      for b, group in by_b.items()}}
    y = np.array([[np.log(r["ms"]), r["total"]/r["b"]] for r in rows])
    for method in ("linear", "quadratic"):
        x = np.array([features(*inputs(r), method) for r in rows])
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0
        part[method] = np.linalg.solve(x.T@x + penalty, x.T@y).T.tolist()
    return part


def validate(model, rows):
    import numpy as np
    scores = {"rows": len(rows)}
    for method in ("table", "linear", "quadratic"):
        errors = []
        for r in rows:
            phase, k = r["phase"], r["k"]
            if method == "table" and str(r["b"]) not in model[f"{phase}{k}"]["table"]:
                continue
            cost, emitted = predict(model, phase, k, *inputs(r), method)
            errors.append([abs(cost-r["ms"]), abs(emitted-r["total"])])
        if errors:
            time, tokens = np.array(errors).T
            scores[method] = dict(n=len(errors), mae_ms=float(time.mean()),
                                  p95_abs_ms=float(np.quantile(time, .95)),
                                  mae_commits=float(tokens.mean()))
    return scores


def local_bound(model, rows):
    """Maximize ratio of sums over frozen K4 states with fixed per-B median times.

    For a known accepted chain, truncating to K3 caps emitted length at 4.
    Omits all changes to subsequent states, switching, routing and queueing.
    """
    import numpy as np
    pairs = []
    guesses = defaultdict(list)
    for r in rows:
        b = str(r["b"])
        if not all(b in model[f"decode{k}"]["table"] for k in (3, 4)):
            continue
        capped = sum(min(n, 4) for n in r["commits"])
        ms3, ms4 = (model[f"decode{k}"]["table"][b][0] for k in (3, 4))
        pairs.append([capped, r["total"], ms3, ms4])
        for method in ("table", "linear", "quadratic"):
            (t3, e3), (t4, e4) = (predict(model, "decode", k, *inputs(r), method)
                                  for k in (3, 4))
            guesses[method].append(e4*t3 >= e3*t4)
    if not pairs:
        return {"matched": 0}
    n3, n4, t3, t4 = np.array(pairs).T
    def rate(use4):
        return float(np.where(use4,n4,n3).sum() / np.where(use4,t4,t3).sum())
    speeds = {"fixed3": rate(False), "fixed4": rate(True)}
    best = max(speeds.values())
    # Dinkelbach updates: independently maximize commits minus rate * cost.
    value = best
    while True:
        actions = n4 - n3 >= value * (t4 - t3)
        optimum = rate(actions)
        if optimum <= value + 1e-12:
            break
        value = optimum
    speeds.update({name: rate(choice) for name, choice in guesses.items()})
    return dict(matched=len(pairs), rows=len(rows), oracle_gain_pct=100*(optimum/best-1),
                oracle_k4_share=float(actions.mean()),
                proxy_tokens_s={name:1000*v for name,v in dict(speeds, oracle=optimum).items()})


def main(root):
    groups = defaultdict(list)
    for i in (0, 1):
        with (root / f"server{i}.log").open("rb") as f:
            for line in f:
                if b"F_ROW {" not in line:
                    continue
                r = json.loads(line.split(b"F_ROW ",1)[1])
                name = r["window"]
                if not name or not name.startswith(("A-fit", "T-fit", "A-test", "T-test")):
                    continue
                r["ms"] = (r["end"]-r["ts"])/1e6
                r["total"] = sum(r["commits"])
                groups[name, i].append(r)
    training = defaultdict(list)
    test = defaultdict(list)
    report = {"excluded": [], "timing": {}, "validation": {}, "local_oracle": {},
              "scope": "Host action log-time prediction; local oracle on frozen K4 decode states, "
                       "K3 capped at 4, measured per-B fit medians, no switching or feedback. "
                       "Not an end-to-end SLO bound."}
    for (name, i), rows in groups.items():
        if json.loads((root / name / "capacity.json").read_text())["verdict"] == "uncertain":
            if name not in report["excluded"]:
                report["excluded"].append(name)
            continue
        adjacent = [(y["ts"]-x["ts"])/1e6 for x,y in zip(rows,rows[1:])
                    if x["phase"] == y["phase"] == "decode" and set(x["rids"]).intersection(y["rids"])]
        report["timing"][f"{name}/{i}"] = dict(adjacent_decode=len(adjacent),
            cycle_median_ms=median(adjacent) if adjacent else None,
            prefill_ms=sum(r["ms"] for r in rows if r["phase"] == "prefill"))
        for r in rows:
            key = r["phase"] + str(r["k"])
            if "-fit" in name:
                training[key].append(r)
            else:
                test[name,key].append(r)
    model = {key: train(training[key]) for key in ("decode3", "decode4", "prefill0")}
    for (name,key), rows in test.items():
        report["validation"][name+"/"+key] = validate(model,rows)
        if key == "decode4":
            report["local_oracle"][name] = local_bound(model,rows)
    (root/"f-model.json").write_text(json.dumps(model, indent=2, allow_nan=False))
    (root/"f-eval.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report["local_oracle"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
