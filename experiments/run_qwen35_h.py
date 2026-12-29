"""H1-H4. Run from the staged kit under the EP16 device lock."""
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

from run_service_probe import stop_service
from run_qwen35_g_admission import measure

KIT = Path(__file__).resolve().parent


@contextmanager
def service(root, label, copies, tp):
    out = root / label
    out.mkdir()
    devices = subprocess.check_output(["ixsmi"], text=True)
    (out / "devices.txt").write_text(devices)
    if "No running processes found" not in devices:
        raise RuntimeError(devices[-1500:])
    for i in range(copies):
        for port in (31080+i, 32080+i*100):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
    print(time.ctime(), label, "starting")
    with (out / "launch.log").open("w") as log:
        p = subprocess.Popen(["bash", KIT/"serve_h.sh", out, str(copies), str(tp)],
                             start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            for i in range(copies):
                path = out / f"server{i}.log"
                while not path.exists() or "The server is fired up and ready to roll!" not in path.read_text(errors="replace"):
                    if p.poll() is not None:
                        raise RuntimeError(f"{label} exited {p.returncode}, see {out}")
                    time.sleep(2)
                base = f"http://127.0.0.1:{31080+i}"
                if "post-warmup freeze_gc failed" in path.read_text(errors="replace"):
                    print(urlopen(base+"/freeze_gc", timeout=30).read())
                print(base, urlopen(base+"/v1/models", timeout=10).status)
            yield out
        finally:
            stop_service(p)
            print(time.ctime(), label, "stopped")


def wins(a, b):
    return (a["verdict"] != "uncertain" and b["verdict"] != "uncertain"
            and (a["verdict"] != "pass" or b["verdict"] == "pass")
            and b["slo"]["requests_s"] > a["slo"]["requests_s"]
            and b["slo"]["attainment"] >= a["slo"]["attainment"]
            and b["slo"]["tokens_s"] >= a["slo"]["tokens_s"]
            and b["ttft95"] <= a["ttft95"] and b["stalls"] <= a["stalls"])


def compare(root, out, low, high):
    pairs = []
    for stage, order in (("ab", (low, high)), ("ba", (high, low))):
        result = {cap: measure(root, out, cap, f"h{low}v{high}{stage}", "steady")
                  for cap in order}
        a, b = result[low], result[high]
        pairs.append((a, b))
        if not any(x[f"above{low}"] for x in b["replicas"]) or not wins(a, b):
            print("No clean dominant exposed pair", low, high, stage)
            break
    return pairs


def confirmed(pairs):
    return len(pairs) == 2 and all(
        wins(a, b) and any(x[f"above{a['cap']}"] for x in b["replicas"])
        for a, b in pairs)


def short(root, out, cap):
    # One endpoint, common 40 requests. Throughput screen only.
    measure(root, out, cap, "tpwarm", "short", rate=2)
    return measure(root, out, cap, "tpscore", "short", rate=2)


def run(root):
    source = Path("datasets/eval/manifests")
    (root/"mixed-steady.jsonl").write_bytes((source/"mixed-test-400.jsonl").read_bytes())
    rows = (source/"mixed-calibration.jsonl").read_bytes().splitlines()
    (root/"mixed-short.jsonl").write_bytes(b"\n".join(rows[:40])+b"\n")
    (root/"mixed-warm.jsonl").write_bytes(b"\n".join(rows[40:120])+b"\n")
    with service(root, "dual", 2, 8) as dual:
        measure(root, dual, 24, "warm", "warm", rate=.70)
        pairs = compare(root, dual, 20, 22)
        baseline = pairs[0][0]
        if confirmed(pairs) and all(
                b["verdict"] == "fail" and b["slo"]["attainment"] < .90
                and b["tokens_s"] >= a["tokens_s"]
                and all(x["peak"] == 22 and x["queue_peak"] > 0 for x in b["replicas"])
                for a, b in pairs):
            pairs = compare(root, dual, 22, 24)
        if confirmed(pairs) and all(b["verdict"] == "pass" for _, b in pairs):
            measure(root, dual, pairs[0][1]["cap"], "upper", "steady", rate=.665)
        # Reuse endpoint 0 after all dual windows have drained.
        single = dual/"tp8"
        single.mkdir()
        (single/"server0.log").symlink_to("../server0.log")
        ref = short(root, single, 20)
    time.sleep(65)
    with service(root, "tp4", 1, 4) as tp4:
        trial = short(root, tp4, 10)
    if any(ref["compiles"]) or any(trial["compiles"]):
        print("H2 uncertain: scoring compile")
        return
    ratio = 2 * trial["tokens_s"] / ref["tokens_s"]
    print("H2 projected throughput ratio", ratio)
    if (ratio <= 1 or ref["replicas"][0]["peak"] != 20
            or trial["replicas"][0]["peak"] != 10):
        print("H4 skipped: no throughput signal or missing peak exposure")
        return
    time.sleep(65)
    with service(root, "quad", 4, 4) as quad:
        measure(root, quad, 10, "warm", "warm", rate=.70)
        result = measure(root, quad, 10, "layout", "steady")
        print("H4 vs dual20", baseline["verdict"], result["verdict"],
              "dominant screen", wins(baseline, result))


def deadline(sig, frame):
    raise TimeoutError("H batch exceeded four hours")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(14400)
    run(Path(sys.argv[1]))
    print(time.ctime(), "H completed")
