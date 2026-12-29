"""Run one loopback engine and verify single-request and concurrent generation."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


def check_generation(path, mode="smoke"):
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    if mode == "invariance":
        if not runs or runs[-1]["kind"] != "summary":
            raise ValueError("Missing completed invariance summary")
        return
    if mode == "mixed":
        selected = os.environ.get("M4_MIXED_LOADS", "spaced,burst").split(",")
        count = int(os.environ.get("M4_MIXED_CONCURRENCY") or 8)
        expected = [count] * len([name for name in ("spaced", "burst") if name in selected])
    else:
        expected = {
            "baseline": [1, 4, 4, 1],
            "diagnostic": [1],
            "mtp_probe": [1, 1],
        }.get(mode, [1, 4])
    if [run["concurrency"] for run in runs] != expected:
        raise ValueError(f"Expected completed concurrency runs {expected}")
    for run in runs:
        if len(run["results"]) != (4 if mode == "baseline" else run["concurrency"]):
            raise ValueError("Missing request results")
        for result in run["results"]:
            if result["completion_tokens"] <= 0:
                raise ValueError("Missing server-reported completion tokens")
            if mode == "diagnostic":
                continue
            if not result["text"].strip():
                raise ValueError("Missing streamed content or completion token count")
        if mode != "diagnostic" and not run["output_token_s"]:
            raise ValueError("Missing output throughput")


def stop_service(service):
    try:
        os.killpg(service.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        service.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(service.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    service.wait()


def run(args):
    with socket.socket() as port_check:
        if port_check.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"Port {args.port} already has a listener")
    if args.output.exists():
        stale = args.output.with_name(
            f"{args.output.name}.stale-{time.strftime('%Y%m%d-%H%M%S')}")
        args.output.rename(stale)
        print(f"moved existing output aside -> {stale}", file=sys.stderr, flush=True)
    args.output.mkdir(parents=True)
    url = f"http://127.0.0.1:{args.port}"
    with (args.output / "server.log").open("w") as log:
        service = subprocess.Popen(args.command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if service.poll() is not None:
                    raise RuntimeError(f"Engine exited with status {service.returncode}")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(2)
            else:
                raise TimeoutError("Engine did not become healthy")
            metrics = args.output / "http.jsonl"
            with metrics.open("w") as out, (args.output / "client.log").open("w") as err:
                command = [sys.executable, str(args.client), url]
                if args.mode == "smoke":
                    command.extend(["--concurrency", "4"])
                elif args.mode == "service_eval":
                    command.extend([args.manifest, str(args.output / "evaluation"),
                                    "--rate", str(args.rate), "--warmup", args.warmup,
                                    "--server-log", str(args.output / "server.log")])
                else:
                    command.extend(["--mode", args.mode])
                client_env = os.environ.copy()
                if args.mode == "mixed" and "M4_WARMUP_MAX" in client_env:
                    client_env["M4_COMPILE_LOG"] = str(args.output / "server.log")
                subprocess.run(command, env=client_env,
                               stdout=out, stderr=err, check=True,
                               timeout=int(os.environ.get("M4_CLIENT_TIMEOUT", "14400"))
                               if args.mode == "service_eval"
                               else int(os.environ.get("M4_CLIENT_TIMEOUT", "1800"))
                               if args.mode in ("baseline", "mixed", "invariance") else 390)
            if args.mode != "service_eval" and client_env.get("M4_RID_PROBE") != "1":
                check_generation(metrics, args.mode)
        finally:
            stop_service(service)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--client", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--mode", choices=("smoke", "diagnostic", "acceptance", "baseline", "mtp_probe", "mixed", "invariance", "service_eval"),
                        default="smoke")
    parser.add_argument("--manifest")
    parser.add_argument("--warmup")
    parser.add_argument("--rate", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("Provide the engine launch command after --")
    if args.mode == "service_eval" and not all((args.manifest, args.warmup, args.rate)):
        parser.error("service_eval requires --manifest, --warmup and --rate")
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
