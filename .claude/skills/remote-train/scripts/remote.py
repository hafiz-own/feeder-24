"""Smoke-test a script locally, run it as a private Kaggle GPU job, show progress, fetch results.

uv run python .claude/skills/remote-train/scripts/remote.py src/train.py --name baseline-v1 \
    [--competition SLUG] [--dataset OWNER/SLUG] [--no-gpu] [--timeout SECONDS] [--attach]
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

START = time.monotonic()
POLL_SECONDS = 20


def say(message):
    elapsed = int(time.monotonic() - START)
    print(f"[remote {elapsed // 60:02d}:{elapsed % 60:02d}] {message}", flush=True)


def kaggle(*args):
    done = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=300, check=False)
    return done.returncode, (done.stdout + done.stderr).strip()


def owner():
    code, text = kaggle("config", "view")
    found = re.search(r"username:\s*(\S+)", text)
    if code or not found or found[1] == "None":
        sys.exit(f"not logged in to Kaggle, run: uv run kaggle auth login\n{text}")
    return found[1]


def metadata(user, name, gpu, competitions, datasets):
    return {"id": f"{user}/{name}", "title": name, "code_file": "train.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "competition_sources": competitions, "dataset_sources": datasets,
            "kernel_sources": [], "model_sources": []}


def log_text(raw):
    """Kaggle logs may be a JSON list of {data: ...} records; fall back to plain text."""
    try:
        return "".join(record["data"] for record in json.loads(raw))
    except (ValueError, TypeError, KeyError):
        return raw


def tail(raw, lines):
    return "\n".join([x for x in log_text(raw).splitlines() if x.strip()][-lines:])


def state(status_output):
    found = re.search(r'status\s+"(?:\w+\.)?(\w+)"', status_output)
    return found[1].lower() if found else None


def wait(kernel, limit):
    failures, shown = 0, ""
    while time.monotonic() - START < limit:
        code, text = kaggle("kernels", "status", kernel)
        now = state(text)
        if code or now is None:
            failures += 1
            say(f"could not read status ({failures}/5): {text[-300:]}")
            if failures >= 5:
                sys.exit("giving up; rerun with --attach to reconnect")
        else:
            failures = 0
            code, raw = kaggle("kernels", "logs", kernel)
            latest = tail(raw, 1)[:200] if not code else ""
            say(f"{now}" + (f" | {latest}" if latest and latest != shown else ""))
            shown = latest or shown
            if now in {"complete", "error", "cancelacknowledged", "cancelrequested"}:
                return now, text
        time.sleep(POLL_SECONDS)
    sys.exit("still not finished; rerun with --attach to keep waiting")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", type=Path)
    parser.add_argument("--name", required=True, help="Kaggle notebook name: 5-50 of a-z, 0-9, hyphen")
    parser.add_argument("--competition", action="append", default=[])
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600, help="max run time on Kaggle, seconds")
    parser.add_argument("--attach", action="store_true", help="do not push; follow the latest run of --name")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,49}", args.name):
        parser.error("--name must be 5-50 characters of a-z, 0-9 and hyphen")
    if not args.script.is_file():
        parser.error(f"not found: {args.script}")
    if not shutil.which("kaggle"):
        sys.exit("kaggle not found: start this with `uv run`")
    kernel = f"{owner()}/{args.name}"
    folder = Path("outputs/kaggle") / args.name

    if not args.attach:
        say("local smoke test")
        if subprocess.run([sys.executable, str(args.script), "--smoke"], check=False).returncode:
            sys.exit("smoke test failed, nothing was sent to Kaggle")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.script, folder / "train.py")
        meta = metadata(kernel.split("/")[0], args.name, not args.no_gpu, args.competition, args.dataset)
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        say(f"sending to Kaggle as private job {kernel}")
        options = ["kernels", "push", "-p", str(folder), "--timeout", str(args.timeout)]
        # no --accelerator flag: the GPU is requested by enable_gpu in the metadata (the flag left a job queued)
        code, text = kaggle(*options)
        print(text)
        if code or "successfully pushed" not in text.lower():
            sys.exit("push failed")
        if "not valid" in text.lower():
            sys.exit("Kaggle rejected a data source (check the slug and accept the competition rules)")
        time.sleep(POLL_SECONDS)

    result, status_text = wait(kernel, args.timeout + 1800)
    runs = Path("outputs/runs") / f"{args.name}-{datetime.now():%m%d-%H%M%S}"
    say(f"downloading results to {runs.resolve()}")
    code, text = kaggle("kernels", "output", kernel, "-p", str(runs), "-o", "-q")
    if code:
        say(f"download failed: {text[-500:]}")
    if result != "complete":
        raw = kaggle("kernels", "logs", kernel)[1]
        sys.exit(f"RUN {result.upper()}\n{status_text}\n--- last log lines ---\n{tail(raw, 40)}")
    metrics = runs / "metrics.json"
    if not metrics.is_file():
        sys.exit("run finished but wrote no metrics.json")
    say("RUN COMPLETE")
    print(metrics.read_text())


if __name__ == "__main__":
    main()
