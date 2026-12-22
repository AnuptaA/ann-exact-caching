"""Publish a round to s3://$RECAL_BUCKET/ops/rounds/<round>/ (BRANCH and the four dataset scripts) from the laptop.

  python scripts/rounds/publish.py <round> [--when-ready]

--when-ready waits (checking every 15 minutes) until ops/status/recal-<dataset>.READY exists for all four datasets
(--wait-layout: and .layout; --no-publish: then exit without publishing). Refuses to
overwrite a round that is already published.

--per-dataset [--watch] [--datasets ...] publishes the script of each listed dataset whose .READY and .layout
exist. BRANCH is written once; a script already in S3 is never overwritten. --watch keeps polling until
every listed dataset is published.

Every script is pinned to a commit: --pin SHA (default: origin/recal, which must equal the local HEAD of the worktree).
The uploaded script starts by checking out that commit detached and exits if it cannot, and restores branch recal on exit.
BRANCH stays the branch name because the waiter's handling of a SHA there is not known."""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import boto3

BUCKET = os.environ.get("RECAL_BUCKET") or sys.exit("set RECAL_BUCKET to the results bucket name")
DATASETS = ("spacev", "triviaqa", "laion", "medrag")
INSTANCES = DATASETS + ("triviaqa2",)
TRIVIAQA2_ENV = "export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1\n"
HERE = Path(__file__).parent
REPO = HERE.parent.parent


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def resolve_pin(pin=None):
    """Full SHA to pin; it must be pushed to origin."""
    subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin"], check=True)
    if pin is None:
        pin = git("rev-parse", "origin/recal")
        if git("rev-parse", "HEAD") != pin:
            sys.exit("worktree HEAD is not origin/recal; pass --pin SHA")
    pin = git("rev-parse", pin)
    if not git("branch", "-r", "--contains", pin):
        sys.exit(f"{pin} is not on origin")
    return pin


def pinned_script(text, pin):
    """Insert the checkout of the pinned commit after the shebang line."""
    head = (
        f'PIN={pin}\n'
        'cd "${RECAL_REPO:-/data/thesis}" || exit 1\n'
        'git fetch -q origin && git checkout -q -f --detach "$PIN" && [ "$(git rev-parse HEAD)" = "$PIN" ] '
        '|| { echo "cannot pin $PIN"; exit 1; }\n'
        "trap 'cd \"${RECAL_REPO:-/data/thesis}\" && git checkout -q -f recal || true' EXIT\n"
    )
    first, _, rest = text.partition("\n")
    # exec would drop the EXIT trap, so the command runs as a child instead
    rest = re.sub(r"^exec ", "", rest, flags=re.M)
    return f"{first}\n{head}{rest}"


def exists(s3, key):
    return s3.list_objects_v2(Bucket=BUCKET, Prefix=key, MaxKeys=1).get("KeyCount", 0) > 0


def latest_round(s3, dataset):
    """Highest-sorting published round of the final p-series that has a script for the dataset, or None (older series already ran)."""
    names, token = set(), None
    while True:
        kw = {"ContinuationToken": token} if token else {}
        resp = s3.list_objects_v2(Bucket=BUCKET, Prefix="ops/rounds/", MaxKeys=1000, **kw)
        for obj in resp.get("Contents", []):
            parts = obj["Key"].split("/")
            if len(parts) == 4 and parts[3] == f"{dataset}.sh" and parts[2].startswith("p"):
                names.add(parts[2])
        token = resp.get("NextContinuationToken")
        if not token:
            return max(names) if names else None


def check_order(s3, round_name, datasets):
    """The waiter only moves forward: a round that sorts below an instance's latest round would be skipped."""
    for d in datasets:
        latest = latest_round(s3, d)
        if latest is not None and round_name < latest:
            sys.exit(f"{round_name} sorts before {latest}, already published for {d}: the waiter would skip it; rename the round")


def ready(s3, need_layout, names=INSTANCES):
    keys = ["READY"] + (["layout"] if need_layout else [])
    return {d: all(exists(s3, f"ops/status/recal-{d}.{k}") for k in keys) for d in names}


def instance_script(src, instance, steps=None):
    """The round's script of the instance. triviaqa2 runs the triviaqa script with its own result folder in S3 and its own latency
    measurements; steps (untimed or timed) limits the post steps it runs."""
    own = src / f"{instance}.sh"
    if own.exists():
        return own.read_text()
    if instance != "triviaqa2":
        raise SystemExit(f"{own} is missing")
    env = TRIVIAQA2_ENV + (f"export RECAL_STEPS={steps}\n" if steps else "")
    first, _, rest = (src / "triviaqa.sh").read_text().partition("\n")
    return f"{first}\n{env}{rest}"


def publish_ready(s3, round_name, datasets, pin, steps=None):
    prefix = f"ops/rounds/{round_name}/"
    src = HERE / round_name
    check_order(s3, round_name, datasets)
    state = ready(s3, True, tuple(datasets))
    published = []
    for d in datasets:
        key = f"{prefix}{d}.sh"
        if not state[d] or exists(s3, key):
            continue
        if not exists(s3, prefix + "BRANCH"):
            s3.upload_file(str(src / "BRANCH"), BUCKET, prefix + "BRANCH")
        s3.put_object(Bucket=BUCKET, Key=key, Body=pinned_script(instance_script(src, d, steps), pin).encode())
        published.append(d)
    return published


def per_dataset(args):
    s3 = boto3.client("s3")
    todo = list(args.datasets)
    pin = resolve_pin(args.pin)
    print(f"pinned to {pin}", flush=True)
    while True:
        for d in publish_ready(s3, args.round, todo, pin, args.steps):
            print(f"{time.strftime('%H:%M:%S')} published {args.round}/{d}.sh", flush=True)
        todo = [d for d in todo if not exists(s3, f"ops/rounds/{args.round}/{d}.sh")]
        if not todo or not args.watch:
            return
        time.sleep(args.interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("--when-ready", action="store_true")
    ap.add_argument("--interval", type=int, default=900)
    ap.add_argument("--wait-layout", action="store_true", help="also wait for ops/status/recal-<dataset>.layout")
    ap.add_argument("--no-publish", action="store_true", help="only wait, then exit")
    ap.add_argument("--pin", help="commit SHA to run the round at (default: origin/recal)")
    ap.add_argument("--per-dataset", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=INSTANCES)
    ap.add_argument("--steps", choices=("untimed", "timed"), help="post steps triviaqa2 runs (RECAL_STEPS)")
    args = ap.parse_args()
    if args.per_dataset:
        per_dataset(args)
        return
    s3 = boto3.client("s3")
    while args.when_ready:
        state = ready(s3, args.wait_layout, DATASETS)
        print(time.strftime("%H:%M:%S"), {d: int(v) for d, v in state.items()}, flush=True)
        if all(state.values()):
            break
        time.sleep(args.interval)
    if args.no_publish:
        print("ready", flush=True)
        return
    prefix = f"ops/rounds/{args.round}/"
    if exists(s3, prefix):
        sys.exit(f"{prefix} is already published")
    src = HERE / args.round
    check_order(s3, args.round, DATASETS)
    pin = resolve_pin(args.pin)
    s3.upload_file(str(src / "BRANCH"), BUCKET, prefix + "BRANCH")
    for d in DATASETS:
        body = pinned_script((src / f"{d}.sh").read_text(), pin).encode()
        s3.put_object(Bucket=BUCKET, Key=prefix + f"{d}.sh", Body=body)
    print(f"published {args.round} at {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
