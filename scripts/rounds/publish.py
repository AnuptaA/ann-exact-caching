"""Publish a round to s3://recal-eval-aa/ops/rounds/<round>/ (BRANCH and the four dataset scripts) from the laptop.

  python scripts/rounds/publish.py <round> [--when-ready]

--when-ready waits (checking every 15 minutes) until ops/status/recal-<dataset>.READY exists for all four datasets
(--wait-layout: and .layout; --no-publish: then exit without publishing). Refuses to
overwrite a round that is already published.

--per-dataset [--watch] [--datasets ...] publishes the script of each listed dataset whose .READY and .layout
exist. BRANCH is written once; a script already in S3 is never overwritten. --watch keeps polling until
every listed dataset is published."""
import argparse
import sys
import time
from pathlib import Path

import boto3

BUCKET = "recal-eval-aa"
DATASETS = ("spacev", "triviaqa", "laion", "medrag")
HERE = Path(__file__).parent


def exists(s3, key):
    return s3.list_objects_v2(Bucket=BUCKET, Prefix=key, MaxKeys=1).get("KeyCount", 0) > 0


def ready(s3, need_layout, names=DATASETS):
    keys = ["READY"] + (["layout"] if need_layout else [])
    return {d: all(exists(s3, f"ops/status/recal-{d}.{k}") for k in keys) for d in names}


def publish_ready(s3, round_name, datasets):
    prefix = f"ops/rounds/{round_name}/"
    src = HERE / round_name
    state = ready(s3, True, tuple(datasets))
    published = []
    for d in datasets:
        key = f"{prefix}{d}.sh"
        if not state[d] or exists(s3, key):
            continue
        if not exists(s3, prefix + "BRANCH"):
            s3.upload_file(str(src / "BRANCH"), BUCKET, prefix + "BRANCH")
        s3.upload_file(str(src / f"{d}.sh"), BUCKET, key)
        published.append(d)
    return published


def per_dataset(args):
    s3 = boto3.client("s3")
    todo = list(args.datasets)
    while True:
        for d in publish_ready(s3, args.round, todo):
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
    ap.add_argument("--per-dataset", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    args = ap.parse_args()
    if args.per_dataset:
        per_dataset(args)
        return
    s3 = boto3.client("s3")
    while args.when_ready:
        state = ready(s3, args.wait_layout)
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
    for name in ["BRANCH"] + [f"{d}.sh" for d in DATASETS]:
        s3.upload_file(str(src / name), BUCKET, prefix + name)
    print(f"published {args.round} at {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
