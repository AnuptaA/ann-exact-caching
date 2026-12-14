"""Publish a round to s3://recal-eval-aa/ops/rounds/<round>/ (BRANCH and the four dataset scripts) from the laptop.

  python scripts/rounds/publish.py <round> [--when-ready]

--when-ready waits (checking every 15 minutes) until ops/status/recal-<dataset>.READY exists for all four datasets. Refuses to
overwrite a round that is already published."""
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


def ready(s3):
    return {d: exists(s3, f"ops/status/recal-{d}.READY") for d in DATASETS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("--when-ready", action="store_true")
    ap.add_argument("--interval", type=int, default=900)
    args = ap.parse_args()
    s3 = boto3.client("s3")
    while args.when_ready:
        state = ready(s3)
        print(time.strftime("%H:%M:%S"), {d: int(v) for d, v in state.items()}, flush=True)
        if all(state.values()):
            break
        time.sleep(args.interval)
    prefix = f"ops/rounds/{args.round}/"
    if exists(s3, prefix):
        sys.exit(f"{prefix} is already published")
    src = HERE / args.round
    for name in ["BRANCH"] + [f"{d}.sh" for d in DATASETS]:
        s3.upload_file(str(src / name), BUCKET, prefix + name)
    print(f"published {args.round} at {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
