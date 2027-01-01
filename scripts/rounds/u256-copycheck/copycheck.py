"""Compare an instance's result files with S3 (name, size, md5 where the S3 etag has one) and upload what S3 lacks.

usage: copycheck.py <machine>
Never overwrites: a key that exists is only reported when size or checksum differ. Files with 'tripclick' in their path are
listed, not uploaded. Folders outside the results area (partial or saved runs) are listed only."""
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path(os.environ.get("RECAL_RUNS", "/data/runs/final"))
BUCKET = os.environ["RECAL_BUCKET"]
MD5_LIMIT = 256 * 1024 * 1024
DRY = os.environ.get("RECAL_COPYCHECK_DRY") == "1"
LABEL_FALLBACK = {"spacev": "spacev-on-spacev", "triviaqa": "triviaqa", "laion": "laion", "medrag": "medrag",
                  "triviaqa2": "triviaqa2", "triviaqa3": "triviaqa3"}


def aws(*args: str) -> str:
    done = subprocess.run(["aws", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"aws {args[0]} {args[1]} failed: {done.stderr[-300:]}")
    return done.stdout


def s3_listing(rnd: str) -> list[tuple[str, int, str]]:
    out = aws("s3api", "list-objects-v2", "--bucket", BUCKET, "--prefix", f"runs/final/{rnd}/",
              "--query", "Contents[].[Key,Size,ETag]", "--output", "text")
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            rows.append((parts[0], int(parts[1]), parts[2].strip('"')))
    return rows


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_files(rnd_dir: Path):
    for dp, _, names in os.walk(rnd_dir, followlinks=True):
        for n in names:
            p = Path(dp) / n
            if p.is_file():
                yield p


def other_folders(machine: str) -> list[dict]:
    """Top-level folders next to the results area, and saved/partial folders under /data, listed only."""
    found = []
    roots = [RUNS.parent] + [p for p in Path("/data").glob("*") if p.is_dir() and any(k in p.name.lower() for k in ("partial", "saved", "stash"))]
    for root in roots:
        for d in sorted(root.glob("*")) if root == RUNS.parent else [root]:
            if not d.is_dir() or d.resolve() == RUNS.resolve():
                continue
            files = [p for p in local_files(d)]
            found.append(dict(folder=str(d), files=len(files), bytes=sum(p.stat().st_size for p in files),
                              tripclick=sum(1 for p in files if "tripclick" in str(p).lower())))
    return found


def main(machine: str) -> int:
    rows, copied, missing, mismatch, skipped = [], 0, 0, 0, []
    counts = Counter()
    for rnd_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        rnd = rnd_dir.name
        remote = s3_listing(rnd)
        labels = Counter(k.split("/")[3] for k, _, _ in remote if len(k.split("/")) > 4)
        by_rest = defaultdict(list)
        for key, size, etag in remote:
            parts = key.split("/")
            if len(parts) > 4:
                by_rest["/".join(parts[4:])].append((key, size, etag))
        label = labels.most_common(1)[0][0] if labels else LABEL_FALLBACK[machine]
        for p in local_files(rnd_dir):
            rel = p.relative_to(rnd_dir).as_posix()
            ds, _, rest = rel.partition("/")
            size = p.stat().st_size
            counts["instance"] += 1
            if "tripclick" in str(p).lower():
                skipped.append(str(p))
                rows.append((rnd, rel, size, "", "TRIPCLICK_NOT_UPLOADED"))
                continue
            hits = by_rest.get(rest, [])
            sumtxt = md5_of(p) if size <= MD5_LIMIT else ""
            if hits:
                counts["s3"] += 1
                key, ssize, etag = next((h for h in hits if h[1] == size), hits[0])
                if ssize != size:
                    status = f"SIZE_DIFFERS s3={ssize}"
                    mismatch += 1
                elif sumtxt and "-" not in etag and etag != sumtxt:
                    status = "MD5_DIFFERS"
                    mismatch += 1
                else:
                    status = "same" if sumtxt and "-" not in etag else "same_size_only"
                rows.append((rnd, rel, size, sumtxt, status))
                continue
            missing += 1
            key = f"runs/final/{rnd}/{label}/{rest}"
            if not DRY:
                aws("s3", "cp", str(p), f"s3://{BUCKET}/{key}", "--only-show-errors")
            copied += 1
            rows.append((rnd, rel, size, sumtxt, "UPLOADED"))
    folders = other_folders(machine)
    summary = dict(machine=machine, instance_files=counts["instance"], found_in_s3=counts["s3"], missing_uploaded=copied,
                   mismatches=mismatch, tripclick_skipped=len(skipped), other_folders=folders)
    out = Path(f"/tmp/copycheck-{machine}.tsv")
    out.write_text("".join("\t".join(str(c) for c in r) + "\n" for r in rows))
    (Path("/tmp") / f"copycheck-{machine}.json").write_text(json.dumps(summary, indent=1))
    for name in () if DRY else (out.name, f"copycheck-{machine}.json"):
        aws("s3", "cp", f"/tmp/{name}", f"s3://{BUCKET}/ops/status/copycheck/{name}", "--only-show-errors")
    print(f"COPY CHECK {machine}: {json.dumps({k: v for k, v in summary.items() if k != 'other_folders'})}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
