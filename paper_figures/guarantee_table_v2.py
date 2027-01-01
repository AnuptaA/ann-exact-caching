"""Guarantee table from the v13 headline hit-rate runs (read-only on S3 and git).

Run: RECAL_SOURCE=bucket RECAL_BUCKET=<bucket> python guarantee_table_v2.py   -> tables/guarantee_table.md
Per workload: number of runs, recall of hits (range over runs), 5,000-request windows below T out of all windows.
Windows and run statistics come from check_round.py (windows with served requests; the last window may be partial).
Only runs whose job record commit equals or descends from c034c67 are counted.
"""
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import check_round as cr
import data_v2 as data

HERE = Path(__file__).resolve().parent
GIT = HERE.parent
BUCKET = data.BUCKET
P = "runs/final/"
RUN_RE = re.compile(r"^(?P<cell>.+)_b(?P<b>[0-9.]+)_s(?P<seed>\d+)$")
OURS_RE = re.compile(r"^(?P<cell>.+)_b(?P<b>[0-9.]+)_ours$")
s3 = data.s3()

# workload -> (cell, expected budgets, seeds, headline rounds [(ops round, results folder, instance dir)])
WORKLOADS = [
    ("SPACEV Zipf 0.6", "spacev-aker-0.6", 4, 3,
     [("p94c-v6-headline-v13", "p94c-v6-headline-v13", "spacev"), ("p96-v6-newbudgets", "p96-v6-newbudgets", "spacev")]),
    ("SPACEV Zipf 0.99", "spacev-aker-0.99", 4, 3,
     [("p99zzsa-v13-headline099", "p99zzsa-v13-headline099", "spacev"),
      ("p99zzsb-v13-newbudgets099", "p99zzsb-v13-newbudgets099", "spacev")]),
    ("LAION-Prompts", "rc-diffusiondb", 4, 3, [("pb1-v6-headline", "pb1-v6-headline", "laion")]),
    ("TriviaQA Zipf 0.6", "triviaqa-ip-0.6", 4, 3, [("p9zle-headline-v13-tq", "p9zle-headline-v13-tq", "triviaqa2")]),
    ("TriviaQA Zipf 0.99", "triviaqa-ip-0.99", 4, 3, [("p9zle-headline-v13-tq", "p9zle-headline-v13-tq", "triviaqa2")]),
    ("MedRAG-Zipf", "medrag-ip-100k", 3, 3, [("p9zzm1-headline-v13", "p9zzm1-headline-v13", "medrag")]),
]
SUPPLEMENT = [
    ("SPACEV Zipf 0.6", "spacev-aker-0.6", [("p99zzs1-v6-spacev-latency", "spacev")]),
    ("SPACEV Zipf 0.99", "spacev-aker-0.99", [("p99zzs9-v6-spacev099-latency", "spacev"), ("p99zzsg-v13-latency099-newbudgets", "spacev")]),
    ("LAION-Prompts", "rc-diffusiondb", [("pa8-v6-latency", "laion")]),
    ("TriviaQA Zipf 0.6", "triviaqa-ip-0.6", [("p9zi-latency-v6-tq", "triviaqa"), ("p9zj-newbudgets-v6-tq", "triviaqa")]),
    ("TriviaQA Zipf 0.99", "triviaqa-ip-0.99", [("p9zi-latency-v6-tq", "triviaqa"), ("p9zj-newbudgets-v6-tq", "triviaqa")]),
    ("MedRAG-Zipf", "medrag-ip-100k", [("p9zza-latency-v6", "medrag")]),
]

OPS = defaultdict(set)
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="ops/rounds/"):
    for o in pg.get("Contents", []):
        parts = o["Key"].split("/")
        if len(parts) == 4 and parts[3] != "BRANCH":
            OPS[parts[2]].add(parts[3])


def ops_status(name):
    marks = OPS.get(name)
    if marks is None:
        return "not published"
    if any(m.endswith(".DONE") for m in marks):
        return "done"
    return "published, not finished"


_anc = {}


def is_v13(commit):
    if commit not in _anc:
        ok = subprocess.run(["git", "-C", GIT, "cat-file", "-t", commit], capture_output=True).returncode == 0
        _anc[commit] = ok and subprocess.run(["git", "-C", GIT, "merge-base", "--is-ancestor", "c034c67", commit]).returncode == 0
    return _anc[commit]


def run_dirs(folder, inst, regex):
    """{run name: key prefix} of finished runs (ogreedy.json present) under a results folder."""
    out = {}
    pref = f"{P}{folder}/{inst}/"
    for k in cr.list_keys(pref):
        if k.endswith("/ogreedy.json"):
            name = k[len(pref):].split("/")[0]
            if regex.match(name):
                out[name] = k.rsplit("/", 1)[0]
    return out


def stats_for(folder, inst, cell, regex):
    rows = []
    for name, d in sorted(run_dirs(folder, inst, regex).items()):
        m = regex.match(name)
        if m["cell"] != cell:
            continue
        job = data.jget(f"{d}/job.json") or {}
        commit = (job.get("git_commit") or "")[:7]
        run = data.jget(f"{d}/ogreedy.json")
        if not run or "log" not in run:
            continue
        st = cr.run_stats(run)
        rows.append(dict(name=name, b=float(m["b"]), commit=commit, v13=is_v13(commit) if commit else False, st=st))
    return rows


def summarize(rows):
    use = [r for r in rows if r["v13"]]
    if not use:
        return None
    recs = [r["st"]["rec"] for r in use]
    below = sum(len(r["st"]["below"]) for r in use)
    total = sum(r["st"]["nw"] for r in use)
    worst = min(r["st"]["worst"] for r in use)
    return dict(n=len(use), rec_min=min(recs), rec_max=max(recs), below=below, total=total, worst=worst,
                T=sorted(set(r["st"]["T"] for r in use)), skipped=[r["name"] for r in rows if not r["v13"]])


def main():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = ["# Guarantee table (v13 headline hit-rate runs)\n",
           f"Generated {now} by guarantee_table.py (read-only). Only runs whose job record commit equals or descends from "
           "c034c67 count. Recall of hits is per run (labels from the run record); windows are 5,000-request windows of each "
           "run (check_round.py: windows with served requests, the last one may be shorter), counted as below T when the "
           "window's recall of hits is under the run's target T (0.9). Windows total is summed over runs.\n",
           "PARTIAL = at least one of the workload's headline rounds is not finished (queued or running) or the run count "
           "is below the expected count (budgets x seeds).\n",
           "| workload | status | runs (found/expected) | recall of hits (min - max over runs) | windows below T | windows total | worst window | rounds |",
           "|---|---|---|---|---|---|---|---|"]
    details = []
    for label, cell, nb, ns, rounds in WORKLOADS:
        rows = []
        status = []
        for ops, folder, inst in rounds:
            st = ops_status(ops)
            status.append(f"{ops}: {st}")
            rows += stats_for(folder, inst, cell, RUN_RE)
        s = summarize(rows)
        expected = nb * ns
        partial = any(not x.endswith(": done") for x in status) or (s is None or s["n"] < expected)
        tag = "PARTIAL" if partial else "complete"
        if s is None:
            out.append(f"| {label} | {tag} | 0/{expected} | - | - | - | - | {'; '.join(status)} |")
        else:
            out.append(f"| {label} | {tag} | {s['n']}/{expected} | {s['rec_min']:.4f} - {s['rec_max']:.4f} | {s['below']} | "
                       f"{s['total']} | {s['worst']:.3f} | {'; '.join(status)} |")
        for r in rows:
            details.append((label, r))
    out.append("")
    out.append("## Runs behind each row\n")
    out.append("| workload | run | budget | commit | v13 | hit | recall of hits | windows below T / total | worst window |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for label, r in details:
        st = r["st"]
        out.append(f"| {label} | {r['name']} | {r['b']:g} | {r['commit']} | {'yes' if r['v13'] else 'NO'} | {st['hit'] * 100:.1f} | "
                   f"{st['rec']:.4f} | {len(st['below'])}/{st['nw']} | {st['worst']:.3f} |")
    out.append("")
    out.append("## Supplement: v13 timed ReCal runs (latency rounds), same statistics; not headline runs\n")
    out.append("| workload | round (status) | runs | recall of hits (min - max) | windows below T | windows total |")
    out.append("|---|---|---|---|---|---|")
    for label, cell, rounds in SUPPLEMENT:
        for ops, inst in rounds:
            rows = stats_for(ops, inst, cell, OURS_RE)
            s = summarize(rows)
            if s is None:
                out.append(f"| {label} | {ops} ({ops_status(ops)}) | 0 | - | - | - |")
            else:
                out.append(f"| {label} | {ops} ({ops_status(ops)}) | {s['n']} | {s['rec_min']:.4f} - {s['rec_max']:.4f} | "
                           f"{s['below']} | {s['total']} |")
    text = "\n".join(out) + "\n"
    text.encode("ascii")
    out = HERE / __import__("os").environ.get("FIG_OUT", "tables")
    out.mkdir(exist_ok=True)
    (out / "guarantee_table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
