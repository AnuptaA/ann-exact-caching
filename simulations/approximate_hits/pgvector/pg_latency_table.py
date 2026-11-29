#!/usr/bin/env python3
"""pgvector-alone latency per search, every workload x deployment (11-29): results/<root>/<w>/backend_s50.json from pg_latency.py.
  aker  timing_pg       16 GB container, shared_buffers 128 kB (the Aker paper)
  pg25  timing_pg_pg25  16 GB container, shared_buffers 4 GB (pgvector's README: 25% of memory)
  host  timing_pg_host  no memory limit, shared_buffers 92 GB, index prewarmed, table read into the OS cache
-> results/latest/pg_latency.md (and printed)

  python3 simulations/approximate_hits/pgvector/pg_latency_table.py
"""
import json
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
DEPS = [("aker", "timing_pg"), ("pg25", "timing_pg_pg25"), ("host", "timing_pg_host")]
WS = ["spacev-aker-0.99", "spacev-aker-0.6", "triviaqa-ip-0.99", "triviaqa-ip-0.6", "rc-diffusiondb", "medrag-ip-100k"]


def main():
    lines = ["| workload | ef_search | " + " | ".join(f"{d}: mean / p50 / p99 ms (n)" for d, _ in DEPS) + " |", "|---|---|---|---|---|"]
    notes = []
    for w in WS:
        cells, ef = [], "-"
        for d, root in DEPS:
            f = RES / root / w / "backend_s50.json"
            if not f.exists():
                cells.append("-")
                continue
            r = json.loads(f.read_text())
            x = r["limit10"]
            ef = r.get("ef_search", ef)
            cells.append(f"{x['mean_ms']:,.1f} / {x['p50_ms']:,.1f} / {x['p99_ms']:,.1f} ({r['n']})")
            io = x.get("io") or {}
            share = io.get("container_share")
            if io.get("device_gb", 0) > 0.05 and share is not None and share < 0.9:
                notes.append(f"{d} {w}: the container issued only {100 * share:.0f}% of the disk's reads while timing")
            if x.get("first_half_mean_ms") and abs(x["second_half_mean_ms"] / x["first_half_mean_ms"] - 1) > 0.1:
                notes.append(f"{d} {w}: halves of the timed sample differ by more than 10% ({x['first_half_mean_ms']:,.0f} vs "
                             f"{x['second_half_mean_ms']:,.0f} ms)")
        lines.append(f"| {w} | {ef} | " + " | ".join(cells) + " |")
    txt = "pgvector alone, one search at a time (LIMIT 10 at the tuned hnsw.ef_search), other jobs paused while timing.\n\n" + \
          "\n".join(lines) + "\n" + ("\n" + "\n".join(f"- {n}" for n in notes) + "\n" if notes else "")
    (RES / "latest").mkdir(exist_ok=True)
    (RES / "latest" / "pg_latency.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
