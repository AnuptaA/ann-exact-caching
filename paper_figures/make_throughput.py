"""Write data/throughput_replays.json: replay throughput (q/s) of the cells that the eval-system figure takes from the
throughput replay rounds.

  RECAL_SOURCE=bucket RECAL_BUCKET=<bucket> python make_throughput.py
"""
import json
from pathlib import Path

import data_v2 as D

ARMS = {"ours": "recal", "aker": "aker", "proximity": "prox", "qvcache": "qvcache", "node": "node"}
SUMMARY = [
    ("medrag-ip-100k", 0.0003, "u170-throughput-replay003-medrag", "medrag"),
    ("rc-diffusiondb", 0.03, "u169-throughput-replay3-laion", "laion"),
    ("rc-diffusiondb", 0.003, "u170-throughput-replay03-laion", "laion"),
    ("spacev-aker-0.6", 0.03, "u169-throughput-replay3-spacev", "spacev"),
    ("spacev-aker-0.6", 0.003, "u170-throughput-replay03-spacev", "spacev"),
    ("spacev-aker-0.99", 0.03, "u183-throughput-row099-3pct-5k-spacev", "spacev"),
    ("spacev-aker-0.99", 0.003, "u184-throughput-row099-03pct-5k-spacev", "spacev"),
    ("triviaqa-ip-0.99", 0.03, "u169-throughput-replay3-triviaqa", "triviaqa"),
    ("triviaqa-ip-0.99", 0.003, "u170-throughput-replay03-triviaqa", "triviaqa"),
    ("triviaqa-ip-0.6", 0.03, "u169-throughput-replay3-triviaqa2", "triviaqa2"),
    ("triviaqa-ip-0.6", 0.003, "u179-throughput-replay03-tq06-medrag", "triviaqa-medrag"),
]
REPLAY = [
    ("triviaqa-ip-0.6", 0.1, "u221-v14-timed-triviaqa-b2", "triviaqa", "ours"),
    ("triviaqa-ip-0.99", 0.01, D.U223, "triviaqa", "ours"),
    ("triviaqa-ip-0.99", 0.1, D.U223, "triviaqa", "ours"),
    ("spacev-aker-0.6", 0.1, D.U203, "spacev", "ours"),
    ("spacev-aker-0.99", 0.1, D.U203, "spacev", "ours"),
    ("rc-diffusiondb", 0.01, D.U213, "laion", "ours"),
    ("rc-diffusiondb", 0.1, D.U213, "laion", "ours"),
    ("triviaqa-ip-0.6", 0.01, D.U219B, "triviaqa", "ours"),
    ("medrag-ip-100k", 0.003, D.U209, "medrag", "ours"),
]
RECAL_OVERRIDE = [
    ("triviaqa-ip-0.6", 0.03, "u228c-v14-replay-ours-triviaqa2-b1", "triviaqa2"),
    ("spacev-aker-0.99", 0.03, "u202a-v14-anchor-replay-spacev", "spacev"),
    ("rc-diffusiondb", 0.03, "u215-v14-replay-laion", "laion"),
    ("triviaqa-ip-0.99", 0.03, "u233-v14-replay-triviaqa2-b2", "triviaqa2"),
    ("triviaqa-ip-0.99", 0.003, "u233-v14-replay-triviaqa2-b2", "triviaqa2"),
]


def main():
    out = {}
    for cell, b, rnd, inst in SUMMARY:
        key = f"{D.P}{rnd}/{inst}/{cell}_b{b:g}_summary/summary.json"
        d = D.jget(key)
        out[f"{cell}|{b:g}"] = dict(source=rnd, alone_qps=d["alone_qps"],
                                    qps={ARMS[a.split("@")[0]]: round(v["qps"], 3) for a, v in d["arms"].items()})
    for cell, b, rnd, inst in RECAL_OVERRIDE:
        d = D.jget(f"{D.P}{rnd}/{inst}/{cell}_b{b:g}_summary/summary.json")
        row = out[f"{cell}|{b:g}"]
        row["qps"]["recal"] = round(d["arms"][f"ours@{b:g}"]["qps"], 3)
        row["recal_source"] = rnd
    for cell, b, rnd, inst, arm in REPLAY:
        d = D.jget(f"{D.P}{rnd}/{inst}/{cell}_b{b:g}_replay/replay.json")
        row = next(x for x in d if x["arm"].startswith(arm))
        out[f"{cell}|{b:g}"] = dict(source=rnd, qps={ARMS[arm]: round(row["qps"], 3)}, hit={ARMS[arm]: row["hit_rate"]})
    path = Path(__file__).resolve().parent / "data" / "throughput_replays.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.name} with {len(out)} cells")


if __name__ == "__main__":
    main()
