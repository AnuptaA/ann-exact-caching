"""Dry-run check: the dry ogreedy.json files ran with abstain_restart on and carry the per-batch debt and aim."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.glob("*/ogreedy.json"))
bad = not files
for f in files:
    d = json.loads(f.read_text())
    log = d["log"]
    on = d["args"].get("abstain_restart") is True
    restarts = sum(1 for e in d["events"] if e["event"] == "abstain_restart")
    has_keys = all("debt" in e and "aim" in e for e in log)
    print(f"{f.parent.name}: batches={len(log)} abstain_restart={on} restarts={restarts} debt_aim={has_keys}")
    bad = bad or not on or not has_keys
sys.exit(1 if bad else 0)
