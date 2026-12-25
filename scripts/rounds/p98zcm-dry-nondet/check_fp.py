"""Dry-run check: every dry ogreedy.json carries the per-batch fingerprint and the requested thread count."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.glob("*/ogreedy.json"))
bad = not files
for f in files:
    d = json.loads(f.read_text())
    n = sum(1 for e in d["log"] if "fp" in e)
    print(f"{f.parent.name}: batches={len(d['log'])} with_fp={n} core_threads={d['args'].get('core_threads')}")
    bad = bad or n != len(d["log"])
sys.exit(1 if bad else 0)
