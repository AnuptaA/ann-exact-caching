"""Dry-run check: every dry ogreedy.json ran, with the flag off, and the one-thread runs used core_threads=1."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.glob("*/ogreedy.json"))
bad = not files
for f in files:
    a = json.loads(f.read_text())["args"]
    ok = a.get("abstain_restart") is False and (("_thr1_" not in f.parent.name) or a.get("core_threads") == 1)
    print(f"{f.parent.name}: core_threads={a.get('core_threads')} abstain_restart={a.get('abstain_restart')} ok={ok}")
    bad = bad or not ok
sys.exit(1 if bad else 0)
