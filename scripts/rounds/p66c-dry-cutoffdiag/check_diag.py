"""Dry-run check: the dry ogreedy.json files carry cutoff_diag with the pass_at_T field, and the debt and aim."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.glob("*/ogreedy.json"))
bad = not files
for f in files:
    log = json.loads(f.read_text())["log"]
    n = sum(1 for e in log if "pass_at_T" in (e.get("cutoff_diag") or {}))
    whys = sorted({str((e.get("cutoff_diag") or {}).get("why")) for e in log})
    has_keys = all("debt" in e and "aim" in e for e in log)
    print(f"{f.parent.name}: batches={len(log)} with_pass_at_T={n} whys={whys} debt_aim={has_keys}")
    bad = bad or n == 0 or not has_keys
sys.exit(1 if bad else 0)
