#!/bin/bash
# u155b-dry-recal-state-spacev-lance-timed: u156 in dry mode for both Zipfs, plus a check of the 3% reference stop
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
if [ ! -x /dev/shm/venv-lance/bin/python ]; then
  echo "BLOCKED: /dev/shm/venv-lance is missing (tmpfs, recreate it from ops/setup/pip-freeze-venv-lance.txt)"
  exit 1
fi
if ! aws s3 ls "s3://${RECAL_BUCKET}/lance/spacev/spacev.lance/" > /dev/null; then
  echo "BLOCKED: the instance role cannot list the SPACEV LanceDB table"
  exit 1
fi
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry155b RECAL_LOGS=/data/logs/dry155b RECAL_S3=s3://${RECAL_BUCKET}/runs/dry155b

OUT=/data/runs/dry155b/u155b-dry-recal-state-spacev-lance-timed/spacev
U156=u156-recal-state-spacev-lance-timed
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc=0
for cell in spacev-aker-0.6 spacev-aker-0.99; do
  t0=$(date +%s)
  RECAL_CELLS="$cell:0.01" timeout 3000 "$PY" scripts/rounds/run.py $U156 spacev > "$OUT/$cell.log" 2>&1
  r=$?
  printf "%s\t%s\t%s\n" "$cell" "$r" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  [ $r -ne 0 ] && rc=1
done
cp -r /data/runs/dry155b/$U156 "$OUT/" 2>/dev/null

# the 3% rule: 10% off must stop (rc 1, WAKE line), 2% off must pass
t0=$(date +%s)
PYTHONPATH=. "$PY" - > "$OUT/stop_check.log" 2>&1 <<'PYEOF'
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "scripts/rounds/u156-recal-state-spacev-lance-timed")
import lance_session as ls

tmp = Path(tempfile.mkdtemp())
for cell in ("spacev-aker-0.6", "spacev-aker-0.99"):
    old = ls.old_doc(cell)["queries"]["normal"]["mean_ms"]
    for factor, want in ((1.10, 1), (1.02, 0)):
        doc = tmp / "new.json"
        doc.write_text(json.dumps({"queries": {"normal": {"mean_ms": old * factor}}}))
        got = ls.reference(cell, doc, tmp / "ref.json", True)
        print(f"STOP CHECK {cell} x{factor}: rc {got}, want {want}")
        assert got == want
print("stop check ok")
PYEOF
r=$?
printf "stop_check\t%s\t%s\n" "$r" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
[ $r -ne 0 ] && rc=1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u155b-dry-recal-state-spacev-lance-timed/spacev" --only-show-errors
exit $rc
