#!/bin/bash
# u033b-k180-check: spacev. Untimed check, 300 queries on the SPACEV 10M index.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
OUT=/data/runs/final/u033b-k180-check/spacev
mkdir -p "$OUT"
PYTHONPATH=. .venv-ann/bin/python scripts/rounds/u033b-k180-check/check.py "$OUT/k_prefix.json" > "$OUT/check.log" 2>&1
rc=$?
echo "rc $rc" > "$OUT/status.txt"
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u033b-k180-check/spacev" --only-show-errors
exit $rc
