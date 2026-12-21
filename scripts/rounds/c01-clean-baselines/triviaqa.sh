#!/bin/bash
# c01-clean-baselines: remove the outputs that dry runs left in the real results tree (list first, then delete the listed allowlist only)
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
OUT=/data/runs/final/c01-clean-baselines/$DS
mkdir -p "$OUT"
RES="${RECAL_RES:-simulations/approximate_hits/results}"
"$PY" scripts/rounds/c01-clean-baselines/clean.py --res "$RES" > "$OUT/listed.txt" 2>&1 || exit 1
cat "$OUT/listed.txt"
"$PY" scripts/rounds/c01-clean-baselines/clean.py --res "$RES" --delete > "$OUT/removed.txt" 2>&1 || exit 1
"$PY" scripts/rounds/c01-clean-baselines/clean.py --res "$RES" > "$OUT/after.txt" 2>&1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/c01-clean-baselines/$DS" --only-show-errors
exit 0
