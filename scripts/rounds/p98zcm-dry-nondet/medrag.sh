#!/bin/bash
# p98zcm-dry-nondet: p98zcn-nondet in dry mode on medrag (short streams); results under /data/runs/dry98zcm
DS=medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export PYTHONHASHSEED=0
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry98zcm RECAL_LOGS=/data/logs/dry98zcm RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry98zcm
OUT=/data/runs/dry98zcm/p98zcm-dry-nondet/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
bad=0
r=p98zcn-nondet
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] && bad=1
printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
"$PY" scripts/rounds/p98zcm-dry-nondet/check_fp.py "/data/runs/dry98zcm/$r/$DS" > "$OUT/check.txt" 2>&1
[ $? -ne 0 ] && bad=1
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p98zcm-dry-nondet/$DS" --only-show-errors
exit $bad
