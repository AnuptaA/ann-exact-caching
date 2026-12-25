#!/bin/bash
# p9zzm0a-dry-updates-tq-v13: p9zzm8-updates-tq-v13 in dry mode on the MedRAG instance (first cell, short streams); results under /data/runs/dry9zzm0a
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry9zzm0a RECAL_LOGS=/data/logs/dry9zzm0a RECAL_S3=s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/dry9zzm0a
OUT=/data/runs/dry9zzm0a/p9zzm0a-dry-updates-tq-v13/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc_all=0
for r in p9zzm8-updates-tq-v13; do
  t0=$(date +%s)
  timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
  rc=$?
  printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  PYTHONPATH=. "$PY" scripts/rounds/check_outputs.py "$r" "$DS" > "$OUT/$r.check.json" 2>&1
  [ "$rc" -ne 0 ] && rc_all=$rc
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/p9zzm0a-dry-updates-tq-v13/${RECAL_S3_LABEL:-triviaqa-medrag}" --only-show-errors
exit $rc_all
