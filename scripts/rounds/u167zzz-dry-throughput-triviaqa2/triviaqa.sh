#!/bin/bash
# u167zzz-dry-throughput-triviaqa2: dry run of u168-throughput-anchor-triviaqa2 and u169-throughput-replay3-triviaqa2 on triviaqa (RECAL_DRY=1, results under /data/runs/dryTP3)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dryTP3 RECAL_LOGS=/data/logs/dryTP3 RECAL_S3=s3://${RECAL_BUCKET}/runs/dryTP3

OUT=/data/runs/dryTP3/u167zzz-dry-throughput-triviaqa2/triviaqa
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc=0
for phase in u168-throughput-anchor-triviaqa2 u169-throughput-replay3-triviaqa2; do
  t0=$(date +%s)
  timeout 5400 "$PY" scripts/rounds/run.py $phase triviaqa > "$OUT/$phase.log" 2>&1
  prc=$?
  printf "%s\t%s\t%s\n" "$phase" "$prc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  [ $prc -ne 0 ] && rc=$prc
  cp -r /data/runs/dryTP3/$phase "$OUT/" 2>/dev/null
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u167zzz-dry-throughput-triviaqa2/triviaqa" --only-show-errors
exit $rc
