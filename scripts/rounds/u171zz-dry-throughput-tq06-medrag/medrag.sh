#!/bin/bash
# u171zz-dry-throughput-tq06-medrag: dry run of u172-throughput-anchor-tq06-medrag and u173-throughput-replay03-tq06-medrag on medrag (RECAL_DRY=1, results under /data/runs/dryTP4)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dryTP4 RECAL_LOGS=/data/logs/dryTP4 RECAL_S3=s3://${RECAL_BUCKET}/runs/dryTP4

OUT=/data/runs/dryTP4/u171zz-dry-throughput-tq06-medrag/triviaqa
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
rc=0
for phase in u172-throughput-anchor-tq06-medrag u173-throughput-replay03-tq06-medrag; do
  t0=$(date +%s)
  timeout 5400 "$PY" scripts/rounds/run.py $phase triviaqa > "$OUT/$phase.log" 2>&1
  prc=$?
  printf "%s\t%s\t%s\n" "$phase" "$prc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
  [ $prc -ne 0 ] && rc=$prc
  cp -r /data/runs/dryTP4/$phase "$OUT/" 2>/dev/null
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u171zz-dry-throughput-tq06-medrag/triviaqa-medrag" --only-show-errors
exit $rc
