#!/bin/bash
# u108-dry-recal-state-laion: u111 and u110 in dry mode on laion; results under /data/runs/dry108
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry108 RECAL_LOGS=/data/logs/dry108 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry108
"$PY" scripts/rounds/peer.py fetch-inputs > /dev/null 2>&1

OUT=/data/runs/dry108/u108-dry-recal-state-laion/laion
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
RECAL_SCALE_DISKANN=1 RECAL_SCALE_FULL=1 RECAL_SCALE_SIZES=3000000 timeout 7200 "$PY" scripts/rounds/run.py u111-recal-state-laion-scale spacev > "$OUT/u111.log" 2>&1
rc=$?; printf "u111\t%s\n" "$rc" >> "$OUT/phases.tsv"; [ "$rc" -ne 0 ] && status=$rc
timeout 7200 "$PY" scripts/rounds/run.py u110-recal-state-laion-k triviaqa > "$OUT/u110.log" 2>&1
rc=$?; printf "u110\t%s\n" "$rc" >> "$OUT/phases.tsv"; [ "$rc" -ne 0 ] && status=$rc
for r in u111-recal-state-laion-scale u110-recal-state-laion-k; do cp -r /data/runs/dry108/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u108-dry-recal-state-laion/laion" --only-show-errors
exit $status
