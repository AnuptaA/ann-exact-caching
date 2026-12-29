#!/bin/bash
# u099-dry-recal-state-full2: u100 in dry mode on triviaqa2 (triviaqa); results under /data/runs/dry099
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry099 RECAL_LOGS=/data/logs/dry099 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry099
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
OUT=/data/runs/dry099/u099-dry-recal-state-full2/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in u100-recal-state-full2; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
for r in u100-recal-state-full2; do cp -r /data/runs/dry099/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u099-dry-recal-state-full2/${RECAL_S3_LABEL:-triviaqa2}" --only-show-errors
exit $status
