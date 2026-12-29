#!/bin/bash
# u104-dry-recal-state-upd: u105 in dry mode on triviaqa2 (spacev); results under /data/runs/dry104
DS=spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-triviaqa2 RECAL_UPD_SCHEDULES=gradual
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry104 RECAL_LOGS=/data/logs/dry104 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry104
T=simulations/approximate_hits/results/baselines/tuned
mkdir -p "$T"
F=aker_spacev-aker-0.6_b0.01_T0.9_k10.json
[ -e "$T/$F" ] || aws s3 cp "s3://${RECAL_BUCKET}/runs/final/t02-copy-baseline-runs/spacev/baseline_runs_copy/files/baselines/tuned/$F" "$T/$F" --only-show-errors

OUT=/data/runs/dry104/u104-dry-recal-state-upd/$DS
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
status=0
for r in u105-recal-state-upd-gradual; do
    t0=$(date +%s)
    timeout 7200 "$PY" scripts/rounds/run.py "$r" "$DS" > "$OUT/$r.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\n" "$r" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    if [ "$rc" -ne 0 ]; then status=$rc; fi
done
for r in u105-recal-state-upd-gradual; do cp -r /data/runs/dry104/$r "$OUT/" 2>/dev/null; done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u104-dry-recal-state-upd/${RECAL_S3_LABEL}" --only-show-errors
exit $status
