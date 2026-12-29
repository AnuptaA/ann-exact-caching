#!/bin/bash
# u155-dry-recal-state-spacev-lance-timed: u156 in dry mode on spacev; results under /data/runs/dry155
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
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry155 RECAL_LOGS=/data/logs/dry155 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry155

OUT=/data/runs/dry155/u155-dry-recal-state-spacev-lance-timed/spacev
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 7200 "$PY" scripts/rounds/run.py u156-recal-state-spacev-lance-timed spacev > "$OUT/u156.log" 2>&1
rc=$?
printf "u156\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry155/u156-recal-state-spacev-lance-timed "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u155-dry-recal-state-spacev-lance-timed/spacev" --only-show-errors
exit $rc
