#!/bin/bash
# u167b-dry-recal-state-medrag-lance: u166 in dry mode again on the u167 tree (finished steps are skipped); results under /data/runs/dry167
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
if [ ! -x /dev/shm/venv-lance/bin/python ]; then
  echo "BLOCKED: /dev/shm/venv-lance is missing (tmpfs, recreate it from ops/setup/pip-freeze-venv-lance.txt)"
  exit 1
fi
if ! aws s3 ls "s3://${RECAL_BUCKET}/lance/medrag/medrag.lance/" > /dev/null; then
  echo "BLOCKED: the instance role cannot list the MedRAG LanceDB table"
  exit 1
fi
export RECAL_DRY=1 RECAL_RUNS=/data/runs/dry167 RECAL_LOGS=/data/logs/dry167 RECAL_S3=s3://${RECAL_BUCKET}/runs/dry167

OUT=/data/runs/dry167/u167b-dry-recal-state-medrag-lance/medrag
mkdir -p "$OUT"
: > "$OUT/phases.tsv"
t0=$(date +%s)
timeout 3600 "$PY" scripts/rounds/run.py u166-recal-state-medrag-lance medrag > "$OUT/u166.log" 2>&1
rc=$?
printf "u166\t%s\t%s\n" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
cp -r /data/runs/dry167/u166-recal-state-medrag-lance "$OUT/" 2>/dev/null
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u167b-dry-recal-state-medrag-lance/medrag" --only-show-errors
exit $rc
