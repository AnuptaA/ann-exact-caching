#!/bin/bash
# u015-recall-recheck: medrag (triviaqa). Read-only: recomputes recall@10 of the stored labels against the exact top-10 per request.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
RES=simulations/approximate_hits/results
OUT=/data/runs/final/u015-recall-recheck/triviaqa-medrag
mkdir -p "$OUT"
status=0
for s in burst gradual; do
    if [ -e "$RES/backends/triviaqa-upd-$s/answer.npy" ]; then
        PYTHONPATH=. "$PY" simulations/approximate_hits/recall_recheck.py --prep "$RES/online/triviaqa-ip-0.6" --labels "$RES/backends/triviaqa-upd-$s" --schedule $s --out "$OUT" > "$OUT/recheck_$s.log" 2>&1 || status=$?
    fi
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u015-recall-recheck/triviaqa-medrag" --only-show-errors
exit $status
