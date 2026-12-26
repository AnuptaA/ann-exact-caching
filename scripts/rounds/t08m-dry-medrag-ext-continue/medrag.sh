#!/bin/bash
# t08m-dry-medrag-ext-continue: t09-medrag-ext-continue against a copy of the cell, with a deadline already past (no full run starts)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
DRYRES=qvcache_det_dryt08m
CELL=medrag-ip-100k/b0.0003
RES=simulations/approximate_hits/results
OUT=/data/runs/dryt08m/t08m-dry-medrag-ext-continue/medrag
mkdir -p "$OUT" "$RES/$DRYRES/medrag-ip-100k"
rm -rf "$RES/$DRYRES/$CELL"
cp -r "$RES/qvcache_det_diskann/$CELL" "$RES/$DRYRES/$CELL" || exit 1
CMD=$(PYTHONPATH=.:scripts/rounds "$PY" -c "
import importlib.util
spec = importlib.util.spec_from_file_location('j', 'scripts/rounds/t09-medrag-ext-continue/jobs.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(m.post('medrag', *m.CELL, 1)[0][1])
") || exit 1
CMD=${CMD//QV_RES=qvcache_det_diskann/QV_RES=$DRYRES}
echo "$CMD --stop-at 2000-01-01T00:00:00Z --batch-minutes 1" > "$OUT/cmd.txt"
eval "$CMD --stop-at 2000-01-01T00:00:00Z --batch-minutes 1" > "$OUT/run.log" 2>&1
rc=$?
cp "$RES/$DRYRES/$CELL"/ext_tried_ext2.json "$RES/$DRYRES/$CELL"/final_ext2.json "$RES/$DRYRES/$CELL"/infeasible_configs.json "$OUT/" 2>/dev/null
echo "$rc" > "$OUT/rc.txt"
aws s3 sync "$OUT" "s3://${RECAL_BUCKET:?set RECAL_BUCKET}/runs/final/t08m-dry-medrag-ext-continue/medrag" --only-show-errors
exit $rc
