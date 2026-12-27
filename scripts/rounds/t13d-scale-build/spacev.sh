#!/bin/bash
# t13d-scale-build: DiskANN indexes of the SPACEV1B prefixes (1M as a first check, then 100M, 30M, 3M), then the search list and
# answers per Zipf stream (scale_backend.py build, answers). Nothing else runs beside it. Untimed.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
PY="${RECAL_ANN_PY:-.venv-ann/bin/python}"
RES=simulations/approximate_hits/results
OUT=/data/runs/final/t13d-scale-build/spacev
S3="s3://${RECAL_BUCKET}/runs/final/t13d-scale-build/spacev"
mkdir -p "$OUT"
status=0
sync_out() {
    aws s3 sync "$OUT" "$S3" --only-show-errors
    aws s3 sync "$RES/backends" "$S3/backends" --exclude "*" --include "spacev-n*/diskann_build.json" --include "spacev-aker-*-n*/diskann.json" --include "spacev-aker-*-n*/node_cache.json" --only-show-errors
}
run_phase() {
    n=$1
    phase=$2
    t0=$(date +%s)
    df -h /data | tail -1 >> "$OUT/disk.log"
    PYTHONPATH=. "$PY" simulations/approximate_hits/scale_backend.py "$phase" --n "$n" --index-dir "$RES/backends/spacev-n$n/diskann" --build-gb 90 > "$OUT/${phase}_$n.log" 2>&1
    rc=$?
    printf "%s\t%s\t%s\t%s\n" "$n" "$phase" "$rc" "$(($(date +%s) - t0))" >> "$OUT/phases.tsv"
    sync_out
    return $rc
}
for n in 1000000 100000000 30000000 3000000; do
    if [ -e "$RES/backends/spacev-n$n/diskann/ann_disk.index" ]; then
        printf "%s\tbuild\tkept\t0\n" "$n" >> "$OUT/phases.tsv"
        continue
    fi
    run_phase "$n" build || { status=$?; break; }
done
if [ "$status" -eq 0 ]; then
    for n in 1000000 100000000 30000000 3000000; do
        if [ -e "$RES/backends/spacev-aker-0.6-n$n/diskann.npz" ] || [ -e "$RES/backends/spacev-aker-0.99-n$n/diskann.npz" ]; then
            printf "%s\tanswers\tkept\t0\n" "$n" >> "$OUT/phases.tsv"
            continue
        fi
        run_phase "$n" answers || status=$?
    done
fi
du -sh $RES/backends/spacev-n*/diskann > "$OUT/index_sizes.txt" 2>&1
sync_out
exit $status
