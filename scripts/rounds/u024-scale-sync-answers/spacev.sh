#!/bin/bash
# u024-scale-sync-answers: copy the scaling answers and PQ files of the built prefixes to S3 for cache runs on other machines.
# No raw vectors and no disk index are copied.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
RES=simulations/approximate_hits/results
S3="s3://${RECAL_BUCKET}/runs/final/u024-scale-sync-answers/spacev/results_copy"
status=0
for n in ${RECAL_SCALE_SIZES:-1000000 3000000}; do
    for z in 0.6 0.99; do
        src="$RES/backends/spacev-aker-$z-n$n"
        if [ ! -e "$src/diskann.npz" ]; then echo "missing $src/diskann.npz"; status=1; continue; fi
        aws s3 sync "$src" "$S3/backends/spacev-aker-$z-n$n" --exclude "*" --include "diskann.npz" --include "diskann.json" --include "node_cache.json" --only-show-errors || status=1
    done
    pq="$RES/backends/spacev-n$n/diskann"
    aws s3 sync "$pq" "$S3/backends/spacev-n$n/diskann" --exclude "*" --include "ann_pq_*" --only-show-errors || status=1
    cp "$RES/backends/spacev-n$n/diskann_build.json" /tmp/diskann_build_$n.json 2>/dev/null
    [ -e "$RES/backends/spacev-n$n/diskann_build.json" ] && aws s3 cp "$RES/backends/spacev-n$n/diskann_build.json" "$S3/backends/spacev-n$n/diskann_build.json" --only-show-errors
done
aws s3 ls --recursive "$S3/" --human-readable --summarize > /tmp/u024-scale-sync-answers.ls 2>&1
mkdir -p /data/runs/final/u024-scale-sync-answers/spacev
cp /tmp/u024-scale-sync-answers.ls /data/runs/final/u024-scale-sync-answers/spacev/files.txt
aws s3 cp /data/runs/final/u024-scale-sync-answers/spacev/files.txt "s3://${RECAL_BUCKET}/runs/final/u024-scale-sync-answers/spacev/files.txt" --only-show-errors
exit $status
