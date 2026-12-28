#!/bin/bash
# u091-vark-r250: laion. K reruns of spacev, triviaqa and medrag, one after the other.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
RND=u091-vark-r250
RES=simulations/approximate_hits/results
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/$RND/ | head -1)" ] || [ -e /data/runs/final/$RND ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
I=$O/inputs/final
sync_in() { aws s3 sync "$1" "$2" --only-show-errors || exit 1; }
for d in spacev10m spacev-aker-0.99 spacev-aker-0.99-k100; do
    sync_in $I/spacev/diskann/results/backends/$d $RES/backends/$d
done
sync_in $I/spacev/results/online/spacev-aker-0.99 $RES/online/spacev-aker-0.99
for d in medrag-ip medrag-ip-100k medrag-ip-100k-k100; do
    sync_in $I/medrag/diskann/backends/$d $RES/backends/$d
done
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
check() {      # dataset, cell, pq dir
    for p in $RES/online/$2 $RES/backends/$2/diskann.npz $RES/backends/$2-k100/diskann.npz $RES/$3; do
        [ -e "$p" ] || { echo "$1: missing input $p"; return 1; }
    done
}
rc=0
unset RECAL_S3_LABEL
check spacev spacev-aker-0.99 backends/spacev10m/diskann && { "$PY" scripts/rounds/run.py $RND spacev || rc=1; } || rc=1
check triviaqa triviaqa-ip-0.6 backends/index_study/aker_tqa/index \
    && { RECAL_S3_LABEL=triviaqa-laion "$PY" scripts/rounds/run.py $RND triviaqa || rc=1; } || rc=1
check medrag medrag-ip-100k backends/medrag-ip/diskann && { "$PY" scripts/rounds/run.py $RND medrag || rc=1; } || rc=1
exit $rc
