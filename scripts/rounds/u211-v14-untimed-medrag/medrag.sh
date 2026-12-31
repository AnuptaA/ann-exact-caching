#!/bin/bash
# u211-v14-untimed-medrag: medrag (untimed, 4 at once)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
IDX=simulations/approximate_hits/results/backends/index_study/aker_tqa/index
(cd "$IDX" && sha256sum -c SHA256SUMS.small) || { echo "triviaqa index files differ from the stored inputs"; exit 1; }
[ "$(stat -c %s "$IDX/ann_pq_compressed.bin")" = 5120000008 ] || { echo "ann_pq_compressed.bin size differs"; exit 1; }
export RECAL_PAR=4
export RECAL_S3_LABEL=triviaqa-medrag
"$PY" scripts/rounds/run.py u211-v14-untimed-medrag triviaqa || exit 1
unset RECAL_S3_LABEL
exec "$PY" scripts/rounds/run.py u211-v14-untimed-medrag medrag
