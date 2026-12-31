#!/bin/bash
# u247m-v14-untimed-seeds-medrag: medrag (untimed, 6 at once)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
PY="${RECAL_PY:-.venv-core/bin/python}"
IDX=simulations/approximate_hits/results/backends/index_study/aker_tqa/index
(cd "$IDX" && sha256sum -c SHA256SUMS.small) || { echo "triviaqa index files differ from the stored inputs"; exit 1; }
[ "$(stat -c %s "$IDX/ann_pq_compressed.bin")" = 5120000008 ] || { echo "ann_pq_compressed.bin size differs"; exit 1; }
export RECAL_PAR=6
export RECAL_S3_LABEL=triviaqa-medrag
exec "$PY" scripts/rounds/run.py u247m-v14-untimed-seeds-medrag triviaqa
