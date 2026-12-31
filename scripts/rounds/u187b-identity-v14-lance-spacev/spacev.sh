#!/bin/bash
# u187b-identity-v14-lance-spacev: spacev (untimed identity rerun of a stored TriviaQA LanceDB run, on the v14 code)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-spacev
RES=simulations/approximate_hits/results
for p in "$RES/online/triviaqa-ip-0.99" "$RES/backends/triviaqa-ip-0.99-lance/lance.npz" "$RES/backends/triviaqa-lancepq" \
    "$RES/backends/index_study/aker_tqa/index/ann_pq_compressed.bin"; do
  [ -e "$p" ] || { echo "missing input: $p"; exit 1; }
done
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u187b-identity-v14-lance-spacev triviaqa
