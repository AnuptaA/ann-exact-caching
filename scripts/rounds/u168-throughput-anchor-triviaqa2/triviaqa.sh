#!/bin/bash
# u168-throughput-anchor-triviaqa2: triviaqa (DiskANN-alone anchor replay (10,000 requests), node check, recordings check, TriviaQA 0.6 (triviaqa2))
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u168-throughput-anchor-triviaqa2 triviaqa
