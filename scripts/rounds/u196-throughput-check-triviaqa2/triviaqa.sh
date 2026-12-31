#!/bin/bash
# u196-throughput-check-triviaqa2: triviaqa (DiskANN-alone anchor replay (10,000 requests), node check, recordings check, TriviaQA 0.6 (triviaqa2))
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u196-throughput-check-triviaqa2 triviaqa
