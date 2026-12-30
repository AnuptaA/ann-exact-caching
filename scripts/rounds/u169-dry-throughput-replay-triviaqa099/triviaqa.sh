#!/bin/bash
# u169-dry-throughput-replay-triviaqa099: triviaqa (dry run of the replay round, TriviaQA 0.99)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u169-dry-throughput-replay-triviaqa099 triviaqa
