#!/bin/bash
# u171b-throughput-row099-spacev-a: spacev (SPACEV 0.99 at 0.3% and 3%, one command)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u171b-throughput-row099-spacev-a spacev
