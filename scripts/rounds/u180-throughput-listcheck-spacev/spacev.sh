#!/bin/bash
# u180-throughput-listcheck-spacev: node check of SPACEV 0.99 with the first 5,000 sample queries only; stops when a count does not load in full
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_F01_SAMPLE=5000 RECAL_F01_NO_FALLBACK=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u180-throughput-listcheck-spacev spacev
