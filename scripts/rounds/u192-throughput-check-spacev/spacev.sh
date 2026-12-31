#!/bin/bash
# u192-throughput-check-spacev: spacev (DiskANN-alone anchor replay (10,000 requests) against the stored throughput, node check of the new budgets, recordings check)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_v14.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u192-throughput-check-spacev spacev
