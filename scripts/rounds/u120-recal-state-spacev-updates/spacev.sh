#!/bin/bash
# u120-recal-state-spacev-updates: spacev (SPACEV Zipf 0.6 exact-backend updates)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u120-recal-state-spacev-updates spacev
