#!/bin/bash
# u184-throughput-row099-03pct-5k-spacev: spacev (SPACEV 0.99 replay with the 5,000-sample node list)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_F01_ALLOW_SHORT=1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u184-throughput-row099-03pct-5k-spacev spacev
