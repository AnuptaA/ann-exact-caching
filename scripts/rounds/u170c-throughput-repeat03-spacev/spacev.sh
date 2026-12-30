#!/bin/bash
# u170c-throughput-repeat03-spacev: spacev (repeat of Proximity+, Aker, ReCal and node cache at 0.3%)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u170c-throughput-repeat03-spacev spacev
