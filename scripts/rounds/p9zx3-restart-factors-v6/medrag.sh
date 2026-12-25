#!/bin/bash
# p9zx3-restart-factors-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zx3-restart-factors-v6 medrag
