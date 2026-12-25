#!/bin/bash
# p98zb-tsweep-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p98zb-tsweep-v6 medrag
