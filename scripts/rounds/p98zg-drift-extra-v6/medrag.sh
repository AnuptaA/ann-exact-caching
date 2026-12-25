#!/bin/bash
# p98zg-drift-extra-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p98zg-drift-extra-v6 medrag
