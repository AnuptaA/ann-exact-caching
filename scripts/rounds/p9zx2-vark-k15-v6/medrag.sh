#!/bin/bash
# p9zx2-vark-k15-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zx2-vark-k15-v6 medrag
