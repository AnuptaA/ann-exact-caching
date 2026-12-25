#!/bin/bash
# p9zx1-headline-seeds-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zx1-headline-seeds-v6 medrag
