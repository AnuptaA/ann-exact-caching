#!/bin/bash
# p98zh-headline-seeds-v6: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p98zh-headline-seeds-v6 medrag
