#!/bin/bash
# p9zzm1-headline-v13: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zzm1-headline-v13 medrag
