#!/bin/bash
# p9zzm3-vark-v13: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zzm3-vark-v13 medrag
