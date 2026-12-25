#!/bin/bash
# p9zzn1-captune-medrag-v13: medrag (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p9zzn1-captune-medrag-v13 medrag
