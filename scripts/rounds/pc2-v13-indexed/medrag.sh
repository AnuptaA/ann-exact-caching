#!/bin/bash
# pc2-v13-indexed: medrag (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pc2-v13-indexed medrag
