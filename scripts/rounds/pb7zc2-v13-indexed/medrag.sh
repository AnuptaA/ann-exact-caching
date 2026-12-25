#!/bin/bash
# pb7zc2-v13-indexed: medrag (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7zc2-v13-indexed medrag
