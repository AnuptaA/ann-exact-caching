#!/bin/bash
# m02-memory: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py m02-memory medrag
