#!/bin/bash
# r05b-isolate: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r05b-isolate medrag
