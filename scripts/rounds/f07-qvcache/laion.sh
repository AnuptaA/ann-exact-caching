#!/bin/bash
# f07-qvcache: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py f07-qvcache laion
