#!/bin/bash
# p95-v6-drift: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p95-v6-drift laion
