#!/bin/bash
# p95e-v6-sensitivity: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p95e-v6-sensitivity spacev
