#!/bin/bash
# p95d-v6-oracle: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p95d-v6-oracle spacev
