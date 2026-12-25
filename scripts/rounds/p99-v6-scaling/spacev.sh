#!/bin/bash
# p99-v6-scaling: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99-v6-scaling spacev
