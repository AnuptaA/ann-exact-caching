#!/bin/bash
# p95c-v6-ablations: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p95c-v6-ablations spacev
