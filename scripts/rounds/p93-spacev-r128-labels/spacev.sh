#!/bin/bash
# p93-spacev-r128-labels: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p93-spacev-r128-labels spacev
