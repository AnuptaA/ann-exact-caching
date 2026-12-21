#!/bin/bash
# f08b-scale-ours: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py f08b-scale-ours spacev
