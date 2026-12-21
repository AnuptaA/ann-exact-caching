#!/bin/bash
# f08a-scale-prep: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py f08a-scale-prep spacev
