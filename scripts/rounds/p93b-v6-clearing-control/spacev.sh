#!/bin/bash
# p93b-v6-clearing-control: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p93b-v6-clearing-control spacev
