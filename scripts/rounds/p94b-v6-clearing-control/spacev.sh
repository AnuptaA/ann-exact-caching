#!/bin/bash
# p94b-v6-clearing-control: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p94b-v6-clearing-control spacev
