#!/bin/bash
# p18b-scale-aker: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p18b-scale-aker spacev
