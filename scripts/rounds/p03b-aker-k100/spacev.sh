#!/bin/bash
# p03b-aker-k100: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p03b-aker-k100 spacev
