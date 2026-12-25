#!/bin/bash
# p99zzsb-v13-newbudgets099: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzsb-v13-newbudgets099 spacev
