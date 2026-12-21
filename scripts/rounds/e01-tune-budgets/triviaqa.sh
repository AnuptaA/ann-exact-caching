#!/bin/bash
# e01-tune-budgets: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py e01-tune-budgets triviaqa
