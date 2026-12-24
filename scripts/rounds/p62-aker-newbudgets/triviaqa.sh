#!/bin/bash
# p62-aker-newbudgets: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p62-aker-newbudgets triviaqa
