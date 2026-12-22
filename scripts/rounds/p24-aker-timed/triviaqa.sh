#!/bin/bash
# p24-aker-timed: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p24-aker-timed triviaqa
