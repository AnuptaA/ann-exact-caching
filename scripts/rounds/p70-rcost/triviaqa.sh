#!/bin/bash
# p70-rcost: triviaqa (timed: nothing else may run on the machine)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p70-rcost triviaqa
