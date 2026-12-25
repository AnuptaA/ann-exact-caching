#!/bin/bash
# p83-captune-deep: triviaqa (recal-triviaqa after p82-r1000-labels; untimed, quiet)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p83-captune-deep triviaqa
