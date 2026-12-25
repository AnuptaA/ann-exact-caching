#!/bin/bash
# p79-captune-deep: triviaqa (recal-triviaqa after p77-r1000-labels; untimed, quiet)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p79-captune-deep triviaqa
