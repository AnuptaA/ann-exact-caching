#!/bin/bash
# p85-r1000-ext-40k: triviaqa (recal-triviaqa; reads the disk, not timed, nothing timed may run alongside)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p85-r1000-ext-40k triviaqa
