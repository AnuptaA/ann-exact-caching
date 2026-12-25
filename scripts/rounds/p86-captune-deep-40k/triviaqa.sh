#!/bin/bash
# p86-captune-deep-40k: triviaqa (recal-triviaqa after p85-r1000-ext-40k; untimed, quiet)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p86-captune-deep-40k triviaqa
