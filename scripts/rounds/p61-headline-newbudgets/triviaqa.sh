#!/bin/bash
# p61-headline-newbudgets: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p61-headline-newbudgets triviaqa
