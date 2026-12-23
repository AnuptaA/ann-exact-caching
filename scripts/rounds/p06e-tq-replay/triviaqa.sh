#!/bin/bash
# p06e-tq-replay: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p06e-tq-replay triviaqa
