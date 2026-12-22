#!/bin/bash
# p06c-tq-replay: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p06c-tq-replay triviaqa
