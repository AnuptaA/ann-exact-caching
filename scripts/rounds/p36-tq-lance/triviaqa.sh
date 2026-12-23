#!/bin/bash
# p36-tq-lance: triviaqa (run on triviaqa2 after p04-qvcache)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p36-tq-lance triviaqa
