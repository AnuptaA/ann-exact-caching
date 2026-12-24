#!/bin/bash
# p65-tq-qv-timed: triviaqa (QVCache timed step with the settings tuned by p64-qvcache-newbudgets on the peers)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p65-tq-qv-timed triviaqa
