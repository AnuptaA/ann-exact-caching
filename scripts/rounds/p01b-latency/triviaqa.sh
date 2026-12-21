#!/bin/bash
# p01b-latency: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p01b-latency triviaqa
