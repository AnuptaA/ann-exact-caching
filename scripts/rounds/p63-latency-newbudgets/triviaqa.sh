#!/bin/bash
# p63-latency-newbudgets: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p63-latency-newbudgets triviaqa
