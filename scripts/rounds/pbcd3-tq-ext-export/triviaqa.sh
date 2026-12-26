#!/bin/bash
# pbcd3-tq-ext-export: triviaqa2 (no compute; copies the extended confirm setting for the timed instance)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbcd3-tq-ext-export triviaqa
