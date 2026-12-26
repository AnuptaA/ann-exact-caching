#!/bin/bash
# t10-spacev-drift-qv-new: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_AKER_TAG=_pbcc2
export RECAL_JOB_TIMEOUT=${RECAL_JOB_TIMEOUT:-36000}
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t10-spacev-drift-qv-new spacev
