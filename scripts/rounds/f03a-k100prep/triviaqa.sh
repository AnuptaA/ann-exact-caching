#!/bin/bash
# f03a-k100prep: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py f03a-k100prep triviaqa
