#!/bin/bash
# r09-diskannpq: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r09-diskannpq triviaqa
