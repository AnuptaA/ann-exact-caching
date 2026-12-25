#!/bin/bash
# pb9z-v13-linear-tq: triviaqa (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb9z-v13-linear-tq triviaqa
