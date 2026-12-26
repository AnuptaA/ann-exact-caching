#!/bin/bash
# pb7zd2-v13-indexed: spacev (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7zd2-v13-indexed spacev
