#!/bin/bash
# pb7-v13-lance: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7-v13-lance laion
