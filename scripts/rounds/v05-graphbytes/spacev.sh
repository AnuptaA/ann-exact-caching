#!/bin/bash
# v05-graphbytes: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py v05-graphbytes spacev
