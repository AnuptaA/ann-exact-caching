#!/bin/bash
# p55-cachew: medrag (timed replays: nothing else may run on the machine)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p55-cachew medrag
