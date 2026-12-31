#!/bin/bash
# u242-pin-ablation-1d44fbc-laion: laion (untimed, 4 at once; stored commit 1d44fbc plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh 1d44fbc05326c60478efa8cce379e28b0220ad3b || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u242-pin-ablation-1d44fbc-laion laion
