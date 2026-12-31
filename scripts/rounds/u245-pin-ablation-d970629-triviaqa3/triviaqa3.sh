#!/bin/bash
# u245-pin-ablation-d970629-triviaqa3: triviaqa3 (untimed, 4 at once; stored commit d970629 plus round files only)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_pin.sh d970629e7aa66600db937e3f2c37c331afb74db2 || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_PAR=4
export RECAL_S3_LABEL=triviaqa3
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u245-pin-ablation-d970629-triviaqa3 triviaqa
