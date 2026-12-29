#!/bin/bash
# u156-recal-state-spacev-lance-timed: spacev (timed, serial)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
if [ ! -x /dev/shm/venv-lance/bin/python ]; then
  echo "BLOCKED: /dev/shm/venv-lance is missing (tmpfs, recreate it from ops/setup/pip-freeze-venv-lance.txt)"
  exit 1
fi
if ! aws s3 ls "s3://${RECAL_BUCKET}/lance/spacev/spacev.lance/" > /dev/null; then
  echo "BLOCKED: the instance role cannot list the SPACEV LanceDB table"
  exit 1
fi
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u156-recal-state-spacev-lance-timed spacev
