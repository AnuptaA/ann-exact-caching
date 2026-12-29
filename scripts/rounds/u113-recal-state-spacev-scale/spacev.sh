#!/bin/bash
# u113-recal-state-spacev-scale: spacev (SPACEV 30M prefix cells)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_SCALE_DISKANN=1 RECAL_SCALE_FULL=1 RECAL_SCALE_SIZES=30000000 RECAL_S3_LABEL=spacev-on-spacev
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u113-recal-state-spacev-scale spacev
