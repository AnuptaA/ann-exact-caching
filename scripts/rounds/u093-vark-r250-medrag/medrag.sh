#!/bin/bash
# u093-vark-r250-medrag: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u093-vark-r250-medrag/ | head -1)" ] || [ -e /data/runs/final/u093-vark-r250-medrag ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u093-vark-r250-medrag medrag
