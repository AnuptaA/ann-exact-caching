#!/bin/bash
# u077-tq250-labels: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-medrag
O=s3://${RECAL_BUCKET}
if [ -n "$(aws s3 ls $O/runs/final/u077-tq250-labels/ | head -1)" ] || [ -e /data/runs/final/u077-tq250-labels ]; then
    echo "own outputs exist; nothing to do"
    exit 1
fi
exec bash scripts/rounds/upd_labels_w250.sh u077-tq250-labels triviaqa-medrag
