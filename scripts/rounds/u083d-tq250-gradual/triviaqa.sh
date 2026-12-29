#!/bin/bash
# u083d-tq250-gradual: triviaqa. Same run as u084-tq250-gradual, which it replaces; neither name may run after the other.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa-triviaqa
O=s3://${RECAL_BUCKET}
guard() {
    for n in u083d-tq250-gradual u084-tq250-gradual; do
        if [ -n "$(aws s3 ls $O/runs/final/$n/ | head -1)" ] || [ -e /data/runs/final/$n ]; then
            echo "outputs of $n exist; nothing to do"
            exit 1
        fi
    done
    if pgrep -f "rounds/u084-tq250-gradual" > /dev/null; then
        echo "u084-tq250-gradual is still running; nothing to do"
        exit 1
    fi
}
guard
bash scripts/rounds/tq_update_inputs_w250.sh "gradual" || exit 1
guard
export RECAL_UPD_SCHEDULES=gradual
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u083d-tq250-gradual triviaqa
