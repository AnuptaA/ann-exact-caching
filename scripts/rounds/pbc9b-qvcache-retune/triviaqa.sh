#!/bin/bash
# pbc9b-qvcache-retune: TriviaQA. On triviaqa (timed machine): 0.99 at 3%, tuned and timed. On triviaqa2 (untimed, label set by the
# publisher): 0.99 at 1% and 0.6 at 0.3%.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbc9b
if [ "${RECAL_S3_LABEL:-triviaqa}" = "triviaqa2" ]; then
  export RECAL_CELLS=triviaqa-ip-0.99:0.01,triviaqa-ip-0.6:0.003
else
  export RECAL_CELLS=triviaqa-ip-0.99:0.03
fi
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbc9b-qvcache-retune triviaqa
