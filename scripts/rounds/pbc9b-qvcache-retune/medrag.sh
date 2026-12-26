#!/bin/bash
# pbc9b-qvcache-retune: medrag (the three MedRAG cells, timed steps here), then TriviaQA 0.99 at 0.3% (untimed, label triviaqa-medrag)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
export RECAL_AKER_TAG=_pbc9b
PY="${RECAL_PY:-.venv-core/bin/python}"
bad=0
"$PY" scripts/rounds/run.py pbc9b-qvcache-retune medrag || bad=1
free_gb=$(df -P --block-size=1G . | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 200 ]; then
  echo "BLOCKED: ${free_gb} GB free, TriviaQA inputs need about 150 GB"
  exit 1
fi
(
  export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
  "$PY" scripts/rounds/peer.py fetch-inputs || exit 1
  RECAL_CELLS=triviaqa-ip-0.99:0.003 "$PY" scripts/rounds/run.py pbc9b-qvcache-retune triviaqa
) || bad=1
exit $bad
