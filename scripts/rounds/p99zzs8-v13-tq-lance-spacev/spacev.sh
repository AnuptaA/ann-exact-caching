#!/bin/bash
# p99zzs8-v13-tq-lance-spacev: TriviaQA p13-lance with its own LanceDB latency steps, on the SPACEV instance.
# Timed steps: run it with nothing else on the machine. Results in S3 under triviaqa-spacev.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
free_gb=$(df -P --block-size=1G . | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 100 ]; then
  echo "BLOCKED: ${free_gb} GB free, the PQ and the runs need about 100 GB"
  exit 1
fi
if [ ! -x /dev/shm/venv-lance/bin/python ]; then
  echo "BLOCKED: /dev/shm/venv-lance is missing (tmpfs, recreate it from ops/setup/pip-freeze-venv-lance.txt)"
  exit 1
fi
if ! aws s3 ls "s3://${RECAL_BUCKET:-recal-eval-aa}/lance/triviaqa/triviaqa.lance/" > /dev/null; then
  echo "BLOCKED: the instance role cannot list the TriviaQA LanceDB table"
  exit 1
fi
export RECAL_S3_LABEL=triviaqa-spacev RECAL_OWN_LATENCY=1
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/peer.py fetch-lance || exit 1
"$PY" scripts/rounds/run.py p99zzs8-v13-tq-lance-spacev "$DS"
