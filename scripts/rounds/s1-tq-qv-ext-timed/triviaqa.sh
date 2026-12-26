#!/bin/bash
# s1-tq-qv-ext-timed: triviaqa (single-client QVCache latency of the TriviaQA 0.99 / 0.3% setting from the extended confirm)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py s1-tq-qv-ext-timed triviaqa
