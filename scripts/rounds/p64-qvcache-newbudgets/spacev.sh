#!/bin/bash
# p64-qvcache-newbudgets: spacev (QVCache does not fit at 0.3%: the round records that)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p64-qvcache-newbudgets spacev
