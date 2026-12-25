#!/bin/bash
# p97s-v6-spacev-latency: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p97s-v6-spacev-latency spacev
