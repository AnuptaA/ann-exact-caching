#!/bin/bash
# u186-identity-v14-laion: laion; the ReCal files differ from recal-final-v13 by the pause change, so no tag comparison here
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u186-identity-v14-laion laion
