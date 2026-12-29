#!/bin/bash
# t13f-linux-suite: the full test suite on Linux at the pinned commit. Read-only; results to S3.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
OUT=/data/runs/final/t13f-linux-suite/laion
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests/approximate_hits:tests/rounds "${RECAL_PY:-.venv-core/bin/python}" -m pytest -p no:cacheprovider -q tests/rounds tests/approximate_hits > "$OUT/pytest.txt" 2>&1
rc=$?
echo "$rc" > "$OUT/rc.txt"
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/t13f-linux-suite/laion" --only-show-errors
exit $rc
