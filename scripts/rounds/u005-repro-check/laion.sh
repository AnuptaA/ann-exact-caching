#!/bin/bash
# u005-repro-check: the three v9 reproducibility runs at the tag and at the branch tip, same machine. Read-only.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
OUT=/data/runs/final/u005-repro-check/laion
mkdir -p "$OUT"
cp /dev/null "$OUT/commits.txt"
for sha in c034c6739f6f39db7b82fb0e9553970252a82786 854164636f2c010cccd2d9057d6b25f1616cf4e2; do
    git checkout -q -f --detach "$sha" || exit 1
    echo "$(git rev-parse HEAD)" >> "$OUT/commits.txt"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests/approximate_hits "${RECAL_PY:-.venv-core/bin/python}" - "$OUT/run_${sha:0:7}.json" <<'PY' > "$OUT/log_${sha:0:7}.txt" 2>&1
import json
import sys
import fixture_v9 as fx
out = {}
for v in ("core_static", "core_update", "python_static"):
    out[v] = fx.run(v)
gold = json.load(open("tests/approximate_hits/golden/v9_small.json"))
for v, r in out.items():
    served = [w["served"] for w in r["log"]]
    gserved = [w["served"] for w in gold[v]["log"]]
    print(v, "served", served, "golden", gserved, "equal", r == gold[v])
json.dump(out, open(sys.argv[1], "w"))
PY
done
aws s3 sync "$OUT" "s3://${RECAL_BUCKET}/runs/final/u005-repro-check/laion" --only-show-errors
