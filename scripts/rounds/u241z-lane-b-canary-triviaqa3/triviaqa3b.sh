#!/bin/bash
# u241z-lane-b-canary-triviaqa3: checks lane b (checkout, core, inputs, own round lock); runs no job
cd "${RECAL_REPO:?RECAL_REPO is set by the lane-b waiter}" || exit 1
echo "repo=$RECAL_REPO head=$(git rev-parse HEAD) py=${RECAL_PY:?}"
[ "$RECAL_REPO" = /data/thesis-b ] || { echo "not lane b"; exit 1; }
for p in simulations/approximate_hits/results/online/triviaqa-ip-0.6 \
  simulations/approximate_hits/results/backends/index_study/aker_tqa/index \
  simulations/approximate_hits/results/backends/triviaqa-upd250-gradual \
  datasets/aker/sphere-ip-10m-f32.npy; do
  [ -e "$p" ] || { echo "missing in lane b: $p"; exit 1; }
  [ "$(readlink -f "$p")" = "$(readlink -f "/data/thesis/$p")" ] || echo "note: $p resolves differently from /data/thesis"
done
PYTHONPATH=. "$RECAL_PY" - <<'PYEOF'
import sys
sys.path.insert(0, "scripts/rounds")
import common
import simulations.approximate_hits.online_sim as sim
assert str(common.REPO) == "/data/thesis-b", common.REPO
assert sim.__file__.startswith("/data/thesis-b/"), sim.__file__
print("online_sim", sim.__file__)
print(common.core_record())
lock = common.hold_round_lock()
print("round lock taken in this namespace:", common.ROUND_LOCK)
PYEOF
