#!/bin/bash
# Exit 1 unless ReCal's own files equal the recal-final-v14 tag (online_sim.py included) and nothing tracked is modified.
git fetch -q origin "refs/tags/recal-final-v14:refs/tags/recal-final-v14" 2>/dev/null
git rev-parse -q --verify refs/tags/recal-final-v14 > /dev/null || { echo "tag recal-final-v14 missing"; exit 1; }
A=simulations/approximate_hits
FILES="recal $A/core_cache.py $A/greedy_population.py $A/shell_index.py $A/accounting.py $A/eval_core.py $A/tune_core.py $A/online_sim.py $A/cachecore"
if ! git diff --quiet recal-final-v14 HEAD -- $FILES; then
    echo "ReCal files differ from recal-final-v14:"
    git diff --stat recal-final-v14 HEAD -- $FILES
    exit 1
fi
if ! git diff --quiet HEAD -- recal $A; then
    echo "uncommitted changes to tracked files under recal or $A"
    exit 1
fi
echo "ReCal files identical to recal-final-v14 at $(git rev-parse HEAD)"
