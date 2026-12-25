import json
import pytest
pytest.importorskip("simulations.approximate_hits.online_sim")
import phase234lib as lib
common = lib.common
from test_v6_spacev_rounds import repo  # noqa

NEW = ["p99zzsa-v13-headline099", "p99zzsb-v13-newbudgets099", "p99zzsc-v13-tsweep099", "p99zzsd-v13-ablations099",
       "p99zzse-v13-oracle099", "p99zzsf-v13-sensitivity099", "p99zzsg-v13-latency099-newbudgets"]


def test_dump(repo):
    out = {}
    for rnd in NEW:
        run = lib.load_jobs(rnd)
        names, cells = [], set()
        for ds in ("spacev", "triviaqa", "laion", "medrag"):
            for cell, b in run.cells(ds):
                cells.add((ds, cell))
                names += [n for n, _ in run.jobs(ds, cell, b, 8)]
                if hasattr(run, "post"):
                    names += [s[0] for s in run.post(ds, cell, b, 8)]
        out[rnd] = {"names": sorted(set(names)), "cells": sorted(map(list, cells))}
    open("/private/tmp/claude-501/s/020975994081/scratchpad/new099.json", "w").write(json.dumps(out))
