"""u202a-v14-anchor-replay-spacev: spacev throughput anchor (0.6, 0.003) then the ReCal-only replay of 0.99 at 3% on the u203 recording"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

RUN = "u202a-v14-anchor-replay-spacev"
ANCHOR, REPLAY = {}, {}
tpnew.export(ANCHOR, RUN, 'anchor', 'spacev', [('spacev-aker-0.6', '0.003')], anchor_run=None)
tpnew.export(REPLAY, RUN, 'replay', 'spacev', [('spacev-aker-0.99', '0.03')], anchor_run='u180-throughput-listcheck-spacev', only=('ours',))


def cells(ds):
    return ANCHOR['cells'](ds) + REPLAY['cells'](ds)


def _part(ds, cell, budget):
    return ANCHOR if (cell, budget) in ANCHOR['cells'](ds) else REPLAY


def jobs(ds, cell, budget, threads):
    return _part(ds, cell, budget)['jobs'](ds, cell, budget, threads)


def post(ds, cell, budget, threads):
    return _part(ds, cell, budget)['post'](ds, cell, budget, threads)


def expected(ds, cell, budget):
    return _part(ds, cell, budget)['expected'](ds, cell, budget)


STOP_ON_FAILURE = True
