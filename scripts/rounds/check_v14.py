"""Check round after a timed batch: the cache-path speed check, then the DiskANN-alone anchor replay (timed: machine alone)."""
import speed_check_v14
import tpnew


def export(ns, run, dataset, speed_job, anchor_point):
    s, a = {}, {}
    speed_check_v14.export(s, run, speed_job, soft=True)
    tpnew.export(a, run, "anchor", dataset, [anchor_point])

    def cells(ds):
        return [("check-v14", 0.0)] if ds == dataset else []

    def jobs(ds, cell, budget, threads):
        return []

    def post(ds, cell, budget, threads):
        return s["post"](ds, *s["cells"](ds)[0], threads) + a["post"](ds, *a["cells"](ds)[0], threads)

    def expected(ds, cell, budget):
        return s["expected"](ds, *s["cells"](ds)[0]) + a["expected"](ds, *a["cells"](ds)[0])

    ns.update(RUN=run, STOP_ON_FAILURE=True, cells=cells, jobs=jobs, post=post, expected=expected)
