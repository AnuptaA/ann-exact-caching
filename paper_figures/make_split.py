"""Records data/split_seed0.json: the memory-split points (hit rate and latency), seed 0, with their source runs.

Run with RECAL_SOURCE=bucket and RECAL_BUCKET set. New points are computed from the run's timing block:
latency = mean cache-path time + (1 - hit) x DiskANN's deep-list mean, speedup = top-10 mean / latency,
with one pair of DiskANN times per workload (p01e base run), as in the headline latency.
Points without a new run keep their previous values and are marked "old" or "waiting".
"""
import csv
import json
from pathlib import Path

import data_v2 as D
from preview_common import ORDER
import paper_figs_ours_v2 as F  # noqa: E402
import preview_b as B  # noqa: E402

HERE = Path(__file__).resolve().parent
LAION_SPLIT = HERE / "data" / "laion_split.csv"
SHARES = (0.25, 0.5, 0.75, 1.0)
U146, U163, U213 = "u146-recal-state-timed-spacev", "u163-recal-state-timed-laion-split", "u213-v14-timed-laion"
U235, U219B = "u235-v14-timed-triviaqa2-b3", "u219b-v14-timed-triviaqa-b1-retry"
U251M, U250M = "u251m-v14-timed-medrag-ruleb-shares", "u250m-v14-timed-medrag-shares"
DS_DIR = {"spacev": "spacev", "triviaqa": "triviaqa", "laion": "laion", "medrag": "medrag"}


def run_name(cell, share, budget=None):
    budget = D.SWEEP_B[cell] if budget is None else budget
    return f"{cell}_b{budget:g}_ours" if share == 1.0 else f"{cell}_b{budget:g}_phi{share:g}_ours"


def new_source(cell, share):
    """(round, instance) of the new run of a point, None when there is none"""
    if cell in ("spacev-aker-0.6", "spacev-aker-0.99"):
        if cell == "spacev-aker-0.6" and share == 0.25:
            return None
        return U146, "spacev"
    if cell == "triviaqa-ip-0.6":
        return (U219B, "triviaqa") if share == 1.0 else (U235, "triviaqa2")
    if cell == "triviaqa-ip-0.99":
        return (U235, "triviaqa2") if share == 0.5 else None
    if cell == "rc-diffusiondb":
        return (U163, "laion") if share == 0.25 else (U213, "laion")
    if cell == "medrag-ip-100k":
        return (D.U157, "medrag") if share == 1.0 else (U251M, "medrag")
    return None


def basis(ds, cell):
    if cell == "medrag-ip-100k":
        pre = f"{D.P}{D.U157}/medrag/{cell}_base_ref/"
        return dict(alone_top10_ms=D._mean_ms(pre + "backend_s50_lat.npy"), deep_list_ms=D._mean_ms(pre + "backend_deep_lat.npy"),
                    source=f"{D.U157}/medrag/{cell}_base_ref")
    L, Ld = D.alone_latency(ds, cell)
    return dict(alone_top10_ms=L, deep_list_ms=Ld, source=f"p01e-latency/{ds}/{cell}_base")


def timed_point(rnd, inst, run, bas, status):
    d = D.jget(f"{D.P}{rnd}/{inst}/{run}/ogreedy.json")
    dt, hit = D.timing_means(d["timing"])
    latency = dt + (1 - hit) * bas["deep_list_ms"]
    return dict(status=status, seed=d["args"].get("seed"), source=f"{rnd}/{inst}/{run}", hit=hit, cache_path_ms=dt,
                latency_ms=latency, speedup=bas["alone_top10_ms"] / latency)


def new_point(ds, cell, share, bas, budget=None):
    rnd, inst = new_source(cell, share)
    return timed_point(rnd, inst, run_name(cell, share, budget), bas, "final")


def held_full(ds, cell, b):
    """previous headline ReCal latency of a workload at the split budget, with its own DiskANN pair"""
    st = D.LAT_STATE.get((cell, b))
    if st and st[2] == "session":
        pre = f"{D.P}{st[0]}/{st[1]}/"
        alone = D._mean_ms(f"{pre}{cell}_base_ref/backend_s50_lat.npy")
        deep = D._mean_ms(f"{pre}{cell}_base_ref/backend_deep_lat.npy")
        key = f"{pre}{cell}_b{b:g}_ours/ogreedy.json"
        d = D.jget(key)
    else:
        alone, deep = D.alone_latency(ds, cell)
        new = [f"{D.P}{st[0]}/{st[1]}/{cell}_b{b:g}_ours/ogreedy.json"] if st else []
        key = next(k for k in (*new, *D._timed_key(cell, b)) if D.jget(k))
        d = D.jget(key)
    stats = D._timing_stats(d, deep)
    return dict(status="old", seed=0, source=key.replace(D.P, "").rsplit("/", 1)[0], hit=stats["hit"], cache_path_ms=stats["dt"],
                latency_ms=stats["mean"], speedup=alone / stats["mean"])


def old_point(ds, cell, share, bas):
    """previous value of a point (before the seed-0 state-counted runs); speedup on the basis of that figure"""
    b = D.SWEEP_B[cell]
    sp = F.split_points(ds, cell, b)
    rr = D.LAT13[cell][0]
    key = f"{D.P}{rr[0]}/{rr[1]}/{cell}_b{b:g}_phi{share:g}_ours/ogreedy.json"
    if share == 1.0:
        return held_full(ds, cell, b)
    v = sp.get(share)
    if not v or v[0] is None:
        return None
    d = D.jget(key)
    dt, hit = D.timing_means(d["timing"]) if d else (None, None)
    return dict(status="old", seed=0, source=key.replace(D.P, "").rsplit("/", 1)[0], hit=hit, cache_path_ms=dt,
                latency_ms=bas["alone_top10_ms"] / v[0], speedup=v[0])


def points_1pct():
    out, bases = [], {}
    for name, cell, ds in ORDER:
        bas = basis(ds, cell)
        bases[cell] = bas
        for share in SHARES:
            pt = dict(workload=name, cell=cell, budget=D.SWEEP_B[cell], share=share)
            if new_source(cell, share):
                pt.update(new_point(ds, cell, share, bas))
                if cell == "medrag-ip-100k":
                    pt["state_rule"] = "B"
                    if share < 1.0:
                        node = D._mean_ms(f"{D.P}{U250M}/medrag/{cell}_b0.001_phi{share:g}_node/backend_s50_lat.npy")
                        pt["node_arm_speedup"] = bas["alone_top10_ms"] / node
            elif cell == "spacev-aker-0.6" and share == 0.25:
                pt.update(status="marker", note="ReCal's state exceeds the share")
            elif cell == "triviaqa-ip-0.99" and share != 1.0:
                pt.update(status="waiting", note="no value yet")
            else:
                old = old_point(ds, cell, share, bas)
                pt.update(old if old else dict(status="waiting", note="no value yet"))
            if cell == "triviaqa-ip-0.99" and share == 1.0:
                head = D.jget(D.head_key(cell, D.SWEEP_B[cell], 0)[0])
                pt["hit"] = D.log_stats(head["log"])["hit"]
                pt["hit_source"] = D.head_key(cell, D.SWEEP_B[cell], 0)[0].replace(D.P, "").rsplit("/", 1)[0]
                pt["note"] = "hit from the counted headline run; latency from the previous timed run"
            if pt.get("status") == "old" and ds != "spacev" and 0.0 < share < 1.0:
                fr = B.state_fraction(cell, share)
                pt["state_not_counted"] = bool(fr is not None and fr > 0.05)
            out.append(pt)
        node = D.node_latency(ds, cell, D.SWEEP_B[cell])
        st = D.LAT_STATE.get((cell, D.SWEEP_B[cell]))
        if st and st[2] == "session" and cell != "rc-diffusiondb":
            alone = D._mean_ms(f"{D.P}{st[0]}/{st[1]}/{cell}_base_ref/backend_s50_lat.npy")
            out.append(dict(workload=name, cell=cell, budget=D.SWEEP_B[cell], share=0.0, status="old", seed=0,
                            source="node cache only", speedup=alone / node, latency_ms=node))
    return out, bases


def medrag_records(bas):
    """earlier timed ReCal points at the MedRAG shares (state rule A), kept as records"""
    cell = "medrag-ip-100k"
    out = []
    for rnd, shares in ((D.U209, (0.25, 0.5, 0.75)), (U250M, (0.75,))):
        for share in shares:
            pt = timed_point(rnd, "medrag", run_name(cell, share), bas, "record")
            out.append(dict(workload="MedRAG", cell=cell, budget=D.SWEEP_B[cell], share=share, state_rule="A", **pt))
    return out


def laion_csv_points():
    rows = list(csv.DictReader(open(LAION_SPLIT)))
    out = []
    for budget in (0.01, 0.1):
        sub = [r for r in rows if float(r["budget"]) == budget]
        alone = next(float(r["node_ms"]) for r in sub if float(r["share"]) == 1.0)
        for r in sub:
            share = float(r["share"])
            ms = float(r["node_ms"]) if share == 0.0 else float(r["recal_ms"])
            if budget == 0.01 and share != 0.0:
                continue
            if budget == 0.1 and share == 1.0:
                out.append(dict(workload="LAION", cell="rc-diffusiondb", budget=budget, share=share,
                                **new_point("laion", "rc-diffusiondb", share, basis("laion", "rc-diffusiondb"), budget)))
                continue
            out.append(dict(workload="LAION", cell="rc-diffusiondb", budget=budget, share=share, status="old", seed=0,
                            source="data/laion_split.csv", latency_ms=ms, speedup=alone / ms,
                            hit=float(r["hit"]) if r["hit"] else None))
    return out


def main():
    pts, bases = points_1pct()
    pts += laion_csv_points()
    records = medrag_records(bases["medrag-ip-100k"])
    doc = dict(seed=0, note=("Misses are charged DiskANN's own time (deep-list mean, p01e base run; MedRAG: the u157 base_ref run), one pair per workload. "
                             "Latency = cache-path mean + (1 - hit) x deep-list mean; speedup = top-10 mean / latency. "
                             "Status: final = new seed-0 run, old = previous value, waiting = no value, "
                             "marker = state exceeds the share, record = kept for reference, not plotted. "
                             "MedRAG budgets (shares and full share) count ReCal's state by the worst-case batch: per-part "
                             "maximum plus one worst-case batch, floored, margin 0.10 (rule B); the records (u209, u250m 3/4) "
                             "use the logged-state rule (A). node_arm_speedup is DiskANN "
                             "with the node cache of the same share (u250m), on the same basis."),
               basis=bases, points=pts, records=records)
    (HERE / "data" / "split_seed0.json").write_text(json.dumps(doc, indent=1) + "\n")
    for p in pts:
        print(p["workload"], p["budget"], p["share"], p["status"], f"{p.get('speedup') or 0:.3f}", p.get("hit"))


if __name__ == "__main__":
    main()
