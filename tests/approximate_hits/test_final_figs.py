import json

import pytest

pytest.importorskip("matplotlib")

from simulations.approximate_hits import final_data as D
from simulations.approximate_hits import final_figs as F

CELL = "rc-diffusiondb"


def write_run(root, name, hit=0.4, rec=0.92, budget=0.01, timing=False, code="pq", updates=None, nbatch=12):
    d = root / name
    d.mkdir(parents=True)
    log = []
    for i in range(nbatch):
        log.append(dict(t=1000 * (i + 1), n=1000, served=int(1000 * hit), served_retention_sum=1000 * hit * rec,
                        served_retention_exact_sum=1000 * hit * (rec - 0.05), p=1.0,
                        entries=100, audited_served=30, audited_retention_sum=30 * (rec + 0.01), ex_wall_s=0.5, ex_added=5,
                        ex_evicted=5, charged_bytes=dict(samples=4e6), aux_bytes={}))
    run = dict(args=dict(budget=budget, warmup=2000, target=0.9, core_shell_code=code, bits=4), log=log,
               cost=dict(maint=[dict(repop_cpu_s=1.0)], updates=updates or []),
               maintenance_cpu=dict(ms_per_query=0.4))
    if timing:
        run["timing"] = dict(dt_ms=[2.0, 3.0, 4.0], lat_ms=[10.0, 20.0, 30.0], hit_rate_timed=hit,
                             stage_ms=dict(knn=1.0, balls=0.2, shell=0.4, model=0.0, serve=1.0))
    (d / "ogreedy.json").write_text(json.dumps(run))


def test_parse_run_name():
    assert D.parse_run_name("spacev-aker-0.6_balls30_timed_s0") == ("spacev-aker-0.6", "balls30", True, 0)
    assert D.parse_run_name("medrag-ip-100k_R100_pq_s2") == ("medrag-ip-100k", "R100_pq", False, 2)
    assert D.parse_run_name("bogus_s0") is None


def test_collect_windows_and_tables(tmp_path):
    write_run(tmp_path, f"{CELL}_final_s0", hit=0.4, rec=0.92)
    write_run(tmp_path, f"{CELL}_final_s1", hit=0.5, rec=0.88)
    write_run(tmp_path, f"{CELL}_own_s0", code="sq")
    recs = D.collect(tmp_path)
    assert len(recs) == 3
    low = next(r for r in recs if r["arm"] == "final" and r["seed"] == 1)
    assert low["windows"] == 2 and low["below"] == 2
    high = next(r for r in recs if r["arm"] == "final" and r["seed"] == 0)
    assert abs(high["recall"] - 0.92) < 1e-9 and abs(high["recall_exact"] - 0.87) < 1e-9
    assert high["maint_ms_per_query"] == 0.4
    assert high["below"] == 0 and high["below_exact"] == 2
    F.table_guarantee(recs, tmp_path / "o", arm="final")
    md = (tmp_path / "o" / "table_guarantee.md").read_text()
    assert "45.0%" in md and "0.9000" in md and "2/4" in md
    assert "recall of hits (labels)" in md and "recall of hits (exact ranking)" in md
    F.table_shell_codes(recs, tmp_path / "o")
    md = (tmp_path / "o" / "table_shell_codes.md").read_text()
    assert "| PQ |" in md and "| 4-bit |" in md


def test_overhead_and_update_cost(tmp_path):
    write_run(tmp_path, f"{CELL}_balls30_timed_s0", timing=True)
    write_run(tmp_path, f"{CELL}_upd_s0", updates=[dict(t=1, events=1000, s=2.0, cpu_s=0.5), dict(t=2, events=1000, s=2.0, cpu_s=1.5)])
    recs = D.collect(tmp_path)
    F.table_overhead(recs, tmp_path / "o")
    row = (tmp_path / "o" / "table_overhead.csv").read_text().splitlines()[1].split(",")
    assert row[2] == "3.00" and row[3] == "3.98" and row[-1] == "50.00"
    F.table_update_cost(recs, tmp_path / "o")
    row = (tmp_path / "o" / "table_update_cost.csv").read_text().splitlines()[1].split(",")
    assert row[3:] == ["2", "2000", "2.0", "1000.0"]


def test_perf_records_and_flags(tmp_path):
    write_run(tmp_path, f"{CELL}_final_timed_s0", hit=0.4, timing=True)
    recs = D.collect(tmp_path)
    perf = D.perf_records(recs, {CELL: 40.0})
    assert {r["arm"] for r in perf} == {"none", "ours"}
    perf += [dict(cell=CELL, budget=0.01, arm="node", lat_ms=21.0, qps=130.0)]
    sp = F.speedups(perf, "latency")
    assert sp[CELL][0.01]["ours"] == pytest.approx(2.0) and sp[CELL][0.01]["node"] == pytest.approx(40 / 21)
    rows = F.perf_flags(perf, tmp_path / "o")
    assert rows[0][-1] == "within 10%"
    perf[-1]["lat_ms"] = 19.0
    assert F.perf_flags(perf, tmp_path / "o")[0][-1] == "node wins"


def test_lance_speedups_follow_the_miss_rule():
    base = dict(cell=CELL, budget=0.01, hit=0.5, cache_ms=2.0, normal_ms=100.0)
    rule, sync = F.lance_speedups(dict(base, deep_ms=160.0))
    assert rule == pytest.approx(100 / (2 + 50)) and sync == pytest.approx(100 / (2 + 80))
    rule, sync = F.lance_speedups(dict(base, deep_ms=90.0))
    assert rule == sync


def tiny_tables():
    perf = []
    for b in (0.01, 0.1):
        perf += [dict(cell=CELL, budget=b, arm="none", lat_ms=30.0, qps=100.0),
                 dict(cell=CELL, budget=b, arm="ours", lat_ms=20.0, qps=150.0, hit=0.4),
                 dict(cell=CELL, budget=b, arm="node", lat_ms=25.0, qps=120.0),
                 dict(cell=CELL, budget=b, arm="aker", lat_ms=28.0, qps=105.0)]
    perf += [dict(cell=CELL, budget=0.01, arm="phi", phi=p, lat_ms=30 - 8 * p, qps=100 + 40 * p) for p in (0, 0.5, 1)]
    return perf


def test_figures_write_files(tmp_path):
    out = tmp_path / "o"
    write_run(tmp_path / "runs", f"{CELL}_final_s0")
    write_run(tmp_path / "runs", f"{CELL}_alt_s0", hit=0.3)
    recs = D.collect(tmp_path / "runs")
    perf = tiny_tables()
    base = [dict(cell=CELL, budget=0.01, system="aker", hit=0.2, recall=0.9, ok=True)]
    F.fig_hitrate(recs, base, out, arm="final")
    F.fig_perf(perf, out, "latency")
    F.fig_perf(perf, out, "throughput")
    F.fig_phi(perf, out)
    F.fig_lance([dict(cell=CELL, budget=0.01, hit=0.4, cache_ms=2.0, normal_ms=100.0, deep_ms=150.0)], out)
    F.fig_model(recs, out)
    F.fig_ablation(recs, out, "final")
    F.fig_series(F.series_records(recs), out, "drift", mark_t=5000)
    F.fig_scaling([dict(system="recal", budget=0.01, size=n, hit=0.1) for n in (1e6, 1e7)], out)
    F.fig_tk([dict(kind=k, value=v, cell=CELL, system="recal", hit=0.3, recall=0.9) for k, vs in (("t", (0.8, 0.9)), ("k", (1, 10)))
              for v in vs], out)
    for name in ("hitrate", "latency", "throughput", "phi", "lance", "model", "ablation", "drift", "scaling", "tk"):
        assert (out / f"eval_{name}.pdf").stat().st_size > 0


def test_series_without_windows_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        F.fig_series([], tmp_path, "drift")


def test_windows_keep_short_last_window():
    def block(t, n):
        return dict(t=t, n=n, served=n // 2, served_retention_sum=n // 2 * 0.9, served_retention_exact_sum=n // 2 * 0.8)

    log = [block(1000 * (i + 1), 1000) for i in range(6)] + [block(6500, 500)]
    wins = D.windows(log, dict(warmup=0), size=2000)
    assert [w[0] for w in wins] == [2000, 4000, 6000, 6500]
    assert wins[-1][1] == 0.5 and wins[-1][2] == pytest.approx(0.9)
    assert len(D.windows(log[:6], dict(warmup=0), size=2000)) == 3
