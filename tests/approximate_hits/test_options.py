"""The options added on top of v9 (models, refit, min-neff, bytes accounting, delete rules, insert check, read cost)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx
from simulations.approximate_hits.eval_generalize import fit_linear, fit_logistic, fit_model
from simulations.approximate_hits.threshold_selection import neff_at, select_weighted


def test_fit_linear_recovers_a_linear_target_and_clips():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 7))
    y = 0.5 + 0.1 * X[:, 0] - 0.05 * X[:, 3]
    score = fit_model("linear", X, y)
    assert np.allclose(score(X), y, atol=1e-6)
    far = np.full((1, 7), 100.0)
    assert 0.0 <= score(far)[0] <= 1.0
    assert score.params["coef"].shape == (7,)


def test_fit_linear_weights_move_the_fit():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 7))
    y = (X[:, 0] > 0).astype(float)
    w = np.where(X[:, 0] > 0, 5.0, 1.0)
    assert not np.allclose(fit_model("linear", X, y, w).params["intercept"], fit_model("linear", X, y).params["intercept"])


def test_fit_model_logistic_is_fit_logistic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 7))
    y = (X[:, 0] > 0).astype(float)
    assert np.array_equal(fit_model("logistic", X, y)(X), fit_logistic(X, y)(X))


def test_neff_at_counts_the_tail():
    s = np.array([3.0, 2.0, 1.0, 0.0])
    assert neff_at(s, np.ones(4), 2.0) == pytest.approx(2.0)
    assert neff_at(s, np.ones(4), 9.0) == 0.0


def test_min_neff_zero_is_the_default_and_large_passes_over_everything():
    rng = np.random.default_rng(2)
    s = rng.random(400)
    y = (rng.random(400) < 0.97).astype(float)
    w = np.ones(400)
    grid = np.sort(np.quantile(s, np.linspace(0, 1, 100)))[::-1]
    base = select_weighted(s, y, w, grid, 0.9, 0.05)
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=0.0) == base
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=1e9) is None


def test_batch_log_fields():
    _, res = fx.run_sim("core_static", ["--min-neff", "20"])
    last = res["log"][-1]
    for key in ("n_eff", "lambda_next", "ex_added", "ex_evicted", "ex_vectors_read", "ex_wall_s", "aux_bytes"):
        assert key in last, key
    assert set(last["aux_bytes"]) == {"cand_ids", "scoring_set", "cal_labels", "credits", "total"}
    assert last["aux_bytes"]["total"] == sum(v for k, v in last["aux_bytes"].items() if k != "total")


def test_candidate_vectors_do_not_change_decisions(monkeypatch):
    from simulations.approximate_hits import online_sim as osim

    def without_diagnostics(res):
        return [{k: v for k, v in b.items() if k not in ("aux_bytes", "ex_wall_s")} for b in res["log"]]

    _, new = fx.run_sim("core_static", ["--min-neff", "20"])
    orig = osim.Sim._aux_memory

    def with_candidate_vectors(self, new, sq):
        out = orig(self, new, sq)
        rows = np.asarray(self.D["rank"][np.asarray(new, dtype=np.int64)])[:, :self.a.R].ravel()
        rows = np.unique(rows[rows >= 0])
        n_vec = int((~self.cache.cached[rows]).sum()) if len(rows) else 0
        self._aux_bytes["cand_vectors"] = n_vec * self.D["db"].shape[1] * 4
        return dict(out, cand_vectors=n_vec)

    monkeypatch.setattr(osim.Sim, "_aux_memory", with_candidate_vectors)
    _, old = fx.run_sim("core_static", ["--min-neff", "20"])
    assert "cand_vectors" in old["log"][-1]["aux_bytes"]
    assert without_diagnostics(new) == without_diagnostics(old)


def test_linear_model_and_refit_run():
    _, res = fx.run_sim("core_static", ["--model", "linear", "--refit", "every:2"])
    assert any(e["event"] == "refit" for e in res["events"])
    assert res["log"][-1]["served"] > 0


def test_bytes_accounting_charges_every_component():
    sim, res = fx.run_sim("core_static", ["--memory-accounting", "bytes", "--pool-dtype", "native", "--graph-m", "16"])
    charged = res["log"][-1]["charged_bytes"]
    assert set(charged) >= {"pool", "samples", "centers", "member_lists", "radius_size", "answers", "graph", "center_graph",
                            "repeat_hash", "model"}
    assert charged["graph"] > 0 and charged["center_graph"] > 0
    assert sim.cache.memory() <= sim.M * 1.0001
    assert sim.cache.memory() == pytest.approx(sum(sim.cache.charge_report().values()) / sim.acct.unit)


def test_bytes_accounting_native_needs_bytes():
    with pytest.raises(SystemExit):
        fx.run_sim("core_static", ["--pool-dtype", "native"])


def test_default_delete_rule_keeps_no_lists():
    sim, _ = fx.run_sim("core_update")
    assert sim.cache._lists == {}


@pytest.mark.parametrize("rule", ["shrink", "refill", "requery"])
def test_delete_rules_keep_lists_consistent(rule):
    sim, res = fx.run_sim("core_update", ["--delete-rule", rule])
    cache, pres = sim.cache, sim.D["present"]
    cache.check()
    assert res["cost"]["delete_reads"] >= 0 and "delete_searches" in res["cost"]
    for c, e in cache._lists.items():
        assert pres[e["L"]].all()
        assert len(e["L"]) <= cache.R
        assert e["nb"] <= len(e["L"])
        if rule != "shrink":
            assert e["nb"] <= cache.entries[c]
        assert cache.geo[c] == (e["nb"], len(e["L"]), e["rad"])


def _first_entry(sim):
    c = next(iter(sim.cache.entries))
    return c, sim.cache._lists[c]


def test_shrink_keeps_the_radius_and_adds_nothing():
    sim, _ = fx.run_sim("core_update", ["--delete-rule", "shrink"])
    cache, pres = sim.cache, sim.D["present"]
    c, e = _first_entry(sim)
    rad, nb, ids = e["rad"], e["nb"], e["L"].copy()
    victims = ids[:3]
    pres[victims] = False
    cache.data_changed(victims)
    assert e["rad"] == rad
    assert e["nb"] == nb - 3
    assert set(e["L"].tolist()) == set(ids.tolist()) - set(victims.tolist())


def test_refill_promotes_from_the_list_and_counts_reads():
    sim, _ = fx.run_sim("core_update", ["--delete-rule", "refill"])
    cache, pres = sim.cache, sim.D["present"]
    c, e = _first_entry(sim)
    K, ids = cache.entries[c], e["L"].copy()
    before = cache.update_stats["reads"]
    victims = ids[:2]
    pres[victims] = False
    cache.data_changed(victims)
    assert e["nb"] == min(K, len(ids) - 2)
    assert e["rad"] >= cache._radius_to(c, ids[2]) - 1e-6 or e["nb"] < K
    assert cache.update_stats["reads"] >= before


def test_requery_searches_when_a_ball_falls_below_half():
    sim, _ = fx.run_sim("core_update", ["--delete-rule", "requery"])
    cache, pres = sim.cache, sim.D["present"]
    c, e = _first_entry(sim)
    K, ids = cache.entries[c], e["L"].copy()
    victims = ids[3:]
    pres[victims] = False
    cache.update_stats["searches"] = 0
    cache.data_changed(victims)
    assert cache.update_stats["searches"] >= 1
    assert cache._lists[c]["nb"] > K // 2


def test_non_oracle_rules_need_the_core():
    with pytest.raises(SystemExit):
        fx.run_sim("python_static", ["--delete-rule", "refill"])


def test_center_hnsw_needs_a_delete_rule_other_than_oracle():
    with pytest.raises(SystemExit):
        fx.run_sim("core_update", ["--insert-check", "center-hnsw"])


def test_center_hnsw_counts_checks_and_runs():
    _, res = fx.run_sim("core_update", ["--delete-rule", "refill", "--insert-check", "center-hnsw"])
    assert res["cost"]["center_checks"] > 0


def test_exchange_read_cost_with_a_large_weight_admits_nothing_after_warmup():
    _, base = fx.run_sim("core_static")
    _, res = fx.run_sim("core_static", ["--exchange-read-cost", "1", "--exchange-read-weight", "1e9"])
    assert sum(b["added"] for b in res["og_log"] if "added" in b) <= sum(b["added"] for b in base["og_log"] if "added" in b)
    assert sum(b["ex_added"] for b in res["log"] if "ex_added" in b) == 0


def test_refill_reads_exclude_inserted_vectors():
    sim, _ = fx.run_sim("core_update", ["--delete-rule", "refill"])
    cache, pres = sim.cache, sim.D["present"]
    c, e = _first_entry(sim)
    gone = np.flatnonzero(~pres)
    ins = gone[:1]
    x = sim.D["q"][c]
    sim.D["db"][ins[0]] = x
    pres[ins] = True
    cache.update_stats["reads"] = 0
    cache.data_changed(ins)
    assert ins[0] in cache._lists[c]["L"]
    assert cache.update_stats["reads"] == 0


def test_growth_stays_inside_the_stored_list():
    sim, _ = fx.run_sim("core_update", ["--delete-rule", "refill"])
    cache = sim.cache
    c, e = _first_entry(sim)
    ids = e["L"].copy()
    cache.add(c, 10 ** 6)
    assert cache._lists[c]["nb"] == len(ids)
    assert np.array_equal(cache._lists[c]["L"], ids)
    cache.check()


def test_regrown_entry_does_not_recount_held_vectors():
    sim, _ = fx.run_sim("core_static")
    cache = sim.cache
    c = next(iter(cache.entries))
    before = cache.reads
    cache.add(c, cache.entries[c])
    assert cache.reads == before


def test_center_hnsw_labels_the_estimated_graph_distances():
    _, res = fx.run_sim("core_update", ["--delete-rule", "refill", "--insert-check", "center-hnsw"])
    assert res["cost"]["center_graph_distances_est"] > 0


def test_ef2_auto_without_a_graph_is_refused():
    with pytest.raises(SystemExit, match="core-ef1"):
        fx.run_sim("core_static", ["--core-ef1", "0"])


def test_saved_state_holds_the_shell_sample_and_rebuilds_the_core(tmp_path):
    from simulations.approximate_hits import tune_core

    path = tmp_path / "state.npz"
    sim, _ = fx.run_sim("core_static", ["--max-queries", "2000", "--save-state", str(path)])
    st = dict(np.load(path))
    assert len(st["samp_ids"]) > 0 and st["sv"].shape == (len(st["samp_ids"]), fx.DIM)
    assert st["entry_samp"].max() < len(st["samp_ids"])
    core = tune_core.core_from_state(sim.D["db"], sim.D["q"], st, 10, threads=1)
    xs = np.ascontiguousarray(sim.D["q"][st["test_q"][:300]], dtype=np.float32)
    lam = float(st["lam"])
    exact = np.asarray(core.lookup_batch(xs, lam, 0, 0)[1]) >= lam
    graph = np.asarray(core.lookup_batch(xs, lam, 512, 0)[1]) >= lam
    assert (exact == graph).mean() > 0.97 and exact.any()


def test_saved_state_under_bytes_accounting_rebuilds_at_a_small_graph_m(tmp_path):
    from simulations.approximate_hits import tune_core

    path = tmp_path / "state.npz"
    sim, _ = fx.run_sim("core_static", ["--max-queries", "2000", "--memory-accounting", "bytes", "--graph-m", "8",
                                        "--save-state", str(path)])
    st = dict(np.load(path))
    assert len(st["cached_ids"]) > 0 and len(st["samp_ids"]) > 0
    core = tune_core.core_from_state(sim.D["db"], sim.D["q"], st, 10, threads=1, graph_m=8)
    assert core.n_cached() == len(st["cached_ids"])


def test_timed_run_under_bytes_accounting_with_every_shell_scope(tmp_path):
    lat = tmp_path / "lat.npy"
    np.save(lat, np.full(500, 0.02))
    _, res = fx.run_sim("core_static", ["--max-queries", "1500", "--memory-accounting", "bytes", "--graph-m", "16",
                                        "--shell-scope", "all", "--timing-compose", str(lat), "--timing-every", "10"])
    cache = res["timing"]["cache"]
    assert res["timing"]["n_timed"] > 0 and cache["mean_ms"] > 0 and len(res["timing"]["dt_ms"]) == res["timing"]["n_timed"]


def test_update_stream_under_bytes_accounting_with_every_shell_scope_and_center_check():
    _, res = fx.run_sim("core_update", ["--memory-accounting", "bytes", "--graph-m", "16", "--shell-scope", "all",
                                        "--delete-rule", "refill", "--insert-check", "center-hnsw"])
    assert res["log"][-1]["charged_bytes"] and res["cost"]["delete_reads"] >= 0


def test_final_preset_sets_the_frozen_options():
    from simulations.approximate_hits.online_sim import make_parser

    args = make_parser().parse_args(["--preset", "final"] + fx.CELL)
    assert (args.shell_balls, args.model, args.graph_m, args.delete_rule, args.insert_check) == (30, "logistic", 16, "refill", "center-hnsw")
    assert (args.memory_accounting, args.pool_dtype, args.min_neff, args.refit, args.exchange_read_cost) == ("bytes", "native", 100.0, "none", 0)
    assert args.cal_labels == "serve" and args.shell_scope == "balls" and args.target == 0.9


def test_final_preset_uses_pq_shells_and_auto_miss_fetch():
    from simulations.approximate_hits.online_sim import make_parser

    args = make_parser().parse_args(["--preset", "final"] + fx.CELL)
    assert (args.core_shell_code, args.f, args.miss_fetch) == ("pq", 0.99, "auto")


def test_final_is_the_default_preset():
    from simulations.approximate_hits.online_sim import make_parser
    from simulations.approximate_hits.presets import FINAL
    args = vars(make_parser().parse_args([]))
    assert args["preset"] == "final" and all(args[k] == v for k, v in FINAL.items())
    assert args["R"] == 100 and args["max_ball_k"] == 50
    legacy = vars(make_parser().parse_args(["--preset", "v9"]))
    assert legacy["graph_m"] != FINAL["graph_m"]


def test_run_command_is_independent_of_the_default_preset():
    from simulations.approximate_hits.rerun_cmd import command
    from simulations.approximate_hits.online_sim import make_parser
    base = vars(make_parser().parse_args(["--preset", "v9"]))
    cmd = command(base)
    assert "--preset none" in cmd
    import shlex
    toks = shlex.split(cmd.split("online_sim.py", 1)[1])
    assert vars(make_parser().parse_args(toks))["debt_auto"] == base["debt_auto"]
