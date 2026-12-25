"""Option presets for online_sim.py. final is the default. v9 is the legacy design (DESIGN.md): every option that defines it, so a run
does not depend on the argument list of an earlier result file. Cell options (prep, stream, budget, R, max_ball_k, core_ef1,
seed, backend and timing options) are not part of a preset."""

V9 = {
    "method": "ogreedy",
    "cache_impl": "core",
    "k": 10,
    "target": 0.9,
    "delta": 0.05,
    "label": "served",
    "bits": 4,
    "f": 0.85,
    "batch": 1000,
    "cal_span": 20000,
    "cal_labels": "serve",
    "start": "fit",
    "shell_scope": "balls",
    "shell_balls": 10,
    "shell_range": "robust",
    "core_ball_mode": "fit-m",
    "core_ball_m": 64,
    "core_ball_ef": 64,
    "core_ball_scan_below": 1000,
    "core_repeat_fast": True,
    "core_insert_ef": 200,
    "core_ef2": 2048,
    "core_ef2_auto": 0.99,
    "core_ef2_auto_n": 200,
    "core_ef2_auto_every": 10,
    "detect": [],
    "audit_rate": 0.1,
    "audit_target": 30,
    "debt_budget": 60.0,
    "debt_auto": True,
    "debt_auto_rule": "var",
    "debt_ref_sd": 0.163,
    "debt_max_aim": 0.99,
    "og_repop": "exchange",
    "og_cand_audits": False,
    "og_credit_mode": "split",
    "og_credit_age": True,
    "og_evict": "utility",
    "og_admit_all": 20,
    "og_admit_noevict": True,
    "mini_cache_share": 0.0,
}

# The frozen choices of rounds r01 to r03: charged bytes, the native pool, a graph M of 16, the intruder count over 30 balls,
# the logistic hit model with min-neff 100, refill deletes and the center graph for inserts. Shell samples are the backend's
# PQ codes (a 4-byte id per sample, ball share 0.99; r09). Misses fetch their deep list synchronously when the backend's deep
# query costs no more than its normal one and in the background otherwise (miss_fetch.py).
FINAL = dict(V9, memory_accounting="bytes", pool_dtype="native", graph_m=16, center_graph_m=16, shell_balls=30,
             min_neff=100.0, refit="none", exchange_read_cost=0, cal_labels="serve",
             delete_rule="refill", insert_check="center-hnsw", core_shell_code="pq", f=0.99, miss_fetch="auto")

# final-v6: final plus the abstention restart and sequential graph builds (runs reproduce each other; the parallel builds do not).
# R and the largest ball come from deep_rule.py (cell options, not preset options).
FINAL_V6 = dict(FINAL, abstain_restart=True, core_seq_build=True)

PRESETS = {"v9": V9, "final": FINAL, "final-v6": FINAL_V6}


def as_sets(name):
    """The preset as `--set key=value` strings for rerun_cmd.py (an empty list is `[]`)."""
    out = []
    for k, v in PRESETS[name].items():
        out.append(f"{k}=[]" if v == [] else f"{k}={v}")
    return out
