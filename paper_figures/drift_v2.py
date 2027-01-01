"""Per-batch drift series: v13 ReCal drift runs, earlier baseline runs (stand)."""
import numpy as np

import data as D

P = D.P
CELLS = [
    ("SPACEV, Zipf 0.6", "spacev-aker-0.6"),
    ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6"),
    ("LAION-Prompts", "rc-diffusiondb"),
    ("MedRAG-Zipf", "medrag-ip-100k"),
]
RECAL = {
    "spacev-aker-0.6": ("p99zzs2-v6-spacev-drift-replay/spacev/spacev-aker-0.6_drift_{v}_timed_s0/ogreedy.json"),
    "triviaqa-ip-0.6": ("u211-v14-untimed-medrag/triviaqa-medrag/triviaqa-ip-0.6_drift_{v}_s0/ogreedy.json"),
    "rc-diffusiondb": ("u217-v14-untimed-laion/laion/rc-diffusiondb_drift_{v}_s0/ogreedy.json"),
    "medrag-ip-100k": ("p9zzm6-drift-v13/medrag/medrag-ip-100k_drift_{v}_s0/ogreedy.json"),
}
DEBT_V13 = {"spacev-aker-0.6": "pbc3-v13-spacev-multishift/spacev/spacev-aker-0.6_b0.01_multishift_s0/ogreedy.json"}
BASE = {
    "spacev-aker-0.6": "p16c-aker-timed/spacev/spacev-aker-0.6_b0.01_{m}_timed_multishift/out/aker.json",
    "triviaqa-ip-0.6": "p03-aker/triviaqa2/triviaqa-ip-0.6_b0.01_{m}_untimed_shift/out/aker.json",
    "rc-diffusiondb": "p03-aker/laion/rc-diffusiondb_b0.01_{m}_timed_shift/out/aker.json",
    "medrag-ip-100k": "pbc7b-aker-budget-rerun/medrag/medrag-ip-100k_b0.001_shift_rerun_timed/{m}/out/aker.json",
}
QV = {
    "spacev-aker-0.6": "t10-spacev-drift-qv-new/spacev/spacev-aker-0.6_qvcache_timed/runs/qv.perq.npz",
    "triviaqa-ip-0.6": "p12-drift/triviaqa-medrag/triviaqa-ip-0.6_qvcache_drift/runs/qv.perq.npz",
    "rc-diffusiondb": "p12-drift/laion/rc-diffusiondb_qvcache_drift/runs/qv.perq.npz",
    "medrag-ip-100k": "p12-drift/medrag/medrag-ip-100k_qvcache_timed/runs/qv.perq.npz",
}
ORACLE = {"triviaqa-ip-0.6": "u211-v14-untimed-medrag/triviaqa-medrag/triviaqa-ip-0.6_oracle{k}_s0/ogreedy.json",
          "rc-diffusiondb": "u217-v14-untimed-laion/laion/rc-diffusiondb_oracle{k}_s0/ogreedy.json",
          "medrag-ip-100k": "p9zzm6-drift-v13/medrag/medrag-ip-100k_oracle{k}_s0/ogreedy.json"}
# state-charged reruns (seed 0) for cells whose state is over 5% of the budget: SPACEV u144, MedRAG drift u103;
# MedRAG oracles A/B (1.8-2.6%) keep the original runs
STATE = {"spacev-aker-0.6": {"debt": "u144-recal-state-spacev-drift3/spacev/spacev-aker-0.6_drift_debt_timed_s0/ogreedy.json",
                             "none": "u144-recal-state-spacev-drift3/spacev/spacev-aker-0.6_drift_none_timed_s0/ogreedy.json"},
         "medrag-ip-100k": {"debt": "u103-recal-state-medrag-drift/medrag/medrag-ip-100k_drift_debt_s0/ogreedy.json",
                            "none": "u103-recal-state-medrag-drift/medrag/medrag-ip-100k_drift_none_s0/ogreedy.json"}}
REPLAY = {"spacev-aker-0.6": "p99zzs2-v6-spacev-drift-replay/spacev/spacev-aker-0.6_replay/replay.json"}
REPLAY_QV = {"spacev-aker-0.6": "t10-spacev-drift-qv-new/spacev/spacev-aker-0.6_replay/replay.json"}


def from_log(log):
    t = np.array([e["t"] for e in log], float)
    n = np.array([e["n"] for e in log], float)
    sv = np.array([e["served"] for e in log], float)
    rs = np.array([e["served_retention_sum"] for e in log], float)
    ret = np.where(sv > 0, rs / np.maximum(sv, 1), np.nan)
    return dict(t=t, hit=sv / np.maximum(n, 1), ret=ret, n=n, sv=sv, rs=rs)


def from_perq(key, t, n):
    if D.SOURCE == "snapshot":
        e = D.snap()["perq"][P + key]
        assert e["t"] == [float(x) for x in t] and e["n"] == [float(x) for x in n]
        return dict(t=t, n=n, **{k: np.array(e[k]) for k in ("hit", "ret", "sv", "rs")})
    z = np.load(D.fetch(P + key))
    hits, ret = z["hits"].astype(bool), z["ret"].astype(float)
    h, r, sv, rs = [], [], [], []
    for ti, ni in zip(t.astype(int), n.astype(int)):
        sl = slice(max(ti - ni, 0), ti)
        hh = hits[sl]
        h.append(hh.mean() if len(hh) else np.nan)
        r.append(ret[sl][hh].mean() if hh.any() else np.nan)
        sv.append(float(hh.sum()))
        rs.append(float(ret[sl][hh].sum()))
    return dict(t=t, hit=np.array(h), ret=np.array(r), n=n, sv=np.array(sv), rs=np.array(rs))


def windowed(v, size=5000):
    """Recall of hits per window of `size` queries, as check_round.windows: a window closes once it holds at least
    `size` queries, the last one may be shorter, windows without hits are dropped. Returns (end t, recall, queries)."""
    out, cur = [], [0.0, 0.0, 0.0]
    for t, n, sv, rs in zip(v["t"], v["n"], v["sv"], v["rs"]):
        cur[0] += n
        cur[1] += sv
        cur[2] += rs
        if cur[0] >= size:
            out.append((t, cur[2] / cur[1] if cur[1] else np.nan, cur[0]))
            cur = [0.0, 0.0, 0.0]
    if cur[0]:
        out.append((v["t"][-1], cur[2] / cur[1] if cur[1] else np.nan, cur[0]))
    return [w for w in out if not np.isnan(w[1])]


def series(cell):
    st = STATE.get(cell, {})
    rd = D._rj(f"drift {cell} debt", P + st.get("debt", DEBT_V13.get(cell, RECAL[cell].format(v="debt"))))
    out = {"recal": from_log(rd["log"])}
    starts = rd["phase_starts"]
    rn = D._rj(f"drift {cell} none", P + st.get("none", RECAL[cell].format(v="none")))
    if rn:
        out["recal_none"] = from_log(rn["log"])
    for key, m in (("aker", "aker"), ("prox", "prox")):
        d = D.jget(P + BASE[cell].format(m=m))
        if d:
            out[key] = from_log(d["log"])
    out["qvcache"] = from_perq(QV[cell], out["recal"]["t"], out["recal"]["n"])
    oracle = {}
    if cell in ORACLE:
        for k in "AB":
            d = D._rj(f"drift {cell} oracle{k}", P + st.get(k, ORACLE[cell].format(k=k)))
            if d:
                oracle[k] = from_log(d["log"])
    rep = None
    if cell in REPLAY:
        rep = {x["arm"]: x for x in D.jget(P + REPLAY[cell])}
        if cell in REPLAY_QV:
            rep.update({x["arm"]: x for x in D.jget(P + REPLAY_QV[cell])})
    return out, starts, oracle, rep
