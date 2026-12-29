"""Steps and summary for a cell timed with every method in one session (DiskANN alone, node cache, ReCal, Aker, Proximity+, QVCache).

Misses of the baselines are charged the session's DiskANN-alone mean: latency = mean(dt_ms) + (1 - mean(hit)) * alone_ms."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
QV_RUNNER = "scripts/rounds/qv_retime.py"
REPLAY_RUNNER = "scripts/rounds/replay_present.py"


def aker_out(root: Path, cell: str, budget: float, mode: str) -> Path:
    return root / f"{cell}_b{budget:g}_{mode}_timed" / "out"


def aker_step(py: str, root: Path, cell: str, budget: float, mode: str) -> tuple:
    out = aker_out(root, cell, budget, mode)
    cmd = f"{py} scripts/rounds/baseline_settings.py timed-aker {mode} {cell} {budget:g} 0.9 10 {out} trace"
    return (f"{cell}_b{budget:g}_{mode}_timed", cmd, str(out / "aker.json"), [])


def qv_out(root: Path, cell: str, budget: float) -> Path:
    return root / f"{cell}_b{budget:g}_qvcache_timed" / "timed.json"


def qv_step(py: str, root: Path, cell: str, budget: float, tag: str, source_res: str | None = None) -> tuple:
    out = qv_out(root, cell, budget)
    cmd = f"{py} {QV_RUNNER} --cell {cell} --budget {budget:g} --dest qvcache_det_diskann_{tag} --out {out}"
    if source_res:
        cmd += f" --source-res {source_res}"
    return (f"{cell}_b{budget:g}_qvcache_timed", cmd, str(out), [])


def replay_step(py: str, drv_cmd: str, name: str, out: Path) -> tuple:
    return (name, f"{py} {REPLAY_RUNNER} {drv_cmd}", str(out), [])


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def alone_ms(folder: Path):
    r = load(folder / "backend_s50.json")
    return r["backend"]["mean_ms"] if r else None


def timing(path: Path):
    r = load(path)
    return r.get("timing") if r else None


def composed(path: Path, base_ms: float):
    t = timing(path)
    if not t or "dt_ms" not in t:
        return None
    hit = float(np.mean(t["hit"]))
    return float(np.mean(t["dt_ms"])) + (1.0 - hit) * base_ms, hit


def reference_ms(root: Path, cell: str, budgets, base_name: str) -> dict:
    base = alone_ms(root / base_name)
    out = {"DiskANN alone": (base, None)}
    for b in budgets:
        node = alone_ms(root / f"{cell}_b{b:g}_node")
        recal = timing(root / f"{cell}_b{b:g}_ours" / "ogreedy.json")
        row = {"node cache": (node, None)}
        if recal:
            row["ReCal"] = (float(np.mean(recal["lat_ms"])), float(np.mean(recal["hit"])))
        for label, path in (("Aker", aker_out(root, cell, b, "aker") / "aker.json"),
                            ("Proximity+", aker_out(root, cell, b, "prox") / "aker.json"),
                            ("QVCache", qv_out(root, cell, b))):
            res = composed(path, base) if base is not None else None
            if res:
                row[label] = res
        out[b] = row
    return out


def summarize(root: Path, cell: str, budgets, base_name: str, out: Path) -> None:
    res = reference_ms(root, cell, budgets, base_name)
    base = res["DiskANN alone"][0]
    record = {"DiskANN alone": base}
    print(f"TIMED CELL: {cell} DiskANN alone {base:.3f} ms")
    for b in budgets:
        row = res[b]
        record[f"{b:g}"] = {k: {"ms": v[0], "hit": v[1]} for k, v in row.items()}
        line = " ".join(f"{k} {v[0]:.3f}" + (f" (hit {v[1]:.3f})" if v[1] is not None else "") for k, v in row.items())
        print(f"TIMED CELL: {cell} budget {b:g}: {line}")
        if "ReCal" in row:
            rest = {k: v[0] for k, v in row.items() if k != "ReCal"} | {"DiskANN alone": base}
            best = min(rest, key=rest.get)
            print(f"TIMED CELL: {cell} budget {b:g}: ReCal {row['ReCal'][0]:.3f} ms, best other {best} {rest[best]:.3f} ms, "
                  f"x {rest[best] / row['ReCal'][0]:.3f}; vs DiskANN alone x {base / row['ReCal'][0]:.3f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    root, cell, base_name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    summarize(root, cell, [float(x) for x in sys.argv[5:]], base_name, out)
