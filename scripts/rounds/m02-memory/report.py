#!/usr/bin/env python3
"""Memory table of round m02-memory: for one cell, each system's measured memory against the bytes its sizing charges and against the
logical bytes of the structures as the implementation stores them. Reads the round's step folders, writes memory_table.json / .md /
.csv; proposes no constants (the rule is logical bytes, vectors at native precision, for every system).

  python scripts/rounds/m02-memory/report.py RUN_DIR CELL BUDGET --out DIR [--geometry N_DB,DIM,COORD_BYTES]

Measured = anonymous memory at the end of the stream (and at the end of the warm-up) minus the same process before the cache exists
(mem_probe.py); the memory-mapped database and answer files are file-backed and excluded. charged = the audited model of
baseline_settings.py (native-precision vectors); stored = the same model with the float32 vectors Aker and QVCache really hold;
unexplained = the share of the measurement that the stored model does not account for (allocator slack, growth capacity,
library baselines, harness state)."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import aker_bytes

KB = 1024
STORED_COORD = 4


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def by_label(snaps):
    return {s["label"]: s for s in snaps or []}


def anon(snap):
    return snap["anon_kb"] * KB if snap and "anon_kb" in snap else None


def delta(snaps, label, base="before_create"):
    a, b = anon(snaps.get(label)), anon(snaps.get(base))
    return None if a is None or b is None else a - b


def ratio(measured, charged):
    return None if measured is None or not charged else measured / charged


def mb(x):
    return None if x is None else round(x / 1e6, 2)


def unexplained(measured, stored):
    return None if not measured or stored is None else round(1 - stored / measured, 3)


def aker_row(system, snaps, n_db, d, coord, k=10):
    snaps = by_label(snaps)
    if not snaps:
        return dict(system=system, note="no measurement")
    slots = snaps["before_create"]["pool_slots"]
    end, warm = delta(snaps, "end"), delta(snaps, "warmup_end")
    status = snaps.get("end", {}).get("status", "")
    try:
        counts = aker_bytes.parse_status(status)
    except ValueError:
        return dict(system=system, config=f"pool {slots} slots", measured_mb=mb(end), note="end status lacks entry counts")
    with_aliases = system == "aker"
    charged = aker_bytes.bytes_of(counts, d, coord, k, with_aliases)
    stored = aker_bytes.bytes_of(counts, d, STORED_COORD, k, with_aliases)
    objects = counts["pool_inserted"]
    return dict(system=system, config=f"pool {slots} slots, {objects} objects, {counts['physical']} entries, {counts['virtual']} aliases",
                charged_mb=mb(charged), stored_mb=mb(stored), measured_mb=mb(end), measured_warmup_mb=mb(warm),
                ratio=ratio(end, charged), ratio_stored=ratio(end, stored), ratio_warmup=ratio(warm, charged),
                library_total_mb=snaps.get("end", {}).get("library_mb"),
                per_object_measured=None if end is None else round(end / max(objects, 1), 1),
                per_object_charged=round(charged / max(objects, 1), 1), per_object_stored=round(stored / max(objects, 1), 1),
                unexplained_share=unexplained(end, stored))


def qv_row(system, snaps, d, coord, regions=None):
    snaps = by_label(snaps)
    if not snaps:
        return dict(system=system, note="no measurement")
    init = snaps["after_init"]
    cap, vectors = init["capacity"], snaps["end"]["vectors"]
    dims = int(re.search(r"r(\d+)x\d+", system).group(1))
    regions = regions or bs.QV_REGIONS_ALLOWANCE
    charged = cap * bs.qv_point_bytes(d, coord) + bs.qv_fixed_bytes(d, dims, regions)
    stored = cap * bs.qv_point_bytes(d, STORED_COORD) + bs.qv_fixed_bytes(d, dims, regions)
    end, warm, created = delta(snaps, "end", "before_cache"), delta(snaps, "warmup_end", "before_cache"), delta(snaps, "after_init", "before_cache")
    cg_end, cg_init = snaps["end"].get("cgroup_anon_kb"), snaps["before_cache"].get("cgroup_anon_kb")
    return dict(system=system, config=f"capacity {cap} points, {vectors} cached at the end, {regions} regions",
                charged_mb=mb(charged), stored_mb=mb(stored), measured_mb=mb(end), measured_warmup_mb=mb(warm),
                empty_instance_mb=mb(created), ratio=ratio(end, charged), ratio_stored=ratio(end, stored), ratio_warmup=ratio(warm, charged),
                cgroup_delta_mb=None if cg_end is None or cg_init is None else mb((cg_end - cg_init) * KB),
                per_object_measured=None if end is None else round(end / max(vectors, 1), 1),
                per_object_charged=round(charged / max(cap, 1), 1), per_object_stored=round(stored / max(cap, 1), 1),
                unexplained_share=unexplained(end, stored), unexplained_share_empty=unexplained(created, stored))


def recal_row(snaps):
    snaps = by_label(snaps)
    if not snaps:
        return dict(system="recal", note="no measurement")
    end, warm = delta(snaps, "end", "before_sim"), delta(snaps, "warmup_end", "before_sim")
    last = snaps.get("end", {})
    charged = sum(last.get("charged_bytes", {}).values()) or None
    aux = (last.get("aux_bytes") or snaps.get("warmup_end", {}).get("aux_bytes") or {}).get("total", 0.0)
    cached = max(last.get("cached_vectors", 0), 1)
    return dict(system="recal", config=f"{last.get('entries')} entries, {last.get('cached_vectors')} cached vectors",
                charged_mb=mb(charged), uncharged_working_state_mb=mb(aux), measured_mb=mb(end), measured_warmup_mb=mb(warm),
                ratio=ratio(end, charged), ratio_with_working_state=ratio(end, (charged or 0) + aux) if charged else None,
                ratio_warmup=ratio(warm, charged), per_object_measured=None if end is None else round(end / cached, 1),
                per_object_charged=None if charged is None else round(charged / cached, 1),
                charged_by_component_mb={k: mb(v) for k, v in last.get("charged_bytes", {}).items()},
                note="process delta includes the simulator's Python state: an upper bound of the cache's own memory")


def qv_regions(run_dir, cell, name):
    """Active PCA regions at the end of the stream, from qv_real's run json, when it logged them."""
    run = load(Path(run_dir) / f"{cell}_qvcache" / f"mem_{name}.json")
    value = ((run or {}).get("pca_regions") or {}).get("end")
    return int(value) if value else None


def build(run_dir, cell, budget, geometry):
    run_dir = Path(run_dir)
    n_db, d, coord = geometry
    rows = [recal_row(load(run_dir / f"{cell}_recal" / "mem_recal.json")),
            aker_row("aker", load(run_dir / f"{cell}_aker" / "mem_aker.json"), n_db, d, coord),
            aker_row("prox", load(run_dir / f"{cell}_prox" / "mem_prox.json"), n_db, d, coord)]
    for name in ("r16x8", "r32x16"):
        rows.append(qv_row(f"qvcache_{name}", load(run_dir / f"{cell}_qvcache" / f"mem_{name}_mem.json"), d, coord,
                           qv_regions(run_dir, cell, name)))
    return dict(cell=cell, budget=budget, n_db=n_db, dim=d, coord_bytes=coord, budget_mb=mb(budget * n_db * d * coord),
                rows=rows)


COLUMNS = ["system", "config", "charged_mb", "stored_mb", "measured_mb", "ratio", "ratio_stored", "per_object_measured",
           "per_object_charged", "per_object_stored", "unexplained_share"]


def write(table, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memory_table.json").write_text(json.dumps(table, indent=1))
    fmt = lambda v: "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    with open(out / "memory_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows([[fmt(r.get(c)) for c in COLUMNS] for r in table["rows"]])
    lines = [f"Memory check, {table['cell']} at {table['budget']:g} (budget {table['budget_mb']} MB)", "",
             "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in COLUMNS) + " |" for r in table["rows"]]
    lines += ["", "charged: audited model, native-precision vectors. stored: the same with float32 vectors (Aker, QVCache).",
              "unexplained_share = 1 - stored / measured: allocator slack, growth capacity, library and harness state."]
    (out / "memory_table.md").write_text("\n".join(lines) + "\n")


def geometry_of(cell, spec):
    if spec:
        n_db, d, coord = (int(x) for x in spec.split(","))
        return n_db, d, coord
    import baseline_settings as bs
    return bs.cell_geometry(cell)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("cell")
    ap.add_argument("budget", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--geometry", default=None, help="N_DB,DIM,COORD_BYTES (default: read from the cell's prep)")
    a = ap.parse_args()
    table = build(a.run_dir, a.cell, a.budget, geometry_of(a.cell, a.geometry))
    write(table, a.out)
    print(Path(a.out) / "memory_table.md")
    print((Path(a.out) / "memory_table.md").read_text())


if __name__ == "__main__":
    main()
