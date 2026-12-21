#!/usr/bin/env python3
"""Memory table of round m01-memory: for one cell, each system's measured memory against the bytes its sizing charges, and the byte
constants that would make the two agree. Reads the round's step folders, writes memory_table.json / .md / .csv; changes nothing else.

  python scripts/rounds/m01-memory/report.py RUN_DIR CELL BUDGET --out DIR [--geometry N_DB,DIM,COORD_BYTES]

Measured = anonymous memory at the end of the stream (and at the end of the warm-up) minus the same process before the cache exists
(mem_probe.py); the memory-mapped database and answer files are file-backed and excluded. A system is flagged when measured and
charged differ by more than TOLERANCE."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

TOLERANCE = 0.10
KB = 1024
# the nominal byte models m01 ran with (baseline_settings.py before the audit); the audited models replace them in the plan
AKER_OBJECT, AKER_ENTRY, AKER_FILTER = 48, 80, 32
QV_TAG, QV_R, QV_REGION = 4, 64, 16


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


def flag(r):
    return r is not None and abs(r - 1.0) > TOLERANCE


def aker_row(system, snaps, n_db, d, coord, k=10):
    snaps = by_label(snaps)
    if not snaps:
        return dict(system=system, note="no measurement")
    slots = snaps["before_create"]["pool_slots"]
    per_slot_charged = AKER_OBJECT + coord * d + (AKER_ENTRY + coord * d + AKER_FILTER) / k
    charged = slots * per_slot_charged
    end, warm = delta(snaps, "end"), delta(snaps, "warmup_end")
    status = snaps.get("end", {}).get("status", "")
    used = re.search(r"[Pp]ool[^\n]*?(\d+)\s*/\s*(\d+)", status)
    objects = int(used.group(1)) if used else slots
    per_slot = None if end is None else end / max(objects, 1)
    implied_coord = None
    if per_slot is not None:
        implied_coord = (per_slot - AKER_OBJECT - (AKER_ENTRY + AKER_FILTER) / k) / (d * (1 + 1 / k))
    lib = snaps.get("end", {}).get("library_mb")
    return dict(system=system, config=f"pool {slots} slots", charged_mb=mb(charged), measured_mb=mb(end), measured_warmup_mb=mb(warm),
                ratio=ratio(end, charged), ratio_warmup=ratio(warm, charged), library_total_mb=lib,
                per_object_measured=None if per_slot is None else round(per_slot, 1), per_object_charged=round(per_slot_charged, 1),
                pool_fill_known=bool(used), implied_coord_bytes=None if implied_coord is None else round(implied_coord, 2),
                flag=flag(ratio(end, charged)))


def qv_fixed(dims, buckets, d):
    regions = dims * buckets
    return dims * d * 4 + d * 4 + regions * QV_REGION


def qv_row(system, snaps, d, coord):
    snaps = by_label(snaps)
    if not snaps:
        return dict(system=system, note="no measurement")
    init = snaps["after_init"]
    cap, vectors = init["capacity"], snaps["end"]["vectors"]
    dims, buckets = [int(x) for x in re.search(r"r(\d+)x(\d+)", system).groups()]
    per_point = coord * d + QV_TAG + 4 * QV_R
    charged = cap * per_point + qv_fixed(dims, buckets, d)
    end, warm, created = delta(snaps, "end", "before_cache"), delta(snaps, "warmup_end", "before_cache"), delta(snaps, "after_init", "before_cache")
    fixed = qv_fixed(dims, buckets, d)
    est = None
    if end is not None and created is not None:
        filled = vectors / max(cap, 1) >= 0.9
        est = ((end - fixed) / max(vectors, 1)) if filled else ((created - fixed) / max(cap, 1))
    cg_end, cg_init = snaps["end"].get("cgroup_anon_kb"), snaps["before_cache"].get("cgroup_anon_kb")
    return dict(system=system, config=f"capacity {cap} points, {vectors} cached at the end", charged_mb=mb(charged), measured_mb=mb(end),
                measured_warmup_mb=mb(warm), empty_instance_mb=mb(created), ratio=ratio(end, charged), ratio_warmup=ratio(warm, charged),
                cgroup_delta_mb=None if cg_end is None or cg_init is None else mb((cg_end - cg_init) * KB),
                per_object_measured=None if est is None else round(est, 1), per_object_charged=per_point,
                filled=vectors / max(cap, 1) >= 0.9, flag=flag(ratio(end, charged)))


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
                charged_by_component_mb={k: mb(v) for k, v in last.get("charged_bytes", {}).items()}, flag=flag(ratio(end, charged)),
                note="process delta includes the simulator's Python state: an upper bound of the cache's own memory")


def propose(rows, d):
    """Constants that would make each flagged system's charge equal its measurement. Nothing is applied."""
    out = {}
    for r in rows:
        if not r.get("flag"):
            continue
        name = r["system"]
        if name in ("aker", "prox"):
            note = f"implied vector bytes per coordinate {r['implied_coord_bytes']}"
            out[name] = dict(AKER_OBJECT_BYTES=round(AKER_OBJECT + r["per_object_measured"] - r["per_object_charged"]),
                             implied_coord_bytes=r["implied_coord_bytes"], note=note)
        elif name.startswith("qvcache") and r.get("per_object_measured") is not None:
            out[name] = dict(QV_TAG_BYTES=round(QV_TAG + r["per_object_measured"] - r["per_object_charged"]),
                             per_point_measured=r["per_object_measured"], per_point_charged=r["per_object_charged"],
                             note="" if r.get("filled") else "cache not full: per point from the empty instance")
        elif name == "recal":
            out[name] = dict(note="ReCal's byte model is checked by ratio only (the process delta also holds the simulator's state)")
    return out


def build(run_dir, cell, budget, geometry):
    run_dir = Path(run_dir)
    n_db, d, coord = geometry
    rows = [recal_row(load(run_dir / f"{cell}_recal" / "mem_recal.json")),
            aker_row("aker", load(run_dir / f"{cell}_aker" / "mem_aker.json"), n_db, d, coord),
            aker_row("prox", load(run_dir / f"{cell}_prox" / "mem_prox.json"), n_db, d, coord)]
    for name in ("r16x8", "r32x16"):
        rows.append(qv_row(f"qvcache_{name}", load(run_dir / f"{cell}_qvcache" / f"mem_{name}_mem.json"), d, coord))
    return dict(cell=cell, budget=budget, n_db=n_db, dim=d, coord_bytes=coord, budget_mb=mb(budget * n_db * d * coord),
                tolerance=TOLERANCE, rows=rows, flagged=[r["system"] for r in rows if r.get("flag")], proposals=propose(rows, d))


COLUMNS = ["system", "config", "charged_mb", "measured_mb", "ratio", "measured_warmup_mb", "ratio_warmup", "per_object_measured",
           "per_object_charged", "flag"]


def write(table, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memory_table.json").write_text(json.dumps(table, indent=1))
    fmt = lambda v: "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    with open(out / "memory_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows([[fmt(r.get(c)) for c in COLUMNS] for r in table["rows"]])
    lines = [f"Memory check, {table['cell']} at {table['budget']:g} (budget {table['budget_mb']} MB, tolerance {table['tolerance']:.0%})", "",
             "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in COLUMNS) + " |" for r in table["rows"]]
    lines += ["", f"Flagged: {', '.join(table['flagged']) or 'none'}", "", "Proposed constants (not applied):", "```",
              json.dumps(table["proposals"], indent=1), "```"]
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
