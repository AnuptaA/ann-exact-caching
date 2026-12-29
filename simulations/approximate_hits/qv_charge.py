"""Per-setting byte charge of the QVCache prefix runs.

With QV_CHARGE_REGIONS=1 a prefix run gets the capacity (and the charged region count) that its own configuration has on the full
stream: sized at its PCA dimension and at min(full-stream region count of its (dims, buckets) pair, max_regions). The counts come
from region_counts.json of the cell (qv_region_counts.py). Without the variable nothing changes.
"""
import json
import os

import qv_bytes
from qv_sweep import REPO, RES


def enabled() -> bool:
    return bool(os.environ.get("QV_CHARGE_REGIONS"))


def cell_dim(cell: dict) -> int:
    return cell.get("dim") or int(__import__("numpy").load(cell["q"].replace("/ann", str(REPO)), mmap_mode="r").shape[1])


def counts_path(w, b):
    return RES / w / f"b{b}" / "region_counts.json"


def regions_for(w, b, dims, buckets, cap=0):
    """Regions a (dims, buckets) setting is charged on the full stream; None when no count was measured."""
    path = counts_path(w, b)
    counts = json.loads(path.read_text()) if path.exists() else {}
    n = counts.get(f"{dims}x{buckets}")
    if n is None:
        return None
    return min(n, cap) if cap else n


def charge_args(w, b, dims, buckets, cap=0):
    """--capacity and --regions-charged of one prefix job ([] when charging is off). Raises qv_bytes.InfeasibleBudget when the
    fixed bytes leave no room for points, and SystemExit when the region count is missing."""
    if not enabled():
        return []
    regions = regions_for(w, b, dims, buckets, cap)
    if regions is None:
        raise SystemExit(f"{counts_path(w, b)} has no count for {dims}x{buckets}: run qv_region_counts.py first")
    cell = json.loads((RES / w / f"b{b}" / "cell.json").read_text())
    points = qv_bytes.capacity(cell["budget_bytes"], cell_dim(cell), cell["native_coord_bytes"], dims, regions, cell=f"{w}:b{b}")
    return ["--capacity", str(points), "--regions-charged", str(regions)]
