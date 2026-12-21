"""Logical bytes of the official QVCache (round p04-qvcache sizing rule, see local plan items 18-19).

Per cached point: native-precision vector, graph row at degree aligned_dim with its header, tag maps. Fixed: PCA state and one record
per visited PCA region. The region count depends on the stream and the (dims, buckets) grid, so a configuration is charged the count
measured in its own prefix run.
"""
QV_ROW_HEADER_BYTES, QV_TAG_MAP_BYTES, QV_STATE_COORD_BYTES = 24, 12, 4
QV_REGION_BASE_BYTES, QV_REGIONS_ALLOWANCE, QV_N_MINI = 272, 4096, 4


def point_bytes(d: int, coord: int) -> int:
    a = -(-d // 8) * 8
    return coord * d + 4 * a + QV_ROW_HEADER_BYTES + QV_TAG_MAP_BYTES


def region_bytes(dims: int, regions: int) -> int:
    return regions * (QV_REGION_BASE_BYTES + 2 * dims)


def fixed_bytes(d: int, dims: int, regions: int = QV_REGIONS_ALLOWANCE) -> int:
    return (dims * d + d + 2 * dims) * QV_STATE_COORD_BYTES + region_bytes(dims, regions)


class InfeasibleBudget(ValueError):
    """The fixed bytes (PCA state, region records) leave no room for QV_N_MINI cached points."""

    def __init__(self, cell: str, budget_bytes: float, fixed: int, dims: int, regions: int):
        self.cell, self.budget_bytes, self.fixed, self.dims, self.regions = cell, budget_bytes, fixed, dims, regions
        super().__init__(
            f"QVCache infeasible for {cell or 'cell'}: fixed {fixed} B (dims {dims}, regions {regions}) "
            f"leaves no room for {QV_N_MINI} points in budget {int(budget_bytes)} B"
        )


def capacity(budget_bytes: float, d: int, coord: int, dims: int, regions: int = QV_REGIONS_ALLOWANCE, cell: str = "") -> int:
    """Cached points whose vectors, graphs, PCA state and region records fit budget_bytes; a multiple of the mini-index count.
    Raises InfeasibleBudget when fewer than QV_N_MINI points fit."""
    fixed = fixed_bytes(d, dims, regions)
    points = int((budget_bytes - fixed) // point_bytes(d, coord))
    if points < QV_N_MINI:
        raise InfeasibleBudget(cell, budget_bytes, fixed, dims, regions)
    return points // QV_N_MINI * QV_N_MINI


def feasible(budget_bytes: float, d: int, coord: int, dims: int, regions: int) -> bool:
    """True when capacity() leaves room for at least QV_N_MINI points at this region count."""
    try:
        capacity(budget_bytes, d, coord, dims, regions)
    except InfeasibleBudget:
        return False
    return True
