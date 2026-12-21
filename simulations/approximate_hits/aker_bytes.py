"""Logical bytes of Aker's cache (round p03-aker sizing rule, local plan items 18-19).

Per pooled object: pool slot, pool map node, vector at native precision. Per physical cache entry: entry struct, neighbor
pointers, lookup node, query slot and vector, and its filter share. Per alias (virtual entry): the entry created by every
approximate hit and linked to its root; it has no neighbor list, no pool slot and no filter entry. Aliases exist only in the
Aker build (AKER_STANDARD_MODE); Proximity+ destroys them in linkCacheEntry.

Entries and aliases per pooled object depend on the cell, K and stream, so they are measured on a prefix run (aker_calibrate.py)
and read back from its status text.
"""
import re

AKER_SLOT_BYTES, AKER_MAP_NODE_BYTES, AKER_ENTRY_BYTES, AKER_NEIGHBOR_PTR_BYTES = 56, 32, 80, 8
AKER_FILTER_M, AKER_FILTER_IDMAP_BYTES = 4, 8


def faiss_hnsw_bytes(m: int) -> float:
    """One-vector faiss HNSW index overhead at M = m, without the stored vector."""
    return 4 + 8 + 4 * (2 * m + m / (m - 1))


def object_bytes(d: int, coord: int) -> int:
    return AKER_SLOT_BYTES + AKER_MAP_NODE_BYTES + coord * d


def entry_bytes(d: int, coord: int, k: int = 10) -> float:
    filt = coord * d + faiss_hnsw_bytes(AKER_FILTER_M) + AKER_FILTER_IDMAP_BYTES + AKER_MAP_NODE_BYTES
    return AKER_ENTRY_BYTES + AKER_NEIGHBOR_PTR_BYTES * k + AKER_MAP_NODE_BYTES + AKER_SLOT_BYTES + coord * d + filt


def alias_bytes(d: int, coord: int) -> int:
    """Entry struct, query slot and vector, lookup node (Aker build only)."""
    return AKER_ENTRY_BYTES + AKER_SLOT_BYTES + coord * d + AKER_MAP_NODE_BYTES


def parse_status(text: str) -> dict:
    """Entry and pool counts of ak.status(): physical, virtual, pool_inserted, pool_total."""
    def num(pattern):
        m = re.search(pattern, text)
        if m is None:
            raise ValueError(f"status text lacks {pattern!r}")
        return int(m.group(1))

    return dict(
        physical=num(r"Physical entries:\s*(\d+)"),
        virtual=num(r"Virtual entries:\s*(\d+)"),
        pool_inserted=num(r"(\d+) inserted out of total"),
        pool_total=num(r"inserted out of total (\d+)"),
    )


def ratios_of(status: dict) -> dict:
    """Physical entries and aliases per pooled object of a measured status."""
    objects = status["pool_inserted"]
    if objects <= 0:
        raise ValueError("empty pool: no ratios to measure")
    return dict(entries_per_object=status["physical"] / objects, aliases_per_object=status["virtual"] / objects)


def slot_bytes(d: int, coord: int, k: int, ratios: dict, aker: bool = True) -> float:
    """Bytes of one pool slot with its share of entries (and, for Aker, of aliases)."""
    per_slot = object_bytes(d, coord) + ratios["entries_per_object"] * entry_bytes(d, coord, k)
    return per_slot + (ratios["aliases_per_object"] * alias_bytes(d, coord) if aker else 0.0)


def pool_slots(budget_bytes: float, d: int, coord: int, k: int, ratios: dict, aker: bool = True) -> int:
    return max(1, int(budget_bytes / slot_bytes(d, coord, k, ratios, aker)))


def bytes_of(status: dict, d: int, coord: int, k: int, aker: bool = True) -> float:
    """Logical bytes of a cache with this status (counts, not ratios)."""
    total = status["pool_inserted"] * object_bytes(d, coord) + status["physical"] * entry_bytes(d, coord, k)
    return total + (status["virtual"] * alias_bytes(d, coord) if aker else 0.0)
