"""Logical bytes of one node in DiskANN's node cache (PQFlashIndex::load_cache_list).

Per cached node: coordinates (aligned_dim = dim rounded up to 8, native precision), the neighbor buffer
((max_degree + 1) uint32: the count and the ids), a coordinate map entry (id, pointer: 16 B) and a neighbor map entry
(id, count, pointer: 24 B). Hash table load slack and allocator rounding are not charged (logical bytes)."""
import struct
from pathlib import Path

COORD_MAP_ENTRY = 16
NHOOD_MAP_ENTRY = 24


def node_bytes(dim: int, itemsize: int, max_degree: int) -> int:
    aligned_dim = -(-dim // 8) * 8
    return aligned_dim * itemsize + 4 * (max_degree + 1) + COORD_MAP_ENTRY + NHOOD_MAP_ENTRY


def max_degree_of(index_dir, dim: int, itemsize: int) -> int:
    """Max degree of a DiskANN disk index, from the max node length in its header (as pq_flash_index.cpp)."""
    with open(Path(index_dir) / "ann_disk.index", "rb") as f:
        head = f.read(8 + 5 * 8)
    max_node_len = struct.unpack_from("<Q", head, 8 + 3 * 8)[0]
    return (max_node_len - dim * itemsize) // 4 - 1
