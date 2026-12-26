"""Memory accounting of the core cache (--memory-accounting bytes).

v9 counts the budget in vectors: M = budget x database size, a cached vector costs 1, a shell sample bits / 32 (a PQ sample
1 / dim), everything else is free. Here the budget is bytes: budget x database size x native bytes per vector, and the
cache is charged for what it holds:

  pool          cached vectors, at the pool dtype (float32, or the data's own type)
  samples       shell samples: dim x bits / 8 bytes each (4-bit codes), or a 4-byte id for PQ shells
  centers       one center vector per entry, at the pool dtype
  member_lists  one 4-byte id per ball member of every entry
  radius_size   radius (float32) and size (int32) per entry
  answers       the stored answer list of every entry, R 4-byte ids
  graph         the graph over the cached vectors (links and labels, measured from hnswlib; the vectors are in the pool)
  center_graph  the graph over the entry centers (same)
  repeat_hash   the exact-repeat hash table, 16 bytes per entry (when the fast path is on)
  model         the model: mean, scale and coefficient per feature, and the intercept, float32

The simulator's own bookkeeping that a real cache would also keep outside the budget (candidate deep-list ids, scoring set,
calibration labels, credits; no candidate vectors) is logged per batch in bytes (aux_bytes) and not charged.

Units: the controllers count in "pool vectors" (dim x pool bytes). memory() returns charged bytes / that unit, so every
comparison with M (also in pool vectors) is unchanged.
"""
import numpy as np

ID_BYTES = 4
HASH_ENTRY_BYTES = 16
MODEL_FEATURES = 7


HNSW_MAP_AND_LEVEL_BYTES = 36  # label map node (24 + bucket pointer 8) and the 4-byte level; keep equal to cachecore.cpp


def hnsw_bytes_per_element(m):
    """Expected bytes per element of an hnswlib graph with parameter M, without the vector: level-0 link list (2M ids and a
    count), the label, the label map node and level (HNSW_MAP_AND_LEVEL_BYTES), and the upper-level link lists (an element reaches level >= 1 with probability 1 / M, so on average
    1 / (M - 1) upper levels of M ids and a count). For estimates before a graph exists; the core measures the real one."""
    m = max(int(m), 2)
    return (2 * m * 4 + 4) + 8 + HNSW_MAP_AND_LEVEL_BYTES + (m * 4 + 4) / (m - 1)


class Accounting:
    def __init__(self, dim, pool_bytes, native_bytes, bits, shell_code, R, repeat_fast, graph_m, center_m):
        self.dim, self.pool_bytes, self.native_bytes = int(dim), int(pool_bytes), int(native_bytes)
        self.bits, self.shell_code, self.R = int(bits), shell_code, int(R)
        self.repeat_fast, self.graph_m, self.center_m = bool(repeat_fast), int(graph_m), int(center_m)
        self.unit = float(self.dim * self.pool_bytes)          # bytes of one pooled vector
        self.shell_index = False                                # --shell-scope indexed: IVF over the shell samples

    def budget_units(self, budget, n_db):
        """The budget fraction of the database, in bytes at the data's native type, expressed in pool vectors."""
        return budget * n_db * self.dim * self.native_bytes / self.unit

    @property
    def sample_bytes(self):
        if self.shell_code != "pq":
            return self.dim * self.bits / 8.0
        return float(2 * ID_BYTES) if self.shell_index else float(ID_BYTES)      # the index adds a 4-byte cell entry per sample

    def index_fixed_bytes(self, n_samples):
        """The IVF index besides its per-sample entries: about sqrt(n) float32 centroids, radii and cell offsets."""
        if not self.shell_index or n_samples <= 0:
            return 0.0
        cells = float(np.ceil(np.sqrt(n_samples)))
        return cells * (self.dim * 4 + 2 * ID_BYTES) + ID_BYTES

    @property
    def sample_units(self):
        return self.sample_bytes / self.unit

    def entry_bytes(self):
        """Bytes of one entry besides its ball members (and its share of the graphs)."""
        b = self.dim * self.pool_bytes + 8 + self.R * ID_BYTES
        return b + (HASH_ENTRY_BYTES if self.repeat_fast else 0)

    def charge(self, n_cached, n_samples, n_entries, n_members, graph_bytes, center_graph_bytes):
        """Charged bytes by component (n_samples: live samples that are not cached)."""
        model = (3 * MODEL_FEATURES + 1) * 4
        return {"pool": n_cached * self.dim * self.pool_bytes,
                "samples": n_samples * self.sample_bytes,
                "centers": n_entries * self.dim * self.pool_bytes,
                "member_lists": n_members * ID_BYTES,
                "radius_size": n_entries * 8,
                "answers": n_entries * self.R * ID_BYTES,
                "graph": float(graph_bytes),
                "center_graph": float(center_graph_bytes),
                "repeat_hash": n_entries * HASH_ENTRY_BYTES if self.repeat_fast else 0,
                "model": model,
                "shell_index": self.index_fixed_bytes(n_samples)}

    def overhead_bytes(self, c):
        return sum(v for k, v in c.items() if k not in ("pool", "samples"))

    def estimate_units(self, n_cached, n_entries, n_members, graph_cached=True, center_graph=True):
        """Pool-vector units of cached vectors plus everything but the shell samples, before the core exists (graph sizes from the
        hnswlib formula): used to cut the cold start's greedy choice to the budget."""
        g = n_cached * hnsw_bytes_per_element(self.graph_m) if graph_cached else 0.0
        cg = n_entries * hnsw_bytes_per_element(self.center_m) if center_graph else 0.0
        c = self.charge(n_cached, 0, n_entries, n_members, g, cg)
        return (c["pool"] + self.overhead_bytes(c)) / self.unit
