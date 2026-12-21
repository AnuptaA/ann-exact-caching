#!/usr/bin/env python3
"""Load a workload's database vectors into pgvector and build its HNSW index (11-28; pg_container.sh must be running, MODE=build).

Rows are (id int4, embedding vector(d)) with id = the row of the .npy, so pgvector's answers use the simulators' ids. The vectors are
streamed with binary COPY (pgvector's binary format: int16 dim, int16 unused, float4 x dim; all big-endian), then the HNSW index is
built with the Aker paper's settings (SPACEV 10M: m 16, ef_construction 128; SPHERE 10M: m 32, ef_construction 256; Euclidean).

  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_load.py --npy datasets/aker/spacev-10m-f32.npy --table spacev \
      --m 16 --ef-construction 128 --workers 31
"""
import os
import json
import time
import argparse
from pathlib import Path

import numpy as np
import psycopg

PGV = Path(os.environ.get("PGV", "/data/pgv"))
RES = Path("simulations/approximate_hits/results/backends/pgvector")


def connect():
    return psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True)


def rows(X, lo):
    n, d = X.shape
    dt = np.dtype([("nf", ">i2"), ("l1", ">i4"), ("id", ">i4"), ("l2", ">i4"), ("dim", ">i2"), ("unused", ">i2"), ("v", ">f4", (d,))])
    r = np.empty(n, dt)
    r["nf"], r["l1"], r["id"], r["l2"], r["dim"], r["unused"] = 2, 4, np.arange(lo, lo + n), 4 + 4 * d, d, 0
    r["v"] = X
    return r.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--ef-construction", type=int, required=True)
    ap.add_argument("--workers", type=int, default=31, help="max_parallel_maintenance_workers for the index build")
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--mwm", default="28GB", help="maintenance_work_mem of the build (the graph should fit; pg_container.sh SHM >= it)")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--skip-index", action="store_true", help="load only (the build runs later on more cores: --skip-load)")
    a = ap.parse_args()
    X = np.load(a.npy, mmap_mode="r")
    n, d = X.shape
    RES.mkdir(parents=True, exist_ok=True)
    info_f = RES / f"{a.table}.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {}
    info.update(table=a.table, npy=a.npy, n=int(n), dim=int(d))
    with connect() as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        if not a.skip_load:
            c.execute(f"DROP TABLE IF EXISTS {a.table}")
            # STORAGE PLAIN (pgvector's README, 'Use PLAIN storage for best performance'): vectors over ~2 KB stay in the heap page
            # instead of TOAST
            c.execute(f"CREATE TABLE {a.table} (id int4 NOT NULL, embedding vector({d}) STORAGE PLAIN NOT NULL)")
            t0 = time.time()
            with c.cursor() as cur:
                with cur.copy(f"COPY {a.table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
                    cp.write(b"PGCOPY\n\xff\r\n\x00" + (0).to_bytes(4, "big") + (0).to_bytes(4, "big"))
                    for lo in range(0, n, a.chunk):
                        cp.write(rows(np.asarray(X[lo:lo + a.chunk], np.float32), lo))
                        if (lo // a.chunk) % 10 == 0:
                            print(f"{time.strftime('%H:%M:%S')} copied {lo + a.chunk:,} / {n:,}", flush=True)
                    cp.write((-1).to_bytes(2, "big", signed=True))
            info["load_s"] = time.time() - t0
            print(f"loaded {n:,} rows in {info['load_s']:.0f} s", flush=True)
            info_f.write_text(json.dumps(info, indent=1))
        cnt = c.execute(f"SELECT count(*) FROM {a.table}").fetchone()[0]
        assert cnt == n, (cnt, n)
        if a.skip_index:
            return
        c.execute(f"SET maintenance_work_mem = '{a.mwm}'")
        c.execute(f"SET max_parallel_maintenance_workers = {a.workers}")
        c.execute(f"DROP INDEX IF EXISTS {a.table}_hnsw")
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} building HNSW m {a.m} ef_construction {a.ef_construction}, {a.workers} workers", flush=True)
        c.execute(f"CREATE INDEX {a.table}_hnsw ON {a.table} USING hnsw (embedding vector_l2_ops) "
                  f"WITH (m = {a.m}, ef_construction = {a.ef_construction})")
        info.update(m=a.m, ef_construction=a.ef_construction, build_workers=a.workers, build_s=time.time() - t0, mwm=a.mwm)
        # ids -> vectors (re-reads of shell samples, QVCache's fetches after a miss): a unique btree index on id
        t1 = time.time()
        c.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {a.table}_id ON {a.table} (id)")
        info.update(id_index_s=time.time() - t1)
        sz = c.execute(f"SELECT pg_relation_size('{a.table}'), pg_relation_size('{a.table}_hnsw')").fetchone()
        info.update(table_bytes=int(sz[0]), index_bytes=int(sz[1]))
        c.execute(f"ANALYZE {a.table}")
    info_f.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
