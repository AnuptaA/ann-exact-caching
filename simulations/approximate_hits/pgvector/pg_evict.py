#!/usr/bin/env python3
"""Drop pgvector's data files from the host page cache (11-29; posix_fadvise DONTNEED, no root needed: the files belong to the
calling user, pg_container.sh runs PostgreSQL as that user).

Why: a page is charged to the memory cgroup that first read it. Pages read by an earlier container (the build, an unlimited
deployment) stay in the host page cache after that container is gone and count against no limit, so a 16 GB container would read
them for free and look larger than it is (11-29: 155 GB of MedRAG's table and index were still cached after the build).
pg_latency.py --evict drops the measured table's files before a memory-limited measurement; --all drops every relation file.

  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_evict.py --all
  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_evict.py --table sphere
"""
import os
import glob
import argparse
from pathlib import Path

PGV = Path(os.environ.get("PGV", "/data/pgv"))
PGDATA = PGV / "data" / "pg"

REL_SQL = """
WITH t AS (SELECT %s::regclass AS oid)
SELECT pg_relation_filepath(c.oid) FROM pg_class c
WHERE c.oid IN (SELECT oid FROM t)
   OR c.oid IN (SELECT indexrelid FROM pg_index WHERE indrelid IN (SELECT oid FROM t))
   OR c.oid IN (SELECT reltoastrelid FROM pg_class WHERE oid IN (SELECT oid FROM t))
   OR c.oid IN (SELECT indexrelid FROM pg_index WHERE indrelid IN (SELECT reltoastrelid FROM pg_class WHERE oid IN (SELECT oid FROM t)))
"""


def resident_bytes(paths):
    """bytes of the files in the page cache (util-linux fincore; -1 if it is missing)"""
    import subprocess
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        return 0
    try:
        out = subprocess.run(["fincore", "-b", "-n", "-o", "RES"] + paths, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return -1
    return sum(int(x) for x in out.split())


def drop_files(paths):
    """posix_fadvise(DONTNEED) on every file; returns the number of bytes covered"""
    tot = 0
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except FileNotFoundError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            tot += os.fstat(fd).st_size
        finally:
            os.close(fd)
    return tot


def table_files(conn, table):
    """the table's relation files on the host: heap, its indexes (HNSW, id btree), TOAST and its index; every segment and fork"""
    rels = [r[0] for r in conn.execute(REL_SQL, (table,)).fetchall() if r[0]]
    out = []
    for r in rels:
        base = PGDATA / r
        out += [str(base)] + sorted(glob.glob(str(base) + ".*")) + sorted(glob.glob(str(base) + "_*"))
    return out


def evict_table(conn, table):
    files = table_files(conn, table)
    return drop_files(files), files


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="every relation file of the cluster (PGDATA/base)")
    g.add_argument("--table")
    a = ap.parse_args()
    if a.all:
        files = [p for p in glob.glob(str(PGDATA / "base" / "*" / "*")) if os.path.isfile(p)]
        n = drop_files(files)
    else:
        import psycopg
        with psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True) as c:
            n, files = evict_table(c, a.table)
    print(f"dropped {len(files)} files ({n / 1e9:.1f} GB) from the page cache", flush=True)


if __name__ == "__main__":
    main()
