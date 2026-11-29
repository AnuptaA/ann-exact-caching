#!/bin/bash
# pgvector backend (11-28, eval plan: the second real backend, as in the Aker paper: PostgreSQL 16 + pgvector 0.8.0, HNSW).
# Starts (or restarts) the PostgreSQL container privately: no network at all (--network none, listen_addresses = '' : Unix socket only),
# the socket directory is a mode-700 host directory, PostgreSQL runs as the calling user, the superuser password comes from a mode-600
# file (POSTGRES_PASSWORD_FILE; never in a config file). Clients connect with host=$PGV/sock.
#
#   PGV=/local/home/jialind/pgv CPUS=88-91 MODE=build bash simulations/approximate_hits/pgvector/pg_container.sh
#     MODE=build   loading and index builds: large shared buffers and maintenance memory, durability off (the database is rebuilt
#                  from the .npy files if lost)
#     MODE=serve   search measurements, the Aker paper's memory-constrained deployment: a 16 GB container and the minimum shared
#                  buffers (PostgreSQL's own page cache out of the way; the OS cache inside the container's 16 GB still works);
#                  SB=4GB: the same container with pgvector's README tuning (25% of memory)
#     MODE=host    no memory limit, shared_buffers SB (e.g. 92GB = 25% of this host)
set -euo pipefail
PGV=${PGV:-/local/home/jialind/pgv}
NAME=${NAME:-pgv}
CPUS=${CPUS:?set CPUS, e.g. 88-91}
MODE=${MODE:-build}
IMAGE=${IMAGE:-pgvector/pgvector:0.8.0-pg16}
REPO=/local/home/jialind/ann-exact-caching
docker rm -f "$NAME" >/dev/null 2>&1 || true
# 11-29: removal of a large container (92 GB shared memory) can finish after `docker rm -f` returns, or fail once; a `docker run` with
# the same name then fails with a name conflict (the host deployment's six latency cells failed so): retry until the old one is gone
for i in $(seq 1 90); do docker inspect "$NAME" >/dev/null 2>&1 || break; docker rm -f "$NAME" >/dev/null 2>&1 || true; sleep 2; done
if [ "$MODE" = build ]; then
  MEM=(); SHM=${SHM:-40g}      # a parallel HNSW build keeps its graph in shared memory: SHM >= maintenance_work_mem
  CONF=(-c shared_buffers=8GB -c maintenance_work_mem=28GB -c max_parallel_maintenance_workers=31 -c max_worker_processes=64
        -c max_parallel_workers=64 -c wal_level=minimal -c max_wal_senders=0 -c fsync=off -c synchronous_commit=off
        -c full_page_writes=off -c checkpoint_timeout=1h -c max_wal_size=64GB -c autovacuum=off)
elif [ "$MODE" = host ]; then
  # 11-28 host: no memory limit (the Aker paper's host deployment) with shared_buffers SB (pgvector's README: 25% of the server's
  # memory, 92GB here); with pg_latency.py --prewarm the index is in shared buffers
  MEM=(); SHM=$(( ${SB%GB} + 4 ))g
  CONF=(-c shared_buffers=$SB -c max_parallel_workers_per_gather=0 -c jit=off -c autovacuum=off -c fsync=off -c synchronous_commit=off)
else
  # serve: the Aker paper's 16 GB container; SB = shared_buffers (default the paper's minimum, 128kB; pgvector's README suggests
  # 25% of memory, i.e. SB=4GB in this container)
  MEM=(--memory 16g --memory-swap 16g); SHM=1g
  [ -n "${SB:-}" ] && [ "${SB}" != 128kB ] && SHM=$(( ${SB%GB} + 1 ))g
  CONF=(-c shared_buffers=${SB:-128kB} -c max_parallel_workers_per_gather=0 -c jit=off -c autovacuum=off -c fsync=off -c synchronous_commit=off)
fi
docker run -d --name "$NAME" --network none --user "$(id -u):$(id -g)" --cpuset-cpus "$CPUS" "${MEM[@]}" --shm-size "$SHM" \
  -e POSTGRES_PASSWORD_FILE=/run/secrets/pgpass -e PGDATA=/var/lib/postgresql/data/pg \
  -v "$PGV/secret/pgpass:/run/secrets/pgpass:ro" -v "$PGV/data:/var/lib/postgresql/data" -v "$PGV/sock:/var/run/postgresql" \
  -v "$PGV/load:/load:ro" -v "$REPO/datasets/aker:/data:ro" \
  "$IMAGE" -c listen_addresses='' "${CONF[@]}" >/dev/null
for i in $(seq 1 120); do
  docker exec "$NAME" pg_isready -h /var/run/postgresql -U postgres -q && break
  sleep 2
done
docker exec "$NAME" pg_isready -h /var/run/postgresql -U postgres
echo "container $NAME up ($MODE, cpus $CPUS)"
