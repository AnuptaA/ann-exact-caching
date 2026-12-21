#!/bin/bash
# Environment probe for the dry run: disk, memory, cores, docker, interpreters and package versions.
cd "${RECAL_REPO:-/data/thesis}" || exit 1
echo "== host"; hostname; uname -r; nproc; free -g | head -2
echo "== disk (GB)"; df -BG /data /dev/shm /tmp 2>/dev/null
echo "== data folders (GB)"; du -s -BG /data/runs /data/logs /data/thesis/simulations/approximate_hits/results 2>/dev/null
echo "== git"; git rev-parse HEAD; git status --short | head -5
echo "== docker"; (docker --version && docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | head -10) 2>&1 | head -12
echo "== tools"; for t in aws cmake g++ rsync taskset sudo; do printf "%s: " $t; command -v $t || echo none; done
for py in .venv-core/bin/python .venv-ann/bin/python /dev/shm/venv-lance/bin/python; do
  echo "== $py"
  if [ -x "$py" ]; then
    "$py" - <<'PY'
import importlib.metadata as m, sys
print(sys.version.split()[0])
for d in ("numpy", "scipy", "scikit-learn", "hnswlib", "pybind11", "diskannpy", "diskannpq", "faiss-cpu", "pylance", "lancedb", "pyarrow", "boto3", "matplotlib"):
    try:
        print(d, m.version(d))
    except m.PackageNotFoundError:
        pass
PY
  else
    echo missing
  fi
done
