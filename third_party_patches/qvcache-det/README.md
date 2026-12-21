# Deterministic QVCache build

The baseline runs use the authors' QVCache (https://github.com/qvcache/qvcache-vldb26, single upstream commit 39731c6)
through `simulations/approximate_hits/qv_real.py --det`. That script needs three things upstream does not have. This
directory rebuilds them as a patch against 39731c6.

    ./build.sh                                  # clone, apply qvcache-det.patch, build the image and the python module
    python3 check_determinism.py                # same small stream twice, hits and retention must match

`build.sh` honors `QV_DIR` (default `~/third_party/qvcache-det`), the directory the `qv_*.py` scripts mount as `/qv`.

## What the patch changes

| Change | Why |
|---|---|
| `QVCache.wait_for_background()` (python binding, releases the GIL) | `qv_real.py --det` calls it after every miss. It waits for queued inserts and theta updates (`InsertThreadPool::wait_idle`) and for a running LRU eviction. The GIL must be released because the insert thread fetches vectors through the python backend. |
| `QV_PCA_SAMPLE_RATE` read in `load_sampled_data` | `qv_real.py` writes a 100,000-vector PCA sample file and states that the patched build fits the PCA on 10,000 points of it with `QV_PCA_SAMPLE_RATE=10` (upstream hard-codes 1 in 1000). |
| `QV_PCA_SEED` (default 0) replaces `std::random_device` in `load_sampled_data` | The PCA sample was drawn with an unseeded generator, so two runs fitted different PCAs. |

## What the reference files state and what is inferred

Stated in the repository (`qv_real.py`, `qv_fetch_runs.py`, `drift_baselines.py`, `docs/eval_plan.md`):
- `--det` means: 1 insert thread, no lazy theta updates, wait for the background work after every miss, insert and theta
  updates synchronous and in order. The python side already passes `n_async_insert_threads=1` and
  `lazy_theta_updates=False` (both exist in upstream); only the wait was missing.
- The method is named `wait_for_background()`, takes no arguments and is called on the cache object.
- `QV_PCA_SAMPLE_RATE=10` with a 100K-vector sample file gives a PCA on 10K points.
- The build lived in `third_party/qvcache-det`, ran in the image `qvcache-vldb26` (built from upstream's Dockerfile) and
  was mounted at `/qv`; the python module is imported from `/qv/python`.

Inferred (no written record of the reference patch):
- "Background work" covers the insert pool and the asynchronous LRU eviction (upstream starts eviction with `std::async`
  after an insert fills the active mini-index). Waiting only for the pool would leave eviction racing with the next lookup.
- The PCA sample seed is fixed to 0 (upstream draws it from `std::random_device`). Without it two runs cannot agree.
  The value is arbitrary; the reference results used whatever its build did, so PCA-dependent numbers can differ slightly.
- The wait is implemented in C++ (counter and condition variable in the pool) and exposed through pybind11.
- No other change: the search path, theta updates, mini-index parameters and the hit test are upstream's.

## Verification status
- The patch applies cleanly to 39731c6 (`git apply --check`).
- The pool change was compiled and exercised on the laptop in isolation (10 tasks in order, `wait_idle` returns after the
  last one). The full build needs Linux, Docker, MKL and Boost and has not been run yet.
- `check_determinism.py` (two `--det` runs of a synthetic 6,000-request stream, per-request hits and retention compared)
  has not been run yet; it needs the image from `build.sh`.
