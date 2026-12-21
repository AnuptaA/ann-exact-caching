"""Process and container memory snapshots for the memory-accounting check (round m01-memory).

Anonymous memory (heap, malloc, anonymous mmaps) is what a cache structure costs; file-backed pages of memory-mapped data
files (the database, the answer files) are in Rss but not in anon_kb, so they stay out of the comparison.
Python 3.9 compatible (it also runs in the QVCache container)."""
import json
import os
import time
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")


def process_memory(pid="self"):
    """rss_kb, pss_kb, anon_kb of a process from smaps_rollup (Linux); {} elsewhere."""
    path = Path(f"/proc/{pid}/smaps_rollup")
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("Rss", "Pss", "Anonymous"):
            out[{"Rss": "rss_kb", "Pss": "pss_kb", "Anonymous": "anon_kb"}[key]] = int(rest.split()[0])
    return out


def cgroup_memory():
    """cgroup v2 memory.current and the anon / file split of memory.stat, in kB; {} when not readable."""
    try:
        out = {"cgroup_current_kb": int((CGROUP / "memory.current").read_text()) // 1024}
        for line in (CGROUP / "memory.stat").read_text().splitlines():
            key, _, value = line.partition(" ")
            if key in ("anon", "file"):
                out[f"cgroup_{key}_kb"] = int(value) // 1024
        return out
    except (OSError, ValueError):
        return {}


def snapshot(path, label, **extra):
    """Append a labelled snapshot to the JSON list at path (written atomically)."""
    path = Path(path)
    snaps = json.loads(path.read_text()) if path.exists() else []
    snaps.append(dict(label=label, time=time.time(), pid=os.getpid(), **process_memory(), **cgroup_memory(), **extra))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snaps, indent=1))
    tmp.replace(path)
    return snaps[-1]
