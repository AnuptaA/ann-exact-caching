"""Stamps for baseline outputs: a folder or file is reused only when its stamp equals the stamp of the current step.

A leftover with another stamp (another round, a dry run, a changed grid or budget) or none is renamed to <name>.stale<N>,
never deleted, so the step starts clean.
"""
import hashlib
import json
from pathlib import Path

STAMP_NAME = "STAMP.json"


def digest(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _stale_name(path: Path) -> Path:
    n = 1
    while path.with_name(f"{path.name}.stale{n}").exists():
        n += 1
    return path.with_name(f"{path.name}.stale{n}")


def stamp_path(path: Path) -> Path:
    return path / STAMP_NAME if path.is_dir() else path.with_name(path.name + ".stamp.json")


def matches(path: Path, stamp: dict) -> bool:
    f = stamp_path(path)
    return f.exists() and json.loads(f.read_text()) == json.loads(json.dumps(stamp, default=str))


def ensure_dir(folder: Path, stamp: dict) -> bool:
    """Creates folder with its stamp. A non-empty folder with another or no stamp is renamed aside first.
    Returns True when the existing folder was kept."""
    folder = Path(folder)
    if folder.is_dir() and matches(folder, stamp):
        return True
    if folder.exists() and any(folder.iterdir()):
        folder.rename(_stale_name(folder))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP_NAME).write_text(json.dumps(stamp, default=str, indent=1))
    return False


def ensure_file(path: Path, stamp: dict) -> bool:
    """Stamps path (a step output). An existing file with another or no stamp is renamed aside, so the step reruns.
    Returns True when the existing file was kept."""
    path = Path(path)
    if matches(path, stamp):
        return True
    for p in (path, stamp_path(path)):
        if p.exists():
            p.rename(_stale_name(p))
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path(path).write_text(json.dumps(stamp, default=str, indent=1))
    return False
