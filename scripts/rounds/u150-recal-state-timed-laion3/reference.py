"""Report DiskANN alone in a session against its earlier timing; the round goes on whatever the difference (every method is re-timed)."""
import json
import sys
from pathlib import Path


def mean_ms(folder: Path) -> float:
    return json.loads((folder / "backend_s50.json").read_text())["backend"]["mean_ms"]


def main(old: Path, new: Path, out: Path) -> int:
    old_ms, new_ms = mean_ms(old), mean_ms(new)
    diff = new_ms / old_ms - 1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"old_ms": old_ms, "new_ms": new_ms, "diff": diff, "within_limit": abs(diff) <= 0.03}, indent=1))
    print(f"TIMING REFERENCE: old {old_ms:.4f} ms, new {new_ms:.4f} ms, difference {diff:+.2%}")
    if abs(diff) > 0.03:
        print("WAKE: TIMING")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
