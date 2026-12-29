"""Compare DiskANN alone re-timed in a laion cell with its earlier timing; exit 1 when the means differ by more than the limit."""
import json
import sys
from pathlib import Path

LIMIT = 0.03


def mean_ms(folder: Path) -> float:
    return json.loads((folder / "backend_s50.json").read_text())["backend"]["mean_ms"]


def main(old: Path, new: Path, out: Path, enforce: bool) -> int:
    old_ms, new_ms = mean_ms(old), mean_ms(new)
    diff = new_ms / old_ms - 1.0
    ok = abs(diff) <= LIMIT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"old_ms": old_ms, "new_ms": new_ms, "diff": diff, "within_limit": ok}, indent=1))
    print(f"TIMING REFERENCE: old {old_ms:.4f} ms, new {new_ms:.4f} ms, difference {diff:+.2%}")
    if enforce and not ok:
        print("WAKE: TIMING")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "enforce"))
