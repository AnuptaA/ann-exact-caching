"""Write the setting and run arguments of an extended confirm's final result, for the instance that times it."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--suffix", default="_ext")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = bs.qv_cell_dir(a.cell, a.budget)
    final = json.loads((d / f"final{a.suffix}.json").read_text())
    run = json.loads((d / "runs" / f"full_{final['setting']}.json").read_text())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(setting=final["setting"], args=run["args"]), indent=1))
    print(f"{a.cell}@{a.budget:g}: {final['setting']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
