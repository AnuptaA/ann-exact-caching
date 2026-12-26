"""One Proximity+ prefix run of pbc6b-prox-filter-test with a chosen filter env (see jobs.py)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs

PREFIX = 30000
ENV = {"unset": {}, "ef8_4": {"AKER_FILTER_EF_SEARCH": 8, "AKER_FILTER_EF_CONSTRUCTION": 4}}
CELL, BUDGET = "triviaqa-ip-0.6", 0.01


def link_dry_tuned() -> None:
    """Dry runs read a dry-tagged tuned dir that no tuning fills; copy the real file there with the dry stamp."""
    dry = bs.common.REPO / bs.tuned_path("aker", CELL, BUDGET)
    if dry.exists() or not bs.common.DRY:
        return
    real = Path(str(dry).replace(f"tuned{bs.dry_tag()}", "tuned"))
    data = json.loads(real.read_text())
    data["stamp"] = bs.baseline_stamp.digest(bs.aker_stamp(CELL, BUDGET, 10))
    dry.parent.mkdir(parents=True, exist_ok=True)
    dry.write_text(json.dumps(data, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("tuned", "unset", "ef8_4"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    link_dry_tuned()
    filter_env = None if a.variant == "tuned" else ENV[a.variant]
    return bs.timed_aker("prox", CELL, BUDGET, bs.T0, 10, Path(a.out), timed=False, filter_env=filter_env, max_queries=PREFIX)


if __name__ == "__main__":
    sys.exit(main())
