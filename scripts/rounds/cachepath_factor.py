"""Cache-path normalization factor of a machine: stored check dt_ms / dt_ms of the retry of the same check.

  cachepath_factor.py <machine> <speed.json of the first check> <speed.json of the retry> <out.json>

The factor applies only when both checks missed the 3% limit; the file keeps both check values so the step is traceable."""
import json
import sys
from pathlib import Path


def main(machine: str, first: Path, retry: Path, out: Path) -> int:
    a, b = json.loads(first.read_text()), json.loads(retry.read_text())
    stored = a["dt_ms_mean_stored"]
    result = {
        "machine": machine,
        "stored_dt_ms": stored,
        "checks": [{"dt_ms_new": x["dt_ms_mean_new"], "ratio": x["ratio"], "ok": x["ok"]} for x in (a, b)],
        "applies": not a["ok"] and not b["ok"],
        "factor": stored / b["dt_ms_mean_new"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"FACTOR: {machine} stored {stored:.4f} ms, checks {[round(c['dt_ms_new'], 4) for c in result['checks']]}, "
          f"factor {result['factor']:.4f}, applies {result['applies']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
