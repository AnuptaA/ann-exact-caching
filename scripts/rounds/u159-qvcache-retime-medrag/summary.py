"""Latency and throughput of QVCache and DiskANN alone from one session.

  summary.py <root> <cell> <budget> <out> [replay.json]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import timed_session as ts


def main(root: Path, cell: str, budget: float, out: Path, replay_file: Path | None = None) -> None:
    alone = ts.alone_ms(root / f"{cell}_base_ref")
    timed = root / f"{cell}_b{budget:g}_qvcache_timed" / "timed.json"
    ms, hit = ts.composed(timed, alone)
    recall = json.loads(timed.read_text())["retention"]
    replay = {r["arm"]: r for r in json.loads((replay_file or root / f"{cell}_replay" / "replay.json").read_text())}
    qps_alone = replay["none"]["qps"]
    qps_qv = replay[f"qvcache@{budget:g}"]["qps"]
    res = {"alone_ms": alone, "qvcache_ms": ms, "hit": hit, "recall": recall, "alone_qps": qps_alone, "qvcache_qps": qps_qv}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"QVCACHE RETIME: {cell} {budget:g}: DiskANN alone {alone:.3f} ms {qps_alone:.2f} q/s; "
          f"QVCache {ms:.3f} ms {qps_qv:.2f} q/s (hit {hit:.4f}, recall {recall:.4f})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]) if len(sys.argv) > 5 else None)
