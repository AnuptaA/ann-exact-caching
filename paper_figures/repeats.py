"""Share of scored requests that exactly repeat an earlier request (warm-up included in "earlier").

The stream of each workload is streams.npz (key trace) of its prep folder; MedRAG uses the request
texts in requests_100k.json. The first 20,000 requests are warm-up and the rest are scored.
"""
import json
from pathlib import Path

import numpy as np

WARMUP = 20000
CELLS = ["spacev-aker-0.6", "spacev-aker-0.99", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"]
MEDRAG = "medrag-ip-100k"


def load_stream(streams_dir: Path, cell: str) -> list:
    if cell == MEDRAG:
        return json.loads((streams_dir / cell / "requests_100k.json").read_text())["texts"]
    return np.load(streams_dir / cell / "streams.npz")["trace"].tolist()


def repeat_share(stream: list, warmup: int = WARMUP) -> float:
    seen = set(stream[:warmup])
    repeats = 0
    for item in stream[warmup:]:
        repeats += item in seen
        seen.add(item)
    return repeats / (len(stream) - warmup)


def repeat_shares(streams_dir: Path) -> dict:
    return {cell: repeat_share(load_stream(streams_dir, cell)) for cell in CELLS + [MEDRAG]}
