"""Backend labels of a run with a changing database (--backend-stream-labels DIR): for every request of the stream, in stream order,
the answer and the deep list the combined DiskANN backend (static index + in-memory index of the inserts, minus the deleted ids)
gave at that request, after every insert and delete scheduled up to it. fresh_backend.py writes the folder; online_sim.py and
eval_aker_real.py keep one row per query id (the backend's latest answer, as a cache stores it) and refresh the rows of the
requests they are about to process.

  DIR/labels.json    {"n": requests, "answer_width": .., "deep_width": .., "recall": {...}, ...}
  DIR/ids.npy        (n,) query id of every request
  DIR/answer.npy     (n, answer_width) int32
  DIR/deep.npy       (n, deep_width) int32
"""
import json
from pathlib import Path

import numpy as np


class RequestLabels:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "labels.json").read_text())
        self.ids = np.load(self.dir / "ids.npy")
        self.answer = np.load(self.dir / "answer.npy", mmap_mode="r")
        self.deep = np.load(self.dir / "deep.npy", mmap_mode="r")
        if not (len(self.ids) == len(self.answer) == len(self.deep) == self.meta["n"]):
            raise SystemExit(f"{self.dir}: ids, answer and deep must have one row per request")

    def check_stream(self, stream):
        n = len(stream)
        if n > len(self.ids) or not np.array_equal(np.asarray(stream), self.ids[:n]):
            raise SystemExit(f"{self.dir}: labels were made for another stream")

    def initial_rows(self, n_queries):
        """(answer_rows, deep_rows) per query id, each from the query's first request; ids never asked stay -1."""
        ans = np.full((n_queries, self.answer.shape[1]), -1, dtype=np.int32)
        deep = np.full((n_queries, self.deep.shape[1]), -1, dtype=np.int32)
        ids, first = np.unique(self.ids, return_index=True)
        ans[ids] = self.answer[first]
        deep[ids] = self.deep[first]
        return ans, deep

    def refresh(self, answer_rows, deep_rows, start, stop):
        """Rows of the queries of requests [start, stop) take those requests' labels (a later request wins); deep_rows may be None."""
        stop = min(stop, len(self.ids))
        if start >= stop:
            return
        ids = self.ids[start:stop]
        answer_rows[ids] = self.answer[start:stop]
        if deep_rows is not None:
            deep_rows[ids] = self.deep[start:stop]
