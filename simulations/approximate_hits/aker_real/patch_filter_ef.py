#!/usr/bin/env python3
"""Expose the query filter's HNSW efSearch / efConstruction (hard-coded 8 / 16 upstream) as the environment variables
AKER_FILTER_EF_SEARCH and AKER_FILTER_EF_CONSTRUCTION; unset keeps the upstream values. Usage: patch_filter_ef.py <aker source dir>"""
import sys
from pathlib import Path

PAIRS = [
    ("hnsw_index->hnsw.efSearch = k_hnsw_ef_search;",
     "hnsw_index->hnsw.efSearch = std::getenv(\"AKER_FILTER_EF_SEARCH\") ? std::atoi(std::getenv(\"AKER_FILTER_EF_SEARCH\")) : k_hnsw_ef_search;"),
    ("hnsw_index->hnsw.efConstruction = k_hnsw_ef_construction;",
     "hnsw_index->hnsw.efConstruction = std::getenv(\"AKER_FILTER_EF_CONSTRUCTION\") ? std::atoi(std::getenv(\"AKER_FILTER_EF_CONSTRUCTION\")) : k_hnsw_ef_construction;"),
]


def main(root: Path) -> None:
    files = list(root.rglob("ak_approx_filter.cc"))
    if len(files) != 1:
        sys.exit(f"expected one ak_approx_filter.cc under {root}, found {len(files)}")
    text = files[0].read_text()
    if "AKER_FILTER_EF_SEARCH" in text:
        return
    for old, new in PAIRS:
        if text.count(old) != 1:
            sys.exit(f"{files[0]}: pattern not found: {old}")
        text = text.replace(old, new)
    if "<cstdlib>" not in text:
        text = "#include <cstdlib>\n" + text
    files[0].write_text(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
