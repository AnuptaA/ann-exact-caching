"""Miss handling of the final design, modeled from measured backend latencies.

A miss fetches its deep list (R vectors) synchronously when the backend's deep query costs no more than its normal query.
Otherwise the miss is answered by a normal query and the deep list is fetched in the background, off the request path, and
feeds the next exchange. Assumptions: the deep list is ready by the next batch, and background work does not slow foreground
queries.
"""


def mode(normal_ms: float, deep_ms: float) -> str:
    return "sync" if deep_ms <= normal_ms else "background"


def composed_ms(hit_rate: float, cache_ms: float, normal_ms: float, deep_ms: float, fetch: str = "auto") -> float:
    """Mean time per request: the cache path plus the miss share times the backend time on the request path."""
    if fetch == "auto":
        fetch = mode(normal_ms, deep_ms)
    return cache_ms + (1.0 - hit_rate) * (deep_ms if fetch == "sync" else normal_ms)


def backend_work(hit_rate: float, normal: float, deep: float, fetch: str) -> float:
    """Backend work per request (ms or S3 reads) for a resolved fetch mode: background adds a deep query to the normal one."""
    return (1.0 - hit_rate) * (deep if fetch == "sync" else normal + deep)
