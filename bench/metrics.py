"""Per-request and aggregate metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

from .backends import GenerationResult


@dataclass
class RequestMetrics:
    ttft_s: float | None
    tpot_s: float | None
    total_s: float
    num_tokens: int
    tokens_per_sec: float

    @classmethod
    def from_result(cls, r: GenerationResult) -> "RequestMetrics":
        tpot = None
        if r.ttft_s is not None and r.num_tokens > 1:
            tpot = (r.total_s - r.ttft_s) / (r.num_tokens - 1)
        tps = r.num_tokens / r.total_s if r.total_s > 0 else 0.0
        return cls(r.ttft_s, tpot, r.total_s, r.num_tokens, tps)


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile q in [0, 100] using linear interpolation between ranks."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _dist(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


def aggregate(
    requests: Sequence[RequestMetrics], cost_per_1m_tokens: float | None = None
) -> dict:
    """Summarize requests. Throughput = total tokens / summed request latency
    (i.e. sequential, single-stream); it is not a concurrent-load number."""
    total_tokens = sum(r.num_tokens for r in requests)
    total_time = sum(r.total_s for r in requests)
    out: dict = {
        "num_requests": len(requests),
        "total_tokens": total_tokens,
        "ttft_s": _dist([r.ttft_s for r in requests if r.ttft_s is not None]),
        "tpot_s": _dist([r.tpot_s for r in requests if r.tpot_s is not None]),
        "total_latency_s": _dist([r.total_s for r in requests]),
        "tokens_per_sec": total_tokens / total_time if total_time > 0 else 0.0,
        "cost_per_1m_tokens_usd": cost_per_1m_tokens,
        "cost_per_token_usd": None,
        "total_cost_usd": None,
    }
    if cost_per_1m_tokens is not None:
        out["cost_per_token_usd"] = cost_per_1m_tokens / 1_000_000
        out["total_cost_usd"] = out["cost_per_token_usd"] * total_tokens
    return out


def request_dict(r: RequestMetrics) -> dict:
    return asdict(r)
