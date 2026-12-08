"""Run prompts against a backend and write JSON + Markdown output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .backends import Backend
from .metrics import RequestMetrics, aggregate, request_dict


def load_prompts(path: str | Path) -> list[str]:
    """One prompt per non-empty line."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def run_benchmark(
    backend: Backend,
    prompts: Sequence[str],
    max_tokens: int,
    model: str = "",
    cost_per_1m_tokens: float | None = None,
) -> dict:
    requests = [RequestMetrics.from_result(backend.generate(p, max_tokens)) for p in prompts]
    return {
        "backend": backend.name,
        "model": model,
        "max_tokens": max_tokens,
        "summary": aggregate(requests, cost_per_1m_tokens),
        "requests": [request_dict(r) for r in requests],
    }


def _ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 1000:.2f}"


def render_report(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# Benchmark report",
        "",
        f"- Backend: `{result['backend']}`",
        f"- Model: `{result['model'] or 'n/a'}`",
        f"- Requests: {s['num_requests']}  (max_tokens={result['max_tokens']})",
        f"- Total tokens: {s['total_tokens']}",
        f"- Tokens/sec (sequential): {s['tokens_per_sec']:.2f}",
    ]
    if s["cost_per_token_usd"] is not None:
        lines += [
            f"- Rate: ${s['cost_per_1m_tokens_usd']} per 1M tokens",
            f"- Cost per token: ${s['cost_per_token_usd']:.8f}",
            f"- Total cost: ${s['total_cost_usd']:.6f}",
        ]
    lines += ["", "| Metric (ms) | mean | p50 | p95 | p99 |", "|---|---|---|---|---|"]
    for key, label in (("ttft_s", "TTFT"), ("tpot_s", "TPOT"), ("total_latency_s", "Total latency")):
        d = s[key]
        cells = [_ms(d[k]) for k in ("mean", "p50", "p95", "p99")] if d else ["n/a"] * 4
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if result["backend"] == "mock":
        lines += ["", "> Synthetic data from the mock backend; not a measurement of any real model."]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict, output_dir: str | Path) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "results.json", out / "report.md"
    jp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    mp.write_text(render_report(result), encoding="utf-8")
    return jp, mp
