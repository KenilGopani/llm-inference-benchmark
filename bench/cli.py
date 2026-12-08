"""Command-line entry point: python -m bench.cli --backend mock --prompts p.txt"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .backends import REAL_BACKENDS, Backend, BackendUnavailableError, MockBackend
from .runner import load_prompts, render_report, run_benchmark, write_outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench", description="LLM inference benchmark harness")
    p.add_argument("--backend", choices=["mock", *REAL_BACKENDS], default="mock")
    p.add_argument("--model", default="", help="model name/path (required for real backends)")
    p.add_argument("--prompts", required=True, help="text file, one prompt per line")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--cost-per-1m-tokens", type=float, default=None, help="USD per 1M tokens")
    mock = p.add_argument_group("mock backend settings")
    mock.add_argument("--mock-ttft-ms", type=float, default=50.0)
    mock.add_argument("--mock-tpot-ms", type=float, default=10.0)
    mock.add_argument("--mock-jitter", type=float, default=0.1)
    mock.add_argument("--mock-seed", type=int, default=0)
    return p


def make_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "mock":
        return MockBackend(args.mock_ttft_ms, args.mock_tpot_ms, args.mock_jitter, args.mock_seed)
    if not args.model:
        raise SystemExit(f"--model is required for backend '{args.backend}'")
    return REAL_BACKENDS[args.backend](args.model)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        backend = make_backend(args)
    except BackendUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    prompts = load_prompts(args.prompts)
    if not prompts:
        print("error: no prompts found", file=sys.stderr)
        return 1
    result = run_benchmark(backend, prompts, args.max_tokens, args.model, args.cost_per_1m_tokens)
    jp, mp = write_outputs(result, args.output_dir)
    print(render_report(result))
    print(f"Wrote {jp} and {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
