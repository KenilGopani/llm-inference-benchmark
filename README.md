# LLM Inference Benchmarking Harness

A small Python harness for benchmarking LLM inference engines behind one common interface. It sends a list of prompts to a backend, one at a time, records per-request timing, aggregates the results, and writes a JSON file and a Markdown report.

## Contents

- [Why this exists](#why-this-exists)
- [Read this first: what the numbers mean](#read-this-first-what-the-numbers-mean)
- [Architecture and layout](#architecture-and-layout)
- [Backends](#backends)
- [Metrics](#metrics)
- [CLI reference](#cli-reference)
- [Setup and usage](#setup-and-usage)
- [Example run (mock backend, synthetic)](#example-run-mock-backend-synthetic)
- [Sample outputs](#sample-outputs)
- [Output files](#output-files)
- [Running the tests](#running-the-tests)
- [Adding a backend](#adding-a-backend)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Why this exists

Comparing inference engines (vLLM, TensorRT-LLM, SGLang) usually means three different APIs, three different ways of timing things, and three different output formats. This project puts them behind one small `Backend` interface so that the same prompts, the same metric definitions, and the same report format apply to every engine.

It also ships a deterministic CPU-only `mock` backend so the harness itself (metrics, aggregation, reporting, CLI) can be developed and tested without a GPU.

## Read this first: what the numbers mean

- **The mock backend is synthetic.** It produces fake tokens and simulated latencies computed from its settings. Its output says nothing about any real model, engine, or hardware.
- **The real adapters are untested without a GPU.** The vLLM, TensorRT-LLM and SGLang adapters are written against those libraries' public Python APIs, but they have not been run in this repository's test environment. Verify them against your installed versions before trusting any result.
- **TTFT and TPOT are `n/a` when an engine cannot report them.** For non-streaming calls that expose no first-token timestamp, the harness leaves the value empty. It never estimates it.
- **Tokens/sec is single-stream.** Requests run sequentially. It is not a concurrent-load throughput figure.
- **This repository contains no measured benchmark results.** Any numbers in this README come from the synthetic mock backend and are labeled as such.

## Architecture and layout

```
bench/
  __init__.py
  backends.py   Backend ABC, GenerationResult, MockBackend, vLLM / TensorRT-LLM / SGLang adapters,
                REAL_BACKENDS registry, BackendUnavailableError
  metrics.py    RequestMetrics, percentile(), aggregate(), request_dict()
  runner.py     load_prompts(), run_benchmark(), render_report(), write_outputs()
  cli.py        argparse CLI (python -m bench.cli)
tests/
  test_backends.py      mock determinism/settings, missing-library error
  test_metrics.py       percentiles, per-request metrics, aggregation, cost
  test_runner_cli.py    end-to-end runner and CLI behavior
prompts.example.txt     three sample prompts
requirements.txt        pytest only (real engines are installed separately)
```

Data flow:

```
prompts file ──load_prompts──▶ [prompt, ...]
                                   │  one at a time
                                   ▼
                       Backend.generate(prompt, max_tokens)
                                   │
                                   ▼
                       GenerationResult(tokens, total_s, ttft_s?, num_tokens)
                                   │  RequestMetrics.from_result
                                   ▼
                       RequestMetrics (per request)
                                   │  aggregate(...)
                                   ▼
                       summary dict ──▶ results.json + report.md
```

Core types:

- `GenerationResult`: what a backend returns. Fields: `tokens` (list), `total_s` (wall-clock seconds for the call), `ttft_s` (seconds to first token, or `None` if the engine cannot report it), and `num_tokens` (defaults to `len(tokens)`; adapters that cannot return token IDs set it explicitly).
- `Backend`: abstract base class with a `name` and `generate(prompt, max_tokens) -> GenerationResult`.
- `RequestMetrics`: per-request `ttft_s`, `tpot_s`, `total_s`, `num_tokens`, `tokens_per_sec`.

The project is run from the repository root as `python -m bench.cli`. It is not packaged for installation.

## Backends

All backends are selected with `--backend`. Generation is requested one prompt per call.

### `mock`

A deterministic, CPU-only stand-in for development and tests.

How it works:

1. A SHA-256 digest of `"{seed}:{prompt}"` seeds a private random generator, so the same seed and prompt always give the same output.
2. The token count is `min(max_tokens, 8 + digest[0] % 57)`, i.e. between 8 and 64 tokens before the `max_tokens` cap. Tokens are strings like `tok1234`.
3. TTFT is `ttft_ms` with jitter applied. Each of the remaining `n - 1` tokens adds `tpot_ms` with independently drawn jitter. Total latency is the sum.
4. Jitter multiplies each latency by `1 + uniform(-jitter, +jitter)`, floored at zero.
5. If `max_tokens` is 0, the result has no tokens, `total_s = 0`, and `ttft_s = None`.

Latencies are computed, not waited on, so a mock run finishes instantly. The `realtime=True` option (which makes it actually sleep for the simulated time) exists on the `MockBackend` class but is not exposed as a CLI flag.

| Setting | CLI flag | Default | Meaning |
|---|---|---|---|
| `ttft_ms` | `--mock-ttft-ms` | `50.0` | Simulated mean time to first token, in ms |
| `tpot_ms` | `--mock-tpot-ms` | `10.0` | Simulated mean time per subsequent token, in ms |
| `jitter` | `--mock-jitter` | `0.1` | Fractional ± noise on each latency (`0.1` = ±10%) |
| `seed` | `--mock-seed` | `0` | Seed mixed into the per-prompt hash |

### `vllm`

Uses `vllm.LLM(model=...)` and `LLM.generate([prompt], SamplingParams(temperature=0.0, max_tokens=...), use_tqdm=False)`.

- Total latency is `time.perf_counter()` around the `generate` call.
- Tokens are `outputs[0].token_ids`.
- TTFT is `metrics.first_token_time - metrics.arrival_time` taken from the request output's `metrics` attribute. If that attribute is missing or the timestamps are empty (which depends on the vLLM version and configuration), TTFT is `None` and TPOT is `n/a`.
- Install: `pip install vllm`. Requires a supported NVIDIA GPU.

### `tensorrt-llm`

Uses the `tensorrt_llm.LLM(model=...)` high-level API and `SamplingParams(max_tokens=...)`.

- Total latency is `time.perf_counter()` around the `generate` call.
- Tokens are `outputs[0].token_ids`.
- No TTFT is read, so TTFT and TPOT are always `n/a` for this backend.
- Only `max_tokens` is set on `SamplingParams`, so decoding follows TensorRT-LLM's default sampling settings rather than being forced to greedy.
- Install: `pip install tensorrt-llm`. Requires a supported NVIDIA GPU. TensorRT-LLM installation is environment-sensitive; follow NVIDIA's documentation if the pip install does not work for your setup.

### `sglang`

Uses `sglang.Engine(model_path=...)` and `Engine.generate(prompt, {"temperature": 0.0, "max_new_tokens": ...})`.

- Total latency is `time.perf_counter()` around the `generate` call.
- Token IDs are not returned, so the token list is empty. The token count comes from `meta_info["completion_tokens"]`; if the engine does not provide it, the count is 0 (and tokens/sec for that request is 0).
- No TTFT is read, so TTFT and TPOT are always `n/a` for this backend.
- Install: `pip install "sglang[all]"`. Requires a supported NVIDIA GPU.

### Behavior shared by the real adapters

- If the engine library cannot be imported, `BackendUnavailableError` is raised with an install hint, and the CLI exits with code 2. No placeholder results are written.
- `--model` is required; the CLI checks this before importing the engine.
- The model is loaded in the adapter's constructor, before timing starts, so model load time is not measured.
- There is no warmup: the first request may include one-time costs (kernel compilation, cache setup) and can skew the max and upper percentiles on small runs.
- Each call is a batch of one prompt. Engine batching and scheduling are not exercised.

## Metrics

All metrics are computed from timings returned by the backend. Per-request values are in seconds in `results.json`; the Markdown report shows milliseconds.

### Per request

| Metric | Definition | When it is `n/a` |
|---|---|---|
| **TTFT** (time to first token) | `ttft_s` as reported by the backend: seconds from request start to the first generated token. | The backend does not report it (`None`). |
| **TPOT** (time per output token) | `(total_s - ttft_s) / (num_tokens - 1)`: average time per token after the first. | TTFT is missing, or `num_tokens <= 1`. |
| **Total latency** | `total_s`: wall-clock seconds for the whole `generate` call. | Never. |
| **Tokens/sec** | `num_tokens / total_s` for that request; `0.0` if `total_s` is 0. | Never. |

### Aggregates

| Metric | Definition |
|---|---|
| **mean** | Arithmetic mean over the requests that have a value. |
| **p50 / p95 / p99** | Percentiles with linear interpolation between ranks: sort the values, take position `(n - 1) * q / 100`, and interpolate between the two neighbouring values. `q` must be in `[0, 100]`; an empty list raises `ValueError`. |
| **Overall tokens/sec** | `total_tokens / sum(total_s)` across all requests. Because requests run one after another, this is single-stream throughput. It is not the mean of per-request tokens/sec. |
| **Cost per token** | `cost_per_1m_tokens / 1,000,000`. |
| **Total cost** | `cost_per_token * total_tokens`. |

Notes:

- TTFT and TPOT distributions only include requests that have a value. If no request has one, the whole row shows `n/a`.
- With very few requests, p95 and p99 are interpolations between the largest values and carry little statistical meaning. Use enough prompts for the tail percentiles to be meaningful.
- Cost is purely `rate × tokens`. The rate is whatever you pass in; the harness does not know your GPU price, utilization, or input-token pricing, and counts only generated tokens. Cost fields are `null` in JSON (and omitted from the report) when `--cost-per-1m-tokens` is not given.

## CLI reference

```
python -m bench.cli --prompts FILE [options]
```

| Flag | Type | Default | Description |
|---|---|---|---|
| `--backend` | `mock`, `vllm`, `tensorrt-llm`, `sglang` | `mock` | Backend to benchmark. |
| `--model` | string | `""` | Model name or path. Required for real backends; recorded in the output but unused by `mock`. |
| `--prompts` | path | *(required)* | Text file with one prompt per line. Blank lines are skipped and lines are stripped of surrounding whitespace. |
| `--max-tokens` | int | `64` | Maximum tokens to generate per request. |
| `--output-dir` | path | `results` | Directory for `results.json` and `report.md`. Created if missing; existing files with those names are overwritten. |
| `--cost-per-1m-tokens` | float | none | USD per 1M generated tokens, used for cost metrics. |
| `--mock-ttft-ms` | float | `50.0` | Mock only: simulated TTFT in ms. |
| `--mock-tpot-ms` | float | `10.0` | Mock only: simulated per-token time in ms. |
| `--mock-jitter` | float | `0.1` | Mock only: fractional ± noise on each latency. |
| `--mock-seed` | int | `0` | Mock only: seed for deterministic output. |

The `--mock-*` flags are accepted but ignored when a real backend is selected.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Success. |
| `1` | No prompts found in the file, or `--model` missing for a real backend. |
| `2` | The selected engine's library is not installed, or invalid command-line arguments (argparse). |

On success the report is printed to stdout and the paths of the written files are printed last. A nonexistent prompts file raises a Python `FileNotFoundError`.

## Setup and usage

Requirements: Python 3 with a recent interpreter (the code uses `X | None` annotations under `from __future__ import annotations` and built-in generics such as `list[Any]`). The mock backend and the tests need nothing beyond `pytest`.

```bash
git clone https://github.com/KenilGopani/llm-inference-benchmark.git && cd llm-inference-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Mock run:

```bash
python -m bench.cli --backend mock --prompts prompts.example.txt \
    --max-tokens 32 --output-dir results --cost-per-1m-tokens 2.0
```

Mock run with different simulated latencies and seed:

```bash
python -m bench.cli --backend mock --prompts prompts.example.txt \
    --mock-ttft-ms 120 --mock-tpot-ms 25 --mock-jitter 0.2 --mock-seed 7
```

Real engines (needs a supported NVIDIA GPU and the engine installed; untested in this repository):

```bash
pip install vllm
python -m bench.cli --backend vllm --model <model-name-or-path> \
    --prompts prompts.example.txt --max-tokens 128 --output-dir results/vllm

pip install tensorrt-llm
python -m bench.cli --backend tensorrt-llm --model <model-name-or-path> \
    --prompts prompts.example.txt --output-dir results/trtllm

pip install "sglang[all]"
python -m bench.cli --backend sglang --model <model-name-or-path> \
    --prompts prompts.example.txt --output-dir results/sglang
```

Use a separate `--output-dir` per run, otherwise the next run overwrites the previous files. The `results/` directory is git-ignored.

Prompts file format, one prompt per line (`prompts.example.txt`):

```
Explain KV caching in one paragraph.
What is continuous batching?
Summarize speculative decoding.
```

## Example run (mock backend, synthetic)

This is genuine output of the command below, run on the mock backend (the only edit is the output path on the last line, which was a temporary directory when I ran it). **The values are synthetic.** They come from the simulated settings (50 ms TTFT, 10 ms TPOT, 10% jitter) and are not measurements of any model or hardware.

```bash
python -m bench.cli --backend mock --prompts prompts.example.txt \
    --max-tokens 32 --output-dir results --cost-per-1m-tokens 2.0
```

```
# Benchmark report

- Backend: `mock`
- Model: `n/a`
- Requests: 3  (max_tokens=32)
- Total tokens: 62
- Tokens/sec (sequential): 83.06
- Rate: $2.0 per 1M tokens
- Cost per token: $0.00000200
- Total cost: $0.000124

| Metric (ms) | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| TTFT | 50.66 | 50.38 | 51.95 | 52.09 |
| TPOT | 10.18 | 10.03 | 10.46 | 10.49 |
| Total latency | 248.83 | 251.04 | 348.48 | 357.14 |

> Synthetic data from the mock backend; not a measurement of any real model.

Wrote results/results.json and results/report.md
```

Reading it: with `--max-tokens 32` the mock's 8–64 token draw is capped at 32 per request, and the three requests together produced 62 tokens. The tokens/sec figure is simply 62 divided by the summed simulated latencies, and the total cost is 62 × $0.000002.

## Sample outputs

The [`examples/`](examples/) directory holds three sample runs on the mock backend, using 12 prompts about LLM inference (`examples/prompts.txt`), `--max-tokens 64`, and a rate of $2.0 per 1M tokens. **All of it is synthetic sample data for illustration; none of it is measured from a real engine.** The names describe the profile the mock settings loosely resemble, not anything that was actually run.

| Sample | Mock TTFT / TPOT | Tokens/sec | Resembles |
|---|---|---|---|
| [`baseline-fp16/`](examples/baseline-fp16/) | 120 ms / 18 ms | 47.28 | A typical FP16 single-stream profile |
| [`optimized-fp8/`](examples/optimized-fp8/) | 60 ms / 8 ms | 104.06 | A faster, optimized FP8-style profile |
| [`long-context/`](examples/long-context/) | 280 ms / 15 ms | 42.92 | Long prompts: slow first token |

Each directory has a `results.json` and a `report.md`. See [`examples/README.md`](examples/README.md) for the exact commands and the reasoning behind the settings.

## Output files

`results.json`:

```jsonc
{
  "backend": "mock",
  "model": "",
  "max_tokens": 32,
  "summary": {
    "num_requests": 3,
    "total_tokens": 62,
    "ttft_s":          { "mean": ..., "p50": ..., "p95": ..., "p99": ... },  // null if no request reported it
    "tpot_s":          { "mean": ..., "p50": ..., "p95": ..., "p99": ... },  // null if none available
    "total_latency_s": { "mean": ..., "p50": ..., "p95": ..., "p99": ... },
    "tokens_per_sec": ...,
    "cost_per_1m_tokens_usd": 2.0,   // null without --cost-per-1m-tokens
    "cost_per_token_usd": ...,       // null without --cost-per-1m-tokens
    "total_cost_usd": ...            // null without --cost-per-1m-tokens
  },
  "requests": [
    { "ttft_s": ..., "tpot_s": ..., "total_s": ..., "num_tokens": ..., "tokens_per_sec": ... }
  ]
}
```

`ttft_s` and `tpot_s` are `null` per request when unavailable. `report.md` contains the same summary rendered as Markdown, in milliseconds, and adds a synthetic-data notice when the backend is `mock`.

## Running the tests

```bash
pip install -r requirements.txt
pytest
```

The suite has 12 tests and runs on CPU in well under a second; it passed in the environment where this README was written. It covers:

- **Backends** (`tests/test_backends.py`): mock determinism, dependence on prompt/seed/`max_tokens`, exact latency with zero jitter, and the clear error when a real engine library is missing.
- **Metrics** (`tests/test_metrics.py`): percentile interpolation and error cases, TPOT and tokens/sec arithmetic, TTFT/TPOT staying `None` when not reported, aggregation and cost.
- **Runner and CLI** (`tests/test_runner_cli.py`): end-to-end run writing both output files, CLI smoke test (blank lines skipped), and exit code 2 with a "not installed" message when an engine is absent.

The real adapters are not exercised by the tests beyond the missing-library path, because that would need a GPU and the engines installed. Two tests skip or return early if the corresponding engine happens to be installed.

## Adding a backend

1. **Subclass `Backend`** in `bench/backends.py` and set a `name` (this appears in the output and report):

   ```python
   class MyEngineBackend(Backend):
       name = "myengine"

       def __init__(self, model: str) -> None:
           try:
               import myengine
           except ImportError as exc:
               raise _missing("myengine", "pip install myengine") from exc
           self._engine = myengine.load(model)
   ```

   Import the library inside `__init__`, not at module top, so the harness works without it. Use the `_missing(...)` helper to raise `BackendUnavailableError` with an install hint.

2. **Implement `generate`**, timing only the generation call:

   ```python
       def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
           start = time.perf_counter()
           out = self._engine.generate(prompt, max_tokens=max_tokens)
           total = time.perf_counter() - start
           return GenerationResult(tokens=list(out.token_ids), total_s=total, ttft_s=None)
   ```

   - Pass `ttft_s` only if the engine reports a real first-token time. Otherwise leave it `None` so TTFT/TPOT show `n/a`.
   - If the engine returns only a count, pass `tokens=[]` and set `num_tokens` explicitly (as the SGLang adapter does).

3. **Register it** in `REAL_BACKENDS` at the bottom of `bench/backends.py`:

   ```python
   REAL_BACKENDS = {
       ...,
       "myengine": MyEngineBackend,
   }
   ```

   The CLI builds its `--backend` choices from this dictionary, so no CLI change is needed. Real backends are constructed as `Backend(model)`; a backend needing extra constructor arguments also needs a change in `make_backend` in `bench/cli.py`.

4. **Add tests** in `tests/test_backends.py`: at minimum, the missing-library error path (see `test_real_backend_missing_library_raises_clear_error`), and a `GenerationResult` check using a fake engine object if you can stub the library.

## Limitations

- **Mock data is synthetic.** It validates the harness, not any engine.
- **Real adapters are unverified.** No GPU was available, so they have not been run against real engines; API details may differ between engine versions.
- **Sequential, single-stream only.** There is no concurrency, request-rate control, or batching, so tokens/sec is not a serving-throughput figure and says nothing about behavior under load.
- **TTFT/TPOT are limited by what the engine reports.** TensorRT-LLM and SGLang adapters never report TTFT; vLLM does only when its request metrics are populated. The harness does not use streaming to measure it.
- **No warmup and no repeats.** Each prompt is run once; first-request overhead is included.
- **Inconsistent decoding settings.** vLLM and SGLang are set to temperature 0; the TensorRT-LLM adapter uses the engine's default sampling. Outputs and token counts are not directly comparable across engines unless you align these.
- **Only output tokens are counted.** Input/prompt tokens are not measured, and cost uses a flat user-supplied rate.
- **Model load time is excluded**, and adapters do not explicitly shut down their engines.
- **Not packaged.** Run it from the repository root; there is no `pyproject.toml`, console script, or version pin for the engine libraries.
- **Minimal input handling.** Prompts are plain text lines; there is no dataset loader, chat template handling, or per-prompt `max_tokens`.

## Roadmap

Ideas, not commitments:

- Validate the vLLM, TensorRT-LLM and SGLang adapters on real GPUs and document tested versions.
- Streaming-based TTFT/TPOT measurement for engines that do not report first-token time.
- Concurrent load generation with configurable concurrency or request rate, and proper throughput reporting.
- Warmup requests and repeated runs with variance reporting.
- Aligned sampling parameters across engines, and input-token accounting.
- A `--realtime` flag for the mock backend, and an option for backend-specific constructor arguments.
- Packaging with `pyproject.toml` and a console entry point.
