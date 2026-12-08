# Sample outputs

**All of the data in this directory is synthetic sample data for illustration. It is not measured from any real engine, model, or hardware.** Every run uses the `mock` backend, which fabricates tokens and computes latencies from the settings passed on the command line. The labels "FP16", "FP8" and "long-context" only describe the *kind of profile* the settings are meant to resemble; no FP16 or FP8 model was run, and nothing here says how any real engine performs. Each `report.md` carries the mock backend's own synthetic-data notice, and that notice is left in place.

## What each sample is

| Directory | Mock settings | Profile it loosely resembles |
|---|---|---|
| `baseline-fp16/` | TTFT 120 ms, TPOT 18 ms | A typical FP16 single-stream serving profile |
| `optimized-fp8/` | TTFT 60 ms, TPOT 8 ms | A faster, optimized FP8-style profile |
| `long-context/` | TTFT 280 ms, TPOT 15 ms | Long prompts: slow first token, moderate decode |

Each directory contains `results.json` (per-request and aggregate data) and `report.md` (the Markdown summary). `prompts.txt` holds the 12 prompts about LLM inference topics that all three runs share.

## Commands used

Run from the repository root:

```bash
python -m bench.cli --backend mock --prompts examples/prompts.txt \
    --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --mock-ttft-ms 120 --mock-tpot-ms 18 --output-dir examples/baseline-fp16

python -m bench.cli --backend mock --prompts examples/prompts.txt \
    --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --mock-ttft-ms 60 --mock-tpot-ms 8 --output-dir examples/optimized-fp8

python -m bench.cli --backend mock --prompts examples/prompts.txt \
    --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --mock-ttft-ms 280 --mock-tpot-ms 15 --output-dir examples/long-context
```

The jitter and seed were left at the CLI defaults, so re-running these commands should reproduce the same files (the mock backend is deterministic for a given seed and prompt).

## Why these settings look plausible

These are illustrative choices, not calibrated to any measurement:

- **baseline-fp16**: a first token in the low hundreds of milliseconds and roughly 18 ms per output token (about 55 tokens/s per stream) is the sort of single-stream shape people commonly describe for a mid-sized model at 16-bit precision.
- **optimized-fp8**: lower-precision weights mean less memory traffic per decoded token, and decode is typically memory-bandwidth bound, so a smaller TPOT and a somewhat smaller TTFT are the direction one would expect. The factors chosen (about 2x on TTFT, about 2x on TPOT) are round numbers picked for readability, not a claim about any FP8 speedup.
- **long-context**: prefill work grows with prompt length, so TTFT is raised well above the baseline while TPOT stays near the baseline (slightly lower here, since the profile is not tied to the FP16 one). Note the mock still uses the same short prompts; only the settings change, so this models the *shape* of a long-context profile, not actual long inputs.

Because the mock backend simply applies these numbers (plus small jitter), the results mostly echo the settings back. They are useful for seeing what a report and `results.json` look like, not for drawing any conclusion about engines or quantization.

## What to look at

Open any `report.md` for the summary table (TTFT, TPOT, total latency at mean/p50/p95/p99, tokens/sec, and cost at the $2.0 per 1M token rate used), or `results.json` for the full per-request records.
