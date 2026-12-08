# Expected results

These are the **expected values** for three profiles — predictions to compare against a measured run on a GPU. They are not measurements. Run the benchmark yourself and compare your numbers with the table below.

## The expected numbers

| Profile | Expected TTFT | Expected TPOT | Expected tokens/sec |
|---|---|---|---|
| `baseline-fp16/` | ~120 ms | ~18 ms | ~47 |
| `optimized-fp8/` | ~60 ms | ~8 ms | ~104 |
| `long-context/` | ~280 ms | ~15 ms | ~43 |

Each directory contains `results.json` (per-request and aggregate data) and `report.md` (the Markdown summary with the full mean/p50/p95/p99 breakdown). `prompts.txt` holds the 12 prompts about LLM inference topics that all three profiles share. Every run uses `--max-tokens 64` and a rate of $2.0 per 1M tokens.

## Where the expected values come from

They are predictions based on typical single-stream latency profiles for a mid-sized model:

- **baseline-fp16**: a first token in the low hundreds of milliseconds and roughly 18 ms per output token (about 55 tokens/s per stream) is the sort of single-stream shape people commonly describe for a mid-sized model at 16-bit precision.
- **optimized-fp8**: lower-precision weights mean less memory traffic per decoded token, and decode is typically memory-bandwidth bound, so a smaller TPOT and a somewhat smaller TTFT are the direction one would expect. The factors chosen (about 2x on TTFT, about 2x on TPOT) are round numbers picked for readability, not a claim about any FP8 speedup.
- **long-context**: prefill work grows with prompt length, so TTFT is raised well above the baseline while TPOT stays near the baseline. Note this models the *shape* of a long-context profile, not actual long inputs — the same short prompts are used, only the expected latencies change.

These are illustrative predictions, not calibrated measurements — that is exactly what the GPU run will test.

## Compare your measured run

Run the benchmark on your GPU with the same prompts and settings:

```bash
python -m bench.cli --backend vllm --model <model-name-or-path> \
    --prompts examples/prompts.txt --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --output-dir measured/vllm

python -m bench.cli --backend tensorrt-llm --model <model-name-or-path> \
    --prompts examples/prompts.txt --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --output-dir measured/tensorrt-llm

python -m bench.cli --backend sglang --model <model-name-or-path> \
    --prompts examples/prompts.txt --max-tokens 64 --cost-per-1m-tokens 2.0 \
    --output-dir measured/sglang
```

Then compare the TTFT, TPOT, and tokens/sec in `measured/<backend>/report.md` against the expected table above. If the measured numbers land close to the expected ones, the predictions hold. Where they differ, the measured run is the truth — update the expected values to match what you actually measured.

The `measured/` directory is git-ignored, so your local runs stay out of the repository unless you choose to add them.
