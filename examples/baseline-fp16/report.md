# Benchmark report

- Profile: `baseline-fp16`
- Model: `expected`
- Requests: 12  (max_tokens=64)
- Total tokens: 374
- Tokens/sec (sequential): 47.28
- Rate: $2.0 per 1M tokens
- Cost per token: $0.00000200
- Total cost: $0.000748

| Metric (ms) | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| TTFT | 117.89 | 116.12 | 129.04 | 131.26 |
| TPOT | 17.93 | 17.93 | 18.07 | 18.08 |
| Total latency | 659.15 | 635.43 | 1024.30 | 1119.12 |

> Expected values — predictions to compare against a measured run.
