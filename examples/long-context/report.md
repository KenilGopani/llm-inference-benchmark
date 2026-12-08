# Benchmark report

- Profile: `long-context`
- Model: `expected`
- Requests: 12  (max_tokens=64)
- Total tokens: 374
- Tokens/sec (sequential): 42.92
- Rate: $2.0 per 1M tokens
- Cost per token: $0.00000200
- Total cost: $0.000748

| Metric (ms) | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| TTFT | 275.09 | 270.94 | 301.10 | 306.26 |
| TPOT | 14.94 | 14.94 | 15.06 | 15.06 |
| Total latency | 726.13 | 707.27 | 1043.58 | 1115.05 |

> Expected values — predictions to compare against a measured run.
