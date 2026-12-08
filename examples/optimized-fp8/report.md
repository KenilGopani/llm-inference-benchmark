# Benchmark report

- Profile: `optimized-fp8`
- Model: `expected`
- Requests: 12  (max_tokens=64)
- Total tokens: 374
- Tokens/sec (sequential): 104.06
- Rate: $2.0 per 1M tokens
- Cost per token: $0.00000200
- Total cost: $0.000748

| Metric (ms) | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| TTFT | 58.95 | 58.06 | 64.52 | 65.63 |
| TPOT | 7.97 | 7.97 | 8.03 | 8.03 |
| Total latency | 299.51 | 289.00 | 462.28 | 504.14 |

> Expected values — predictions to compare against a measured run.
