import pytest

from bench.backends import GenerationResult
from bench.metrics import RequestMetrics, aggregate, percentile


def test_percentiles_linear_interpolation():
    data = [1, 2, 3, 4, 5]
    assert percentile(data, 0) == 1
    assert percentile(data, 50) == 3
    assert percentile(data, 100) == 5
    assert percentile(data, 25) == 2
    assert percentile([10, 20], 50) == 15
    assert percentile([5, 1, 3], 50) == 3  # unsorted input


def test_percentile_errors():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_request_metrics():
    m = RequestMetrics.from_result(GenerationResult(["a"] * 5, total_s=1.0, ttft_s=0.2))
    assert m.tpot_s == pytest.approx(0.2)
    assert m.tokens_per_sec == pytest.approx(5.0)


def test_missing_ttft_is_not_invented():
    m = RequestMetrics.from_result(GenerationResult(["a"] * 5, total_s=1.0))
    assert m.ttft_s is None and m.tpot_s is None


def test_aggregate_and_cost():
    reqs = [RequestMetrics(0.1, 0.01, 1.0, 100, 100.0), RequestMetrics(0.1, 0.01, 1.0, 100, 100.0)]
    a = aggregate(reqs, cost_per_1m_tokens=2.0)
    assert a["total_tokens"] == 200
    assert a["tokens_per_sec"] == pytest.approx(100.0)
    assert a["cost_per_token_usd"] == pytest.approx(2e-6)
    assert a["total_cost_usd"] == pytest.approx(4e-4)
    assert aggregate(reqs)["cost_per_token_usd"] is None
