import pytest

from bench.backends import BackendUnavailableError, MockBackend, VLLMBackend


def test_mock_is_deterministic():
    a, b = MockBackend(), MockBackend()
    r1, r2 = a.generate("hello", 32), b.generate("hello", 32)
    assert r1 == r2
    assert a.generate("hello", 32) == r1


def test_mock_depends_on_prompt_seed_and_max_tokens():
    assert MockBackend().generate("a", 32) != MockBackend().generate("b", 32)
    assert MockBackend(seed=1).generate("a", 32) != MockBackend(seed=0).generate("a", 32)
    assert MockBackend().generate("a", 3).num_tokens <= 3


def test_mock_latency_settings():
    r = MockBackend(ttft_ms=100, tpot_ms=20, jitter=0).generate("x", 64)
    assert r.ttft_s == pytest.approx(0.1)
    assert r.total_s == pytest.approx(0.1 + 0.02 * (r.num_tokens - 1))


def test_real_backend_missing_library_raises_clear_error():
    try:
        import vllm  # noqa: F401
    except ImportError:
        with pytest.raises(BackendUnavailableError, match="pip install vllm"):
            VLLMBackend("some-model")
    else:
        pytest.skip("vllm installed")
