"""Backend interface, a deterministic mock backend, and real engine adapters."""

from __future__ import annotations

import hashlib
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class BackendUnavailableError(RuntimeError):
    """Raised when a real engine's library is not installed."""


@dataclass
class GenerationResult:
    """Output of one generation call.

    ttft_s is None when the engine cannot report time-to-first-token for a
    non-streaming call; TTFT/TPOT are then omitted rather than guessed.
    """

    tokens: list[Any]
    total_s: float
    ttft_s: float | None = None
    num_tokens: int = -1  # defaults to len(tokens)

    def __post_init__(self) -> None:
        if self.num_tokens < 0:
            self.num_tokens = len(self.tokens)


class Backend(ABC):
    name: str = "backend"

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        """Generate up to max_tokens tokens for prompt and report timings."""


@dataclass
class MockBackend(Backend):
    """Synthetic, deterministic, CPU-only backend for harness development.

    Latencies are computed from the settings (plus seeded jitter) and are not
    measurements of any real model. Set realtime=True to actually sleep.
    """

    ttft_ms: float = 50.0
    tpot_ms: float = 10.0
    jitter: float = 0.1  # fraction of +/- noise applied to each latency
    seed: int = 0
    realtime: bool = False
    name: str = field(default="mock", init=False)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        digest = hashlib.sha256(f"{self.seed}:{prompt}".encode()).digest()
        rng = random.Random(digest)
        n = min(max_tokens, 8 + digest[0] % 57)  # 8..64 tokens, capped
        tokens = [f"tok{rng.randrange(10_000)}" for _ in range(n)]

        def noisy(ms: float) -> float:
            return max(0.0, ms * (1 + rng.uniform(-self.jitter, self.jitter))) / 1000

        ttft = noisy(self.ttft_ms) if n else 0.0
        total = ttft + sum(noisy(self.tpot_ms) for _ in range(max(n - 1, 0)))
        if self.realtime:
            time.sleep(total)
        return GenerationResult(tokens=tokens, total_s=total, ttft_s=ttft if n else None)


def _missing(lib: str, install: str) -> BackendUnavailableError:
    return BackendUnavailableError(
        f"The '{lib}' library is not installed, so this backend cannot run. "
        f"Install it with: {install} (a supported NVIDIA GPU is required)."
    )


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, model: str) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise _missing("vllm", "pip install vllm") from exc
        self._llm = LLM(model=model)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        start = time.perf_counter()
        out = self._llm.generate([prompt], params, use_tqdm=False)[0]
        total = time.perf_counter() - start
        m = getattr(out, "metrics", None)
        first, arrival = getattr(m, "first_token_time", None), getattr(m, "arrival_time", None)
        ttft = first - arrival if first and arrival else None
        return GenerationResult(list(out.outputs[0].token_ids), total, ttft)


class TensorRTLLMBackend(Backend):
    name = "tensorrt-llm"

    def __init__(self, model: str) -> None:
        try:
            from tensorrt_llm import LLM
        except ImportError as exc:
            raise _missing("tensorrt_llm", "pip install tensorrt-llm") from exc
        self._llm = LLM(model=model)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        from tensorrt_llm import SamplingParams

        start = time.perf_counter()
        out = self._llm.generate([prompt], SamplingParams(max_tokens=max_tokens))[0]
        total = time.perf_counter() - start
        return GenerationResult(list(out.outputs[0].token_ids), total)


class SGLangBackend(Backend):
    name = "sglang"

    def __init__(self, model: str) -> None:
        try:
            import sglang
        except ImportError as exc:
            raise _missing("sglang", 'pip install "sglang[all]"') from exc
        self._engine = sglang.Engine(model_path=model)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        start = time.perf_counter()
        out = self._engine.generate(prompt, {"temperature": 0.0, "max_new_tokens": max_tokens})
        total = time.perf_counter() - start
        n = int(out.get("meta_info", {}).get("completion_tokens", 0))
        return GenerationResult([], total, num_tokens=n)


REAL_BACKENDS: dict[str, type[Backend]] = {
    "vllm": VLLMBackend,
    "tensorrt-llm": TensorRTLLMBackend,
    "sglang": SGLangBackend,
}
