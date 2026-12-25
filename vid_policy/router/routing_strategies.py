"""Dynamic routing strategies and reversible policy switching (Appendix F / Tables S6-S7).

Implements:
  - ``k1``: query router at every action chunk, selecting H3 iff ``z_H > z_N``.
  - ``k3``: query router once every 3 action chunks and hold the decision in between.
  - ``score_budget``: compute H3 preference score ``s_t = softmax([z_N, z_H])[1]``
    and invoke H3 only when ``s_t > threshold``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Callable, Iterator

import numpy as np


def normalize_router_state(raw_state47: np.ndarray, statistics: dict[str, Any]) -> np.ndarray:
    """Min-max normalize a 47-D robot state into ``[-1, 1]`` using dataset statistics."""
    raw = np.asarray(raw_state47, dtype=np.float64).reshape(47)
    low = np.asarray(statistics["min"], dtype=np.float64)
    high = np.asarray(statistics["max"], dtype=np.float64)
    if low.shape != (47,) or high.shape != (47,) or not np.isfinite(raw).all():
        raise ValueError("Invalid robot state or normalization statistics shape")
    mask = low != high
    result = np.zeros(47, dtype=np.float64)
    result[mask] = (raw[mask] - low[mask]) / (high[mask] - low[mask])
    result[mask] = 2.0 * result[mask] - 1.0
    return result.astype(np.float32).reshape(1, 47)


@contextmanager
def policy_branch(model: Any, choose_h3: bool) -> Iterator[None]:
    """Temporarily route an attached WALA model to Native or WALA+H3 execution.

    When ``choose_h3=False``, disables both the video injection branch and newly
    added language LoRA layers, and suppresses H3 client calls.
    """
    injector = model.h3_wala_injector
    previous = model.h3_wala_client, injector.h3_enabled, injector.lora_enabled
    injector.clear_features()
    try:
        injector.h3_enabled = injector.lora_enabled = bool(choose_h3)
        if not choose_h3:
            model.h3_wala_client = None
        elif model.h3_wala_client is None:
            raise RuntimeError("H3 client must be configured when choose_h3=True")
        yield
    finally:
        injector.clear_features()
        model.h3_wala_client, injector.h3_enabled, injector.lora_enabled = previous


def compute_h3_preference_score(logit_native: float, logit_h3: float) -> float:
    """Compute ``s_t = exp(z_H) / (exp(z_N) + exp(z_H))`` in a numerically stable way."""
    z_n = float(logit_native)
    z_h = float(logit_h3)
    if not (math.isfinite(z_n) and math.isfinite(z_h)):
        raise ValueError(f"Non-finite router logits: native={z_n}, h3={z_h}")
    diff = max(-80.0, min(80.0, z_h - z_n))
    return 1.0 / (1.0 + math.exp(-diff))


@dataclass
class RoutingDecision:
    choose_h3: bool
    strategy: str
    score: float | None
    queried_router: bool
    chunk_index: int
    threshold: float | None = None


class DynamicRouterScheduler:
    """Stateful chunk-level scheduler supporting ``k1``, ``k3``, and ``score_budget``."""

    VALID_STRATEGIES = ("k1", "k3", "score_budget", "always_h3", "always_native")

    def __init__(self, strategy: str = "score_budget", *, threshold: float = 0.5) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; expected one of {self.VALID_STRATEGIES}")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.strategy = strategy
        self.threshold = float(threshold)
        self._chunk_index = 0
        self._cached_decision: bool | None = None
        self._cached_score: float | None = None

    def reset(self) -> None:
        self._chunk_index = 0
        self._cached_decision = None
        self._cached_score = None

    def step(self, query_fn: Callable[[], tuple[float, float]]) -> RoutingDecision:
        """Return the routing decision for the current action chunk.

        Args:
            query_fn: Zero-argument callable returning ``(logit_native, logit_h3)``.
                Only invoked when the current strategy requires querying the router.
        """
        idx = self._chunk_index
        self._chunk_index += 1

        if self.strategy == "always_h3":
            return RoutingDecision(True, self.strategy, None, False, idx)
        if self.strategy == "always_native":
            return RoutingDecision(False, self.strategy, None, False, idx)

        if self.strategy == "k3" and (idx % 3 != 0) and self._cached_decision is not None:
            return RoutingDecision(
                self._cached_decision, self.strategy, self._cached_score, False, idx
            )

        logit_native, logit_h3 = query_fn()
        score = compute_h3_preference_score(logit_native, logit_h3)
        if self.strategy == "score_budget":
            choose_h3 = score > self.threshold
            threshold = self.threshold
        else:
            choose_h3 = float(logit_h3) > float(logit_native)
            threshold = None

        self._cached_decision = choose_h3
        self._cached_score = score
        return RoutingDecision(choose_h3, self.strategy, score, True, idx, threshold=threshold)
