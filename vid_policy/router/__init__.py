"""Qwen3.5-0.8B dynamic router and execution strategies (Appendix F / Tables S6-S7)."""

from vid_policy.router.qwen_router import (
    ADAPTED_LAYERS,
    LoRALinear,
    RouterDataset,
    adapter_state,
    binary_logits,
    format_router_prompt,
    load_router_model,
    restore_adapter,
)
from vid_policy.router.routing_strategies import (
    DynamicRouterScheduler,
    RoutingDecision,
    compute_h3_preference_score,
    normalize_router_state,
    policy_branch,
)

__all__ = [
    "ADAPTED_LAYERS",
    "LoRALinear",
    "RouterDataset",
    "load_router_model",
    "format_router_prompt",
    "binary_logits",
    "adapter_state",
    "restore_adapter",
    "normalize_router_state",
    "policy_branch",
    "compute_h3_preference_score",
    "RoutingDecision",
    "DynamicRouterScheduler",
]
