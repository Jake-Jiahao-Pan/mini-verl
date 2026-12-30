"""mini-verl: Lightweight GRPO/RLVR post-training engine in PyTorch and Triton."""

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.kernels import (
    TRITON_AVAILABLE,
    triton_chunked_log_probs,
    triton_grpo_loss,
    triton_rms_norm,
    triton_rope,
    triton_swiglu,
)
from mini_verl.models import (
    ActorCausalLM,
    LoRALinear,
    TransformerConfig,
    disable_lora_adapters,
    export_merged_hf_state_dict,
    inject_lora,
    load_hf_actor_model,
)
from mini_verl.rewards import (
    CountdownProblem,
    GSM8KProblem,
    generate_countdown_dataset,
    load_gsm8k_problems,
    score_countdown_completion,
    score_gsm8k_completion,
)
from mini_verl.rollout import LitePagedRolloutWorker, PyTorchActorRolloutWorker
from mini_verl.trainer import GRPOConfig, GRPOStepMetrics, GRPOTrainer

__all__ = [
    "TRITON_AVAILABLE",
    "triton_rms_norm",
    "triton_swiglu",
    "triton_rope",
    "triton_chunked_log_probs",
    "triton_grpo_loss",
    "TransformerConfig",
    "ActorCausalLM",
    "LoRALinear",
    "inject_lora",
    "disable_lora_adapters",
    "export_merged_hf_state_dict",
    "load_hf_actor_model",
    "ZeROShardedAdamW",
    "CountdownProblem",
    "GSM8KProblem",
    "generate_countdown_dataset",
    "load_gsm8k_problems",
    "score_countdown_completion",
    "score_gsm8k_completion",
    "LitePagedRolloutWorker",
    "PyTorchActorRolloutWorker",
    "GRPOConfig",
    "GRPOStepMetrics",
    "GRPOTrainer",
]
