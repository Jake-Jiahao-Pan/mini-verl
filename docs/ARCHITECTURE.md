# Architecture Overview

`mini-verl` implements an RLVR / GRPO post-training loop on top of custom Triton forward/backward autograd operators and colocated `lite-paged-infer` generation (`PagedLLMEngine`). All components under `src/mini_verl/` depend only on PyTorch, Triton, `safetensors`, `transformers` tokenizer/config assets, and `datasets` (for loading `openai/gsm8k`); there are no external RL or PEFT wrapper dependencies (`trl`, `peft`, `accelerate`, `deepspeed`).

## Module Map

- `src/mini_verl/kernels/`: custom `torch.autograd.Function` Triton kernels:
  - `triton_chunked_logprob.py`: single-pass online LogSumExp + Shannon entropy forward over `[C, V]` logit tiles, plus two-kernel fused backward (`_chunked_logp_ent_bwd_logits_kernel` overwriting `dlogits` in-place via `p * (dent * (-T * logp_c - H) + scale)` followed by `dlogits @ W_lm` and `dlogits^T @ h_chunk`).
  - `triton_rmsnorm.py`: per-row RMSNorm forward (caching scalar `rstd` per token) and deterministic two-stage partial-sum weight-gradient backward.
  - `triton_swiglu.py`: saves only `(gate, up)` activations and recomputes `sigmoid(gate)` in registers during backward.
  - `triton_rope.py`: half-split Rotary Position Embedding over `(q, k)` (`+theta` forward, transpose `-theta` backward).
  - `triton_grpo_loss.py`: asymmetric PPO/DAPO clipping (`clip_low`, `clip_high`) combined with unbiased Schulman `k3` KL penalty `exp(ref - cur) - (ref - cur) - 1`.
- `src/mini_verl/models/`:
  - `actor_model.py`: HuggingFace `qwen2` / `llama` decoder-only causal LM initialized via `meta` device + 16K-row chunked `safetensors` memory mapping, with optional per-layer `torch.utils.checkpoint` and `forward_log_probs` chunking.
  - `lora.py`: custom `LoRALinear` adapters, `disable_lora_adapters(actor)` context manager for zero-VRAM reference log-probability passes, and `export_merged_hf_state_dict()` to materialize `W + (alpha / rank) * B @ A`.
- `src/mini_verl/distributed/zero_optimizer.py`:
  - `ZeROShardedAdamW`: flat-buffer parameter partitioning with Stage-1 (`all_reduce` buckets) and Stage-2 (`reduce_scatter` + immediate `zero_grad`) over Gloo/NCCL, tied-parameter `id(p)` deduplication, and optional pinned CPU master/momentum state offloading.
- `src/mini_verl/rollout/lite_paged_worker.py`:
  - `LitePagedRolloutWorker`: drives `lite_paged_infer.PagedLLMEngine`, warms one leader sequence per prompt group so followers hit cached prefix KV blocks (`leader_prefix_warm=True`), performs CUDA-graph address-preserving `.copy_()` in-place weight and INT8 scale updates (`sync_weights_inplace`), and supports `sleep()` / `wake()` memory release during training.
  - `PyTorchActorRolloutWorker`: CPU fallback generator for CI and non-CUDA environments.
- `src/mini_verl/rewards/`:
  - `countdown.py`: deterministic Countdown puzzle generator + AST-safe evaluator checking integer multiset equivalence (`Counter(used) == Counter(nums)`) and format compliance (`<think>...</think><answer>...</answer>`).
  - `gsm8k.py`: `####`, `\boxed{}`, and `<answer>` parser with fraction/comma normalization.
- `src/mini_verl/trainer/grpo_trainer.py`:
  - `compute_grpo_advantages`, `build_trajectory_batch`, and `GRPOTrainer.train_step` orchestrating rollout -> verifier -> old/ref logprobs -> micro-batched Triton GRPO backward -> ZeRO step -> in-place rollout weight sync.

## Key Engineering Choices

1. **Eliminating the 152K-Vocab Materialization Wall**: Standard PyTorch `F.log_softmax(h @ W.T)` over `V = 151936` materializes `[N, V]` FP32 logits, log-probabilities, probabilities, and autograd gradient buffers (`3.57 GB` extra VRAM at `N = 1024`, OOM at `N >= 2048` on an 8 GB GPU). Processing sequence chunks `C = 128` keeps peak activation buffers bounded to a single `[C, V]` logit tile (`~78-88 MB` regardless of sequence count `N`).
2. **CUDA Graph-Safe W8A16 In-Place Weight Sync**: Rather than reconstructing `PagedLLMEngine` or re-capturing CUDA decode/piecewise graphs every policy step, `sync_weights_inplace` re-quantizes merged linear weights into INT8 per-channel tensors and copies directly into the rollout model's persistent `.data` storage addresses, then clears stale APC prefix hashes.
3. **Leader-Warmed Group Prefix Sharing**: In GRPO with group size `G`, admitting all `G` copies of the same prompt simultaneously into `ContinuousBatchScheduler` fails to match un-prefilled prefix hashes in the initial batch. Prefilling 1 leader per prompt first registers full prefix KV hashes in the block pool before followers enter scheduling.
4. **Zero-VRAM Reference Policy**: Under LoRA post-training, `disable_lora_adapters(actor)` temporarily sets `lora_scale = 0.0` for the reference KL pass instead of holding a second frozen BF16 reference model (`~950 MB`) in VRAM.
