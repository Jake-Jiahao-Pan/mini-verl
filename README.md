# mini-verl

[![CI](https://github.com/Jake-Jiahao-Pan/mini-verl/actions/workflows/ci.yml/badge.svg)](https://github.com/Jake-Jiahao-Pan/mini-verl/actions/workflows/ci.yml)

A minimal, dependency-clean RLVR / GRPO post-training system built with custom Triton forward+backward autograd kernels and single-GPU colocation over [`lite-paged-infer`](https://github.com/Jake-Jiahao-Pan/lite-paged-infer).

Implemented directly on PyTorch, Triton, `safetensors`, and `torch.distributed` without wrapper frameworks (`trl`, `peft`, `accelerate`, or `deepspeed`).

![mini-verl architecture](docs/architecture.svg)

## Implemented Components

- **Triton Forward + Backward Autograd Kernels** (`src/mini_verl/kernels/`):
  - **Chunked Fused LogProb & Entropy** (`triton_chunked_logprob.py`): computes online LogSumExp, Shannon entropy, and analytical gradients over `[C, V]` logit tiles (`C = 128`) without materializing full `[N, 151936]` FP32 logits.
  - **RMSNorm, SwiGLU, RoPE, and GRPO Loss**: custom `torch.autograd.Function` wrappers saving minimal activations (recomputing `sigmoid(gate)` and `rstd` in backward) and implementing asymmetric PPO clipping (`clip_low`, `clip_high`) with unbiased Schulman `k3` KL divergence.
- **Train + Serve Single-GPU Colocation** (`src/mini_verl/rollout/lite_paged_worker.py`):
  - **In-Place W8A16 Weight Sync**: merges LoRA adapters (`W + (alpha / r) * B @ A`), re-quantizes INT8 per-channel scales, and copies tensors in-place into `PagedLLMEngine` persistent addresses so existing CUDA Graphs stay valid.
  - **Leader-Warmed Group Prefix Caching**: prefills one leader sequence per prompt group first to register prompt KV hashes in Automatic Prefix Caching (APC) before followers enter continuous batching.
  - **Optional `sleep()` / `wake()` Offloading**: releases rollout KV block pool and CUDA Graphs during backward passes when memory-constrained.
- **Actor & Optimizer Systems** (`src/mini_verl/models/`, `src/mini_verl/distributed/`):
  - **Zero-VRAM Reference LogProbs**: `disable_lora_adapters(actor)` sets adapter scales to zero during the KL reference forward pass instead of pinning a second BF16 model copy.
  - **Selective Layer Checkpointing & Gloo ZeRO-1/2**: per-block activation checkpointing (`actor_model.py`) paired with flat-buffer `ZeROShardedAdamW` supporting Stage-1 (`all_reduce`), Stage-2 (`reduce_scatter` + immediate `zero_grad`), tied-weight deduplication, and pinned CPU state offload.
- **Verifiable RLVR Rewards** (`src/mini_verl/rewards/`):
  - AST-safe `Countdown` evaluator enforcing exact integer multiset match (`Counter(used) == Counter(nums)`).
  - `GSM8K` verifier handling `####`, `\boxed{}`, and `<answer>` extraction with fraction/comma normalization.

## Measured Results (RTX 4070 Laptop GPU, Qwen2.5-0.5B-Instruct)

Hardware: `NVIDIA GeForce RTX 4070 Laptop GPU` (8 GB VRAM, WSL2 Ubuntu, PyTorch `2.10.0+cu128`, Triton `3.6.0`). All scripts and raw JSON logs live in [`benchmarks/`](benchmarks/results/).

### 1. Eliminating the 152K-Vocab Logits Wall & Triton Autograd Kernels

![Triton forward and backward ablation](benchmarks/results/triton_backward_ablation.png)

| Benchmark (`Qwen2.5-0.5B`, `V=151,936`, `H=896`, BF16) | PyTorch Eager | Triton (`chunk=128`) | Triton (`chunk=256`) |
| --- | --- | --- | --- |
| LogProb+Entropy Bwd (`N = 512` toks) | `1,789.5 MB` (`44.39 ms`) | `84.1 MB` (`20.05 ms`, `2.21x`) | `158.3 MB` (`13.02 ms`, `3.41x`) |
| LogProb+Entropy Bwd (`N = 1,024` toks) | `3,565.8 MB` (`87.76 ms`) | `77.7 MB` (`32.89 ms`, `2.67x`) | `151.9 MB` (`23.14 ms`, `3.79x`) |
| LogProb+Entropy Bwd (`N = 2,048` toks) | OOM | `81.6 MB` (`65.64 ms`) | `155.8 MB` (`46.15 ms`) |
| LogProb+Entropy Bwd (`N = 4,096` toks) | OOM | `88.3 MB` (`131.23 ms`) | `162.5 MB` (`92.16 ms`) |
| `RMSNorm` Fwd+Bwd (`2048 x 896`) | `1.149 ms` (`84.1 MB`) | `0.625 ms` (`39.1 MB`, `1.84x`) | — |
| `SwiGLU` Fwd+Bwd (`2048 x 4864`) | `1.353 ms` (`168.1 MB`) | `0.830 ms` (`149.1 MB`, `1.63x`) | — |
| `RoPE Q+K` Fwd+Bwd (`8 x 256`) | `1.381 ms` (`153.4 MB`) | `0.575 ms` (`147.6 MB`, `2.40x`) | — |
| `GRPO + k3 KL` Loss (`8,192` toks) | `3.688 ms` (`144.3 MB`) | `2.137 ms` (`143.9 MB`, `1.73x`) | — |

### 2. Colocation VRAM, APC Group Rollout & Multi-Rank ZeRO-1/2 Scaling

![Systems colocation and ZeRO scaling ablation](benchmarks/results/systems_ablation.png)

- **1-Step GRPO Latency (`4 prompts x G=4`, `max_new_tokens=96`, `4.10 s` total, `3,308 MB` VRAM)**:
  - Train Fwd+Bwd+Opt: `1.956 s` (`47.7%`)
  - W8A16 Paged Rollout: `1.230 s` (`30.0%`, `712.0 tok/s`, `93.75%` APC hit rate)
  - Chunked Old+Ref LogProbs: `0.709 s` (`17.3%`)
  - LoRA Merge + In-Place W8A16 Sync: `0.204 s` (`5.0%`; `0.107 s` W8A16 copy/requant)
  - Countdown AST Reward: `0.0016 s` (`< 0.1%`)
- **Leader-Warmed Group APC Rollout** (`4 prompts`, `~92` prompt tokens): raises APC cache hit rate from `0.0% -> 93.75%` (`G=4`) and `48.3% -> 97.2%` (`G=8`), lifting rollout throughput from `806.2 -> 889.0 tok/s` (`1.10x`).
- **8 GB Colocation VRAM Ablation** (`bsz=8, seq_len=256, mb=4`, isolated subprocess per configuration):
  - `Naive PyTorch LoRA` (no checkpointing, full logits, resident FP16 rollout): **OOM** (> 8 GB WDDM limit)
  - `+ Triton Ckpt & Chunked LogProb` (resident FP16 rollout): **OOM** under WDDM active KV/graph ceiling
  - `+ W8A16 Rollout + ZeRO-2 CPU Offload` (resident): **`3,145.4 MB`** peak VRAM
  - `+ W8A16 Rollout Sleep/Wake Colocation`: **`1,179.8 MB`** peak VRAM (`2.67x` below resident W8A16)
- **Gloo Multi-Process ZeRO Scaling** (`35.19M` LoRA params, `24L x 7` projections `rank=64`):
  - Per-rank optimizer state scales `402.75 MB (1 rank) -> 201.38 MB (2 ranks) -> 100.69 MB (4 ranks)`.
  - ZeRO-2 cuts per-step communication volume relative to ZeRO-1 (`335.63 -> 134.25 MB` at `2` ranks, `369.19 -> 201.38 MB` at `4` ranks).

### 3. End-to-End RLVR Training (`Qwen2.5-0.5B-Instruct` on Countdown-3)

40 GRPO steps (`4 prompts/step x G=8 = 1,280` trajectories, `LoRA rank=16`, `lr=2e-5`, `kl_coef=0.02`, `entropy_coef=0.01`, `micro_batch_size=4`) on disjoint train (`seed=42`) and held-out test (`N=100`, `seed=999`) splits:

![GRPO RLVR training curves on Qwen2.5-0.5B-Instruct](benchmarks/results/rlvr_training.png)

| Checkpoint | Held-Out Exact Acc (`N=100`) | Mean Reward `[0, 1]` | Mean Rollout Speed | Mean APC Hit Rate | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| Step 0 (Base `Qwen2.5-0.5B-Instruct`) | `20.0%` | `0.273` | — | — | — |
| Step 10 | `34.0%` | `0.406` | — | — | — |
| Step 40 (Final, `200.7 s` wall time) | **`34.0%` (`+14.0 pp`)** | **`0.406`** | `1,034.7 tok/s` | `96.51%` | `3,327.4 MB` |

Sample held-out predictions (`seed=999`) before vs. after training:
- `nums=[17, 7, 6], target=30`: Step 0 `'17 + 7 - 6 = 27'` -> Step 40 `'17 + 7 + 6'` (exact)
- `nums=[21, 16, 15], target=52`: Step 0 `'15 + 16 - 21 = 10'` -> Step 40 `'21 + 16 + 15'` (exact)

## Quickstart & Reproduction

```bash
# Editable install + dev/unit test check (works on CPU CI and CUDA GPUs)
pip install -e ".[dev]"
python -m unittest discover -s tests -v

# 1. Triton backward kernels & 152K-vocab memory wall benchmark
PYTHONPATH=src python benchmarks/bench_triton_memory_and_speed.py

# 2. Colocation VRAM, APC group rollout, stage latency & Gloo ZeRO scaling
PYTHONPATH=src python benchmarks/bench_systems_colocation.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

# 3. 40-step GRPO Countdown training + held-out evaluation
PYTHONPATH=src python benchmarks/run_rlvr_training.py --model-dir /path/to/Qwen2.5-0.5B-Instruct
```

## Known Limitations & Scope

- **Single-GPU + WSL2 WDDM Focus**: Training and colocation benchmarks were run on a single 8 GB RTX 4070 Laptop GPU under WSL2 WDDM (`~6.0 GiB` usable commit headroom). Multi-rank `ZeROShardedAdamW` scaling was verified across 1–4 Gloo CPU ranks via `torch.multiprocessing.spawn`, not across multi-node NCCL clusters.
- **Zero-SFT Format Emergence on 0.5B**: Running pure GRPO without cold-start SFT kept `Qwen2.5-0.5B-Instruct` in terse 11–14 token equation completions (`0%` `<think>/<answer>` XML formatting), plateauing single-step arithmetic guessing at `34%` on 3-operand Countdown.
- **LoRA Sync & Sleep Trade-Off**: `export_merged_hf_state_dict()` materializes dense merged weights momentarily before INT8 re-quantization (`~0.10 s` merge + `~0.11 s` W8A16 copy on `0.5B`). Enabling `colocate_sleep=True` cuts peak VRAM from `3,145 MB` to `1,180 MB` at the cost of reconstructing the `PagedLLMEngine` and CUDA Graphs on `wake()`.

## Repository Layout

```text
mini-verl/
├── src/mini_verl/
│   ├── kernels/        # Triton autograd fwd+bwd (ChunkedLogProb, RMSNorm, SwiGLU, RoPE, GRPOLoss)
│   ├── models/         # ActorCausalLM (meta load + checkpointing) and LoRA toggle/merge
│   ├── distributed/    # Gloo/NCCL ZeRO Stage-1/2 AdamW + pinned CPU offload
│   ├── rollout/        # LitePagedRolloutWorker (APC + W8A16 in-place sync + sleep/wake)
│   ├── rewards/        # AST-safe Countdown and GSM8K verifiable evaluators
│   └── trainer/        # GRPO advantages, trajectory packing, and colocated train_step
├── benchmarks/         # Real GPU ablation and RLVR training scripts + saved JSON/PNG outputs
├── docs/               # Architecture overview and SVG diagram
└── tests/              # CUDA kernel parity, Gloo ZeRO sharding, and CPU/CUDA GRPO tests
```

For architectural equations and dataflow details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
