from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import sys
import time
from typing import Any

import torch

from mini_verl.models.actor_model import ActorCausalLM


@dataclass
class RolloutOutput:
    prompt_token_ids: list[int]
    response_token_ids: list[int]
    throughput_tok_s: float = 0.0


@dataclass
class RolloutBatchStats:
    rollout_time_s: float
    total_generated_tokens: int
    throughput_tok_s: float
    prefix_cache_hit_rate: float
    peak_vram_mb: float


def _ensure_lite_paged_infer_importable() -> None:
    try:
        import lite_paged_infer  # noqa: F401
        return
    except ImportError:
        pass
    # Check sibling scratch directory if installed in editable multi-repo workspace layout
    candidates = [
        Path(__file__).resolve().parents[4] / "lite-paged-infer" / "src",
        Path(__file__).resolve().parents[3].parent / "lite-paged-infer" / "src",
    ]
    for cand in candidates:
        if (cand / "lite_paged_infer").is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            return


class LitePagedRolloutWorker:
    """Rollout worker driving lite-paged-infer PagedLLMEngine with in-place weight sync & sleep."""

    def __init__(
        self,
        model_dir: str | Path,
        num_blocks: int = 512,
        block_size: int = 16,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 2048,
        weight_quant: str = "int8",
        kv_quant: str = "none",
        use_cuda_graph: bool = True,
        colocate_sleep: bool = False,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        _ensure_lite_paged_infer_importable()
        from lite_paged_infer.engine.paged_engine import PagedLLMEngine
        from lite_paged_infer.engine.request import GenerationRequest, SamplingParams
        from lite_paged_infer.kernels import quantize_weight_int8_per_channel
        from lite_paged_infer.model.hf_loader import load_hf_weights

        self._PagedLLMEngine = PagedLLMEngine
        self._GenerationRequest = GenerationRequest
        self._SamplingParams = SamplingParams
        self._quant_w8 = quantize_weight_int8_per_channel
        self._load_hf_weights = load_hf_weights

        self.model_dir = Path(model_dir)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.weight_quant = weight_quant
        self.kv_quant = kv_quant
        self.use_cuda_graph = use_cuda_graph
        self.colocate_sleep = colocate_sleep
        self.device = torch.device(device)
        self.dtype = dtype

        self.engine: Any = None
        self.is_sleeping = False
        self._pending_state_dict: dict[str, torch.Tensor] | None = None
        self._build_engine()

    def _build_engine(self) -> None:
        use_triton = self.device.type == "cuda"
        model = self._load_hf_weights(self.model_dir, device=self.device, dtype=self.dtype)
        self.engine = self._PagedLLMEngine(
            model=model,
            num_blocks=self.num_blocks,
            block_size=self.block_size,
            max_num_seqs=self.max_num_seqs,
            max_num_batched_tokens=self.max_num_batched_tokens,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            kv_dtype=self.dtype,
            kv_quant=self.kv_quant,
            weight_quant=self.weight_quant,
            use_triton=use_triton,
            use_flash_decoding=True,
            use_cuda_graph=bool(self.use_cuda_graph and use_triton),
        )
        if self._pending_state_dict is not None:
            self.sync_weights_inplace(self._pending_state_dict)
            self._pending_state_dict = None
        if self.use_cuda_graph and use_triton:
            self.engine.warmup_cuda_graphs()
        self.is_sleeping = False

    def sleep(self) -> None:
        """Release rollout KV pool and CUDA Graph memory during actor backward/optimizer step."""
        if not self.colocate_sleep or self.engine is None or self.is_sleeping:
            return
        self.engine.close()
        self.engine = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self.is_sleeping = True

    def wake(self) -> None:
        if self.engine is None:
            self._build_engine()
        self.is_sleeping = False

    def invalidate_prefix_cache(self) -> None:
        """Clear APC hashes after policy weight updates while preserving intra-step group sharing."""
        if self.engine is None:
            return
        alloc = self.engine.block_manager.allocator
        alloc.block_to_hash.clear()
        alloc.hash_to_block.clear()
        alloc.prefix_cache_lookups = 0
        alloc.prefix_cache_hits = 0

    @torch.no_grad()
    def sync_weights_inplace(self, hf_state_dict: dict[str, torch.Tensor]) -> float:
        """Overwrite rollout buffers in-place so existing CUDA Graph memory addresses stay valid."""
        t0 = time.perf_counter()
        if self.engine is None:
            # Save merged CPU/GPU snapshot to apply on wake().
            self._pending_state_dict = {
                k: v.detach().cpu() if v.device != self.device else v.detach().clone()
                for k, v in hf_state_dict.items()
            }
            return time.perf_counter() - t0

        r_model = self.engine.model
        dt = self.dtype
        dev = self.device

        def _get(key: str) -> torch.Tensor:
            return hf_state_dict[key].detach().to(device=dev, dtype=dt)

        for idx, layer in enumerate(r_model.model.layers):
            pfx = f"model.layers.{idx}"
            layer.input_layernorm.weight.data.copy_(_get(f"{pfx}.input_layernorm.weight"))
            layer.post_attention_layernorm.weight.data.copy_(
                _get(f"{pfx}.post_attention_layernorm.weight")
            )

            attn = layer.self_attn
            q_w = _get(f"{pfx}.self_attn.q_proj.weight")
            k_w = _get(f"{pfx}.self_attn.k_proj.weight")
            v_w = _get(f"{pfx}.self_attn.v_proj.weight")
            o_w = _get(f"{pfx}.self_attn.o_proj.weight")
            qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()

            if attn._qkv_w8 is not None and attn._qkv_s is not None:
                wq, ws = self._quant_w8(qkv_w)
                attn._qkv_w8.copy_(wq)
                attn._qkv_s.copy_(ws)
                owq, ows = self._quant_w8(o_w)
                assert attn._o_w8 is not None and attn._o_s is not None
                attn._o_w8.copy_(owq)
                attn._o_s.copy_(ows)
            elif attn._qkv_weight is not None:
                attn._qkv_weight.copy_(qkv_w)
                assert attn.o_proj.weight is not None
                attn.o_proj.weight.data.copy_(o_w)

            if f"{pfx}.self_attn.q_proj.bias" in hf_state_dict and attn._qkv_bias is not None:
                q_b = _get(f"{pfx}.self_attn.q_proj.bias")
                k_b = _get(f"{pfx}.self_attn.k_proj.bias")
                v_b = _get(f"{pfx}.self_attn.v_proj.bias")
                attn._qkv_bias.copy_(torch.cat([q_b, k_b, v_b], dim=0))

            mlp = layer.mlp
            g_w = _get(f"{pfx}.mlp.gate_proj.weight")
            u_w = _get(f"{pfx}.mlp.up_proj.weight")
            d_w = _get(f"{pfx}.mlp.down_proj.weight")
            gu_w = torch.cat([g_w, u_w], dim=0).contiguous()

            if mlp._gate_up_w8 is not None and mlp._gate_up_s is not None:
                gwq, gws = self._quant_w8(gu_w)
                mlp._gate_up_w8.copy_(gwq)
                mlp._gate_up_s.copy_(gws)
                dwq, dws = self._quant_w8(d_w)
                assert mlp._down_w8 is not None and mlp._down_s is not None
                mlp._down_w8.copy_(dwq)
                mlp._down_s.copy_(dws)
            elif mlp._gate_up_weight is not None:
                mlp._gate_up_weight.copy_(gu_w)
                assert mlp.down_proj.weight is not None
                mlp.down_proj.weight.data.copy_(d_w)

        r_model.model.norm.weight.data.copy_(_get("model.norm.weight"))

        if r_model.config.tie_word_embeddings:
            emb_w = _get("model.embed_tokens.weight")
            if r_model._lm_head_w8 is not None and r_model._lm_head_s is not None:
                lwq, lws = self._quant_w8(emb_w)
                r_model._lm_head_w8.copy_(lwq)
                r_model._lm_head_s.copy_(lws)
            elif r_model.model.embed_tokens.weight is not None:
                r_model.model.embed_tokens.weight.data.copy_(emb_w)
        else:
            emb_w = _get("model.embed_tokens.weight")
            lm_w = _get("lm_head.weight")
            if r_model.model.embed_tokens.weight is not None:
                r_model.model.embed_tokens.weight.data.copy_(emb_w)
            if r_model._lm_head_w8 is not None and r_model._lm_head_s is not None:
                lwq, lws = self._quant_w8(lm_w)
                r_model._lm_head_w8.copy_(lwq)
                r_model._lm_head_s.copy_(lws)
            elif r_model.lm_head.weight is not None:
                r_model.lm_head.weight.data.copy_(lm_w)

        self.invalidate_prefix_cache()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter() - t0

    def rollout_group(
        self,
        prompts_token_ids: list[list[int]],
        group_size: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        seed: int = 0,
        leader_prefix_warm: bool = True,
    ) -> tuple[list[list[list[int]]], RolloutBatchStats]:
        """Generate `group_size` trajectories per prompt sharing prefix KV blocks in APC."""
        self.wake()
        assert self.engine is not None
        self.invalidate_prefix_cache()

        t_wall0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        reqs_grid: list[list[Any]] = []
        lead_reqs: list[Any] = []
        follower_reqs: list[Any] = []
        idx = 0
        for p_idx, prompt in enumerate(prompts_token_ids):
            grp_reqs: list[Any] = []
            for g_idx in range(group_size):
                sp = self._SamplingParams(
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    ignore_eos=False,
                    seed=seed + idx,
                )
                req = self._GenerationRequest(
                    request_id=f"rl_{seed}_{p_idx}_{g_idx}",
                    prompt_token_ids=list(prompt),
                    sampling_params=sp,
                )
                grp_reqs.append(req)
                if g_idx == 0:
                    lead_reqs.append(req)
                else:
                    follower_reqs.append(req)
                idx += 1
            reqs_grid.append(grp_reqs)

        can_warm_prefix = (
            leader_prefix_warm
            and group_size > 1
            and self.engine.block_manager.allocator.enable_prefix_caching
            and any(len(p) > self.block_size for p in prompts_token_ids)
        )

        if can_warm_prefix and follower_reqs:
            # Stage 1: Prefill one leader per unique prompt so shared prefix blocks populate APC.
            t_arr = time.perf_counter()
            for r in lead_reqs:
                r.arrival_time = t_arr
                self.engine.scheduler.add_request(r)
            bm = self.engine.block_manager

            def _needs_prefill(req: Any) -> bool:
                if req.is_finished:
                    return False
                tbl = bm.tables.get(req.request_id)
                return tbl is None or tbl.num_computed_tokens < req.prompt_len

            step_i = 0
            while self.engine.scheduler.has_unfinished_requests() and any(
                _needs_prefill(r) for r in lead_reqs
            ):
                self.engine.step(seed=seed + step_i)
                step_i += 1
            # Stage 2: Admit all remaining group followers; shared prefix blocks hit APC immediately.
            metrics = self.engine.generate(follower_reqs, seed=seed + step_i)
        else:
            all_reqs = [r for grp in reqs_grid for r in grp]
            metrics = self.engine.generate(all_reqs, seed=seed)

        wall_s = max(time.perf_counter() - t_wall0, 1e-6)
        grouped = [[list(r.output_token_ids) for r in grp] for grp in reqs_grid]
        tot_out = sum(len(r) for grp in grouped for r in grp)
        alloc = self.engine.block_manager.allocator
        hit_rate = (
            alloc.prefix_cache_hits / alloc.prefix_cache_lookups
            if alloc.prefix_cache_lookups > 0
            else metrics.prefix_cache_hit_rate
        )
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else metrics.peak_vram_mb
        )

        stats = RolloutBatchStats(
            rollout_time_s=wall_s,
            total_generated_tokens=tot_out,
            throughput_tok_s=tot_out / wall_s,
            prefix_cache_hit_rate=hit_rate,
            peak_vram_mb=peak_vram_mb,
        )
        return grouped, stats

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None


class PyTorchActorRolloutWorker:
    """Standalone PyTorch rollout worker for CPU CI and environments without lite-paged-infer."""

    def __init__(self, actor: ActorCausalLM) -> None:
        self.actor = actor

    def sync_weights_inplace(self, _hf_state_dict: dict[str, torch.Tensor]) -> float:
        return 0.0

    def sleep(self) -> None:
        return

    def wake(self) -> None:
        return

    @torch.inference_mode()
    def rollout_group(
        self,
        prompts_token_ids: list[list[int]],
        group_size: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: int = 0,
    ) -> tuple[list[list[list[int]]], RolloutBatchStats]:
        t0 = time.perf_counter()
        was_training = self.actor.training
        self.actor.eval()
        device = next(self.actor.parameters()).device
        eos_id = self.actor.config.eos_token_id
        gen = torch.Generator(device=device).manual_seed(seed)

        grouped: list[list[list[int]]] = []
        tot_out = 0
        for prompt in prompts_token_ids:
            seqs = [list(prompt) for _ in range(group_size)]
            finished = [False] * group_size
            outs: list[list[int]] = [[] for _ in range(group_size)]

            for _ in range(max_new_tokens):
                active_indices = [i for i, done in enumerate(finished) if not done]
                if not active_indices:
                    break
                cur_len = len(seqs[active_indices[0]])
                inp = torch.tensor(
                    [seqs[i] for i in active_indices], device=device, dtype=torch.long
                )
                logits = self.actor(inp)[:, -1, :]
                if temperature <= 0.0:
                    next_ids = torch.argmax(logits, dim=-1).tolist()
                else:
                    scaled = logits.float() / temperature
                    if 0 < top_k < scaled.shape[-1]:
                        kth = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
                        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                    probs = torch.softmax(scaled, dim=-1)
                    next_ids = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1).tolist()

                for row_idx, tok in zip(active_indices, next_ids):
                    seqs[row_idx].append(int(tok))
                    outs[row_idx].append(int(tok))
                    tot_out += 1
                    if int(tok) == eos_id:
                        finished[row_idx] = True
                _ = cur_len
            grouped.append(outs)

        if was_training:
            self.actor.train()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return grouped, RolloutBatchStats(
            rollout_time_s=elapsed,
            total_generated_tokens=tot_out,
            throughput_tok_s=tot_out / elapsed,
            prefix_cache_hit_rate=0.0,
            peak_vram_mb=0.0,
        )

    def close(self) -> None:
        return
