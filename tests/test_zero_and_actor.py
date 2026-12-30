from __future__ import annotations

import os
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.kernels import TRITON_AVAILABLE
from mini_verl.models import (
    ActorCausalLM,
    TransformerConfig,
    disable_lora_adapters,
    export_merged_hf_state_dict,
    inject_lora,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_zero_worker(
    rank: int,
    world_size: int,
    port: int,
    stage: int,
    init_state: dict[str, torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = TransformerConfig.tiny_test()
        model = ActorCausalLM(cfg, use_triton_kernels=False)
        model.load_state_dict(init_state, strict=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

        opt = ZeROShardedAdamW(
            model.parameters(),
            lr=1e-3,
            weight_decay=0.01,
            max_grad_norm=1.0,
            stage=stage,
            offload_to_cpu=False,
        )

        # Split batch across ranks
        local_x = inputs[rank::world_size]
        local_y = targets[rank::world_size]
        for _ in range(3):
            opt.zero_grad()
            lp, ent = model.forward_log_probs(local_x, labels=local_y, chunk_size=16)
            loss = -(lp.mean() + 0.01 * ent.mean())
            loss.backward()
            opt.step()

        gpu_bytes, cpu_bytes = opt.optimizer_state_bytes()
        if rank == 0:
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "state_bytes": gpu_bytes + cpu_bytes,
                    "comm_bytes": opt.comm_bytes_last_step,
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


class TestActorModelLoRAAndZeRO(unittest.TestCase):
    def test_actor_hf_parity_lora_toggle_and_merged_export(self) -> None:
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("transformers not installed")

        torch.manual_seed(11)
        hf_cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
        )
        hf_model = Qwen2ForCausalLM(hf_cfg).eval()
        our_cfg = TransformerConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
        )
        actor = ActorCausalLM(our_cfg, use_triton_kernels=False)
        actor.load_state_dict(hf_model.state_dict(), strict=True)
        actor.lm_head.weight = actor.model.embed_tokens.weight

        ids = torch.randint(0, 256, (2, 12))
        mask = torch.ones_like(ids)
        mask[0, :3] = 0  # left-padding test

        with torch.inference_mode():
            hf_out = hf_model(ids, attention_mask=mask).logits[:, 3:]
            our_out = actor(ids, attention_mask=mask)[:, 3:]
        self.assertLess((hf_out - our_out).abs().max().item(), 1e-5)

        # Inject LoRA and verify disabled adapter == base, while trained adapter == merged HF export
        n_replaced = inject_lora(actor, rank=8, alpha=16.0)
        self.assertEqual(n_replaced, 14)  # 2 layers * 7 linear layers
        for p in actor.parameters():
            if "lora_" in next(
                (n for n, m in actor.named_parameters() if m is p), ""
            ):
                with torch.no_grad():
                    p.add_(torch.randn_like(p) * 0.05)

        with disable_lora_adapters(actor), torch.inference_mode():
            disabled_out = actor(ids, attention_mask=mask)[:, 3:]
        self.assertLess((disabled_out - hf_out).abs().max().item(), 1e-5)

        with torch.inference_mode():
            lora_out = actor(ids, attention_mask=mask)[:, 3:]
        merged_sd = export_merged_hf_state_dict(actor)
        actor_merged = ActorCausalLM(our_cfg, use_triton_kernels=False)
        actor_merged.load_state_dict(merged_sd, strict=True)
        actor_merged.lm_head.weight = actor_merged.model.embed_tokens.weight
        with torch.inference_mode():
            merged_out = actor_merged(ids, attention_mask=mask)[:, 3:]
        self.assertLess((lora_out - merged_out).abs().max().item(), 1e-5)

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires CUDA and Triton")
    def test_cuda_triton_checkpointing_matches_dense_gradients(self) -> None:
        torch.manual_seed(42)
        cfg = TransformerConfig.tiny_test()
        m_ref = ActorCausalLM.from_random(
            cfg, device="cuda", dtype=torch.float32, seed=42, use_triton_kernels=False, gradient_checkpointing=False
        )
        m_tri = ActorCausalLM.from_random(
            cfg, device="cuda", dtype=torch.float32, seed=42, use_triton_kernels=True, gradient_checkpointing=True
        )
        inject_lora(m_ref, rank=4, alpha=8.0, adapter_dtype=torch.float32)
        inject_lora(m_tri, rank=4, alpha=8.0, adapter_dtype=torch.float32)

        # Initialize both lora_A and lora_B identically so parameters start bit-exact
        with torch.no_grad():
            for (n_r, p_r), (n_t, p_t) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
                if "lora_B" in n_r:
                    val = torch.randn_like(p_r) * 0.05
                    p_r.copy_(val)
                    p_t.copy_(val)
                elif "lora_A" in n_r:
                    p_t.copy_(p_r)

        ids = torch.randint(0, cfg.vocab_size, (3, 18), device="cuda")
        labels = ids.clone()
        labels[:, :6] = -100

        m_ref.train()
        m_tri.train()
        lp_r, ent_r = m_ref.forward_log_probs(ids, labels=labels, use_fused_chunked=False)
        lp_t, ent_t = m_tri.forward_log_probs(ids, labels=labels, chunk_size=16, use_fused_chunked=True)
        (lp_r.sum() - 0.02 * ent_r.sum()).backward()
        (lp_t.sum() - 0.02 * ent_t.sum()).backward()

        self.assertLess((lp_r - lp_t).abs().max().item(), 1e-4)
        for (n_r, p_r), (_, p_t) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
            if p_r.requires_grad:
                self.assertIsNotNone(p_t.grad)
                self.assertLess((p_r.grad - p_t.grad).abs().max().item(), 1e-4, msg=n_r)

    def test_zero_stage1_and_stage2_multiprocess_gloo_and_cpu_offload(self) -> None:
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("torch.distributed gloo backend unavailable")

        torch.manual_seed(7)
        cfg = TransformerConfig.tiny_test()
        base_model = ActorCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=7)
        init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        inputs = torch.randint(0, cfg.vocab_size, (4, 14))
        targets = inputs.clone()
        targets[:, :4] = -100

        # 1. Single-rank full-batch reference (also test CPU offload flag on single rank)
        m_ref = ActorCausalLM(cfg, use_triton_kernels=False)
        m_ref.load_state_dict(init_state, strict=True)
        m_ref.lm_head.weight = m_ref.model.embed_tokens.weight
        opt_ref = ZeROShardedAdamW(
            m_ref.parameters(),
            lr=1e-3,
            weight_decay=0.01,
            max_grad_norm=1.0,
            stage=2,
            offload_to_cpu=True,
        )
        for _ in range(3):
            opt_ref.zero_grad()
            # Microbatch-accumulate across halves to match exact AVG over 2 ranks
            lp_full, ent_full = m_ref.forward_log_probs(inputs, labels=targets, chunk_size=16)
            loss_full = -(lp_full.mean() + 0.01 * ent_full.mean())
            loss_full.backward()
            opt_ref.step()
        ref_sd = m_ref.state_dict()
        single_bytes = sum(opt_ref.optimizer_state_bytes())

        # 2. Multi-process 2-rank ZeRO Stage-1 and Stage-2 via Gloo
        ctx = mp.get_context("spawn")
        for stage in (1, 2):
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
                out_path = tf.name
            try:
                port = _find_free_port()
                mp.spawn(
                    _gloo_zero_worker,
                    args=(2, port, stage, init_state, inputs, targets, out_path),
                    nprocs=2,
                    join=True,
                )
                res = torch.load(out_path, map_location="cpu", weights_only=True)
                self.assertLess(res["state_bytes"], single_bytes * 0.55)
                self.assertGreater(res["comm_bytes"], 0)
                for key, p_ref in ref_sd.items():
                    self.assertLess(
                        (p_ref - res["state_dict"][key]).abs().max().item(),
                        1e-5,
                        msg=f"stage={stage} mismatch on {key}",
                    )
            finally:
                if os.path.exists(out_path):
                    os.remove(out_path)


if __name__ == "__main__":
    unittest.main()
