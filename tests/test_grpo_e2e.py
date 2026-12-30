from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.kernels import TRITON_AVAILABLE
from mini_verl.models import ActorCausalLM, TransformerConfig, inject_lora
from mini_verl.rewards import (
    generate_countdown_dataset,
    score_countdown_completion,
    score_gsm8k_completion,
)
from mini_verl.rollout import LitePagedRolloutWorker, PyTorchActorRolloutWorker
from mini_verl.trainer import GRPOConfig, GRPOTrainer, compute_grpo_advantages


class _CharByteTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(ord(c), 125) for c in text] or [32]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for t in token_ids:
            if skip_special_tokens and t in (0, 1, 2):
                continue
            chars.append(chr(32 + (t % 90)))
        return "".join(chars)


class TestRewardsAndGRPOEndToEnd(unittest.TestCase):
    def test_countdown_and_gsm8k_verifiers_and_advantages(self) -> None:
        problems = generate_countdown_dataset(12, num_operands=3, seed=7)
        self.assertEqual(len(problems), 12)

        r_ok, m_ok = score_countdown_completion(
            "<think>Try adding</think><answer>(10 + 5) * 2</answer>", nums=[2, 5, 10], target=30
        )
        self.assertEqual(r_ok, 1.0)
        self.assertTrue(m_ok["correct"])
        self.assertTrue(m_ok["format_ok"])

        # Reject cheating / reusing numbers even if arithmetic equals target
        r_cheat, m_cheat = score_countdown_completion("<answer>15 + 15</answer>", nums=[2, 5, 10], target=30)
        self.assertLess(r_cheat, 1.0)
        self.assertFalse(m_cheat["correct"])

        # GSM8K extraction across ####, \boxed{}, and numeric normalization
        r_g1, mg1 = score_gsm8k_completion("Total = 9 * 2 = 18.\n#### 18", "18")
        self.assertEqual(r_g1, 1.0)
        self.assertTrue(mg1["correct"])

        r_g2, mg2 = score_gsm8k_completion(r"Thus $\boxed{1,250.5}$ dollars.", "1250.5")
        self.assertEqual(r_g2, 1.0)
        self.assertTrue(mg2["correct"])

        r_g3, mg3 = score_gsm8k_completion("#### 99", "18")
        self.assertEqual(r_g3, 0.1)
        self.assertFalse(mg3["correct"])
        self.assertTrue(mg3["format_ok"])

        advs, zero_frac = compute_grpo_advantages([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        self.assertEqual(zero_frac, 0.5)
        self.assertGreater(advs[0], 1.5)
        self.assertEqual(advs[4:], [0.0, 0.0, 0.0, 0.0])

    def test_cpu_grpo_training_loop(self) -> None:
        cfg = TransformerConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            eos_token_id=2,
        )
        tok = _CharByteTokenizer()
        actor = ActorCausalLM.from_random(cfg, device="cpu", dtype=torch.float32, seed=19, use_triton_kernels=False)
        inject_lora(actor, rank=4, alpha=8.0)
        opt = ZeROShardedAdamW(actor.parameters(), lr=1e-3, stage=2)
        rollout = PyTorchActorRolloutWorker(actor)
        trainer = GRPOTrainer(
            actor=actor,
            optimizer=opt,
            rollout_worker=rollout,
            tokenizer=tok,
            config=GRPOConfig(
                group_size=2,
                max_new_tokens=6,
                temperature=0.8,
                kl_coef=0.05,
                micro_batch_size=2,
                logprob_chunk_size=32,
            ),
            has_lora_ref=True,
        )
        prompts = [tok.encode("Solve 2+3="), tok.encode("Solve 4+5=")]
        metrics = trainer.train_step(
            step_idx=0,
            prompts_token_ids=prompts,
            scorer=lambda p_i, r_ids, text: (1.0 if len(r_ids) % 2 == 0 else 0.0, {"correct": len(r_ids) % 2 == 0, "format_ok": True}),
            seed=100,
        )
        self.assertGreater(metrics.rollout_tok_s, 0.0)
        self.assertGreaterEqual(metrics.mean_entropy, 0.0)
        self.assertGreaterEqual(metrics.grad_norm, 0.0)

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires CUDA and Triton")
    def test_cuda_hybrid_colocation_with_lite_paged_infer_w8a16_and_sleep(self) -> None:
        from safetensors.torch import save_file

        try:
            from mini_verl.rollout.lite_paged_worker import _ensure_lite_paged_infer_importable

            _ensure_lite_paged_infer_importable()
            import lite_paged_infer  # noqa: F401
        except ImportError:
            self.skipTest("lite-paged-infer sibling package unavailable")

        from mini_verl.models import load_hf_actor_model

        cfg = TransformerConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attention_bias=True,
            eos_token_id=2,
        )
        tok = _CharByteTokenizer()
        ref = ActorCausalLM.from_random(cfg, device="cpu", dtype=torch.bfloat16, seed=37, use_triton_kernels=False)
        sd = {k: v.detach().cpu() for k, v in ref.state_dict().items() if k != "lm_head.weight"}

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            save_file(sd, str(p / "model.safetensors"))
            (p / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "vocab_size": cfg.vocab_size,
                        "hidden_size": cfg.hidden_size,
                        "intermediate_size": cfg.intermediate_size,
                        "num_hidden_layers": cfg.num_hidden_layers,
                        "num_attention_heads": cfg.num_attention_heads,
                        "num_key_value_heads": cfg.num_key_value_heads,
                        "max_position_embeddings": cfg.max_position_embeddings,
                        "rms_norm_eps": cfg.rms_norm_eps,
                        "rope_theta": cfg.rope_theta,
                        "tie_word_embeddings": True,
                        "eos_token_id": cfg.eos_token_id,
                    }
                ),
                encoding="utf-8",
            )

            actor = load_hf_actor_model(
                p,
                device="cuda",
                dtype=torch.bfloat16,
                use_triton_kernels=True,
                gradient_checkpointing=True,
                lm_chunk_size=64,
            )
            inject_lora(actor, rank=4, alpha=8.0, adapter_dtype=torch.float32)
            opt = ZeROShardedAdamW(actor.parameters(), lr=5e-4, stage=2, offload_to_cpu=True)

            # Test both live W8A16 in-place weight sync (CUDA Graph stays valid!) AND colocate sleep mode.
            for sleep_mode in (False, True):
                rollout = LitePagedRolloutWorker(
                    model_dir=p,
                    num_blocks=64,
                    block_size=16,
                    max_num_seqs=8,
                    weight_quant="int8",
                    use_cuda_graph=True,
                    colocate_sleep=sleep_mode,
                    device="cuda",
                    dtype=torch.float16,
                )
                try:
                    trainer = GRPOTrainer(
                        actor=actor,
                        optimizer=opt,
                        rollout_worker=rollout,
                        tokenizer=tok,
                        config=GRPOConfig(
                            group_size=4,
                            max_new_tokens=10,
                            temperature=0.8,
                            top_k=32,
                            kl_coef=0.04,
                            micro_batch_size=4,
                            logprob_chunk_size=64,
                        ),
                        rollout_dtype=torch.float16,
                        has_lora_ref=True,
                    )
                    prompts = [tok.encode("Countdown: [3, 5, 7] -> 22"), tok.encode("Countdown: [2, 4, 8] -> 10")]
                    m0 = trainer.train_step(
                        step_idx=0,
                        prompts_token_ids=prompts,
                        scorer=lambda _p, r_ids, _txt: (1.0 if sum(r_ids) % 2 == 0 else 0.0, {"correct": sum(r_ids) % 2 == 0, "format_ok": True}),
                        seed=50,
                    )
                    self.assertGreater(m0.prefix_cache_hit_rate, 0.0)
                    self.assertGreater(m0.rollout_tok_s, 0.0)

                    if not sleep_mode:
                        # Capture data_ptr before step 1 to prove zero graph recapture / zero reallocation!
                        w8_ptr_before = rollout.engine.model._lm_head_w8.data_ptr()
                        m1 = trainer.train_step(
                            step_idx=1,
                            prompts_token_ids=prompts,
                            scorer=lambda _p, r_ids, _txt: (1.0 if len(r_ids) >= 4 else 0.0, {"correct": True, "format_ok": True}),
                            seed=51,
                        )
                        w8_ptr_after = rollout.engine.model._lm_head_w8.data_ptr()
                        self.assertEqual(w8_ptr_before, w8_ptr_after)
                        self.assertGreater(m1.sync_time_s, 0.0)
                finally:
                    rollout.close()


if __name__ == "__main__":
    unittest.main()
