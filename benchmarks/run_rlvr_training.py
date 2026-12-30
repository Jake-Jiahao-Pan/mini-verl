from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.models import (
    export_merged_hf_state_dict,
    inject_lora,
    load_hf_actor_model,
)
from mini_verl.rewards import generate_countdown_dataset, score_countdown_completion
from mini_verl.rollout import LitePagedRolloutWorker
from mini_verl.trainer import GRPOConfig, GRPOTrainer


def format_countdown_prompt(tokenizer, nums: list[int], target: int) -> list[int]:
    messages = [
        {
            "role": "system",
            "content": (
                "You solve arithmetic countdown puzzles. Think briefly inside <think>...</think> "
                "and output ONLY the arithmetic expression inside <answer>...</answer>, using each number exactly once."
            ),
        },
        {
            "role": "user",
            "content": f"Target: {target}\nNumbers: {nums}",
        },
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False))


@torch.no_grad()
def evaluate_heldout_countdown(
    worker: LitePagedRolloutWorker,
    tokenizer,
    test_problems,
    test_prompts: list[list[int]],
    max_new_tokens: int = 160,
) -> dict:
    """Deterministic greedy evaluation on held-out Countdown test set (seed=999)."""
    t0 = time.perf_counter()
    correct = 0
    format_ok = 0
    total_reward = 0.0
    total_len = 0
    samples: list[dict] = []

    batch_sz = min(25, worker.max_num_seqs)
    idx_global = 0
    for s0 in range(0, len(test_prompts), batch_sz):
        chunk = test_prompts[s0 : s0 + batch_sz]
        grouped, _ = worker.rollout_group(
            chunk,
            group_size=1,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            seed=9990 + s0,
            leader_prefix_warm=False,
        )
        for g in grouped:
            resp_ids = g[0]
            text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            prob = test_problems[idx_global]
            rew, meta = score_countdown_completion(text, prob.nums, prob.target)
            correct += int(meta.get("correct", False))
            format_ok += int(meta.get("format_ok", False))
            total_reward += float(rew)
            total_len += len(resp_ids)
            if idx_global < 5:
                samples.append(
                    {
                        "target": prob.target,
                        "nums": prob.nums,
                        "correct": bool(meta.get("correct", False)),
                        "format_ok": bool(meta.get("format_ok", False)),
                        "output": text,
                    }
                )
            idx_global += 1

    n = max(1, len(test_problems))
    return {
        "eval_time_s": round(time.perf_counter() - t0, 2),
        "num_problems": len(test_problems),
        "exact_accuracy": round(correct / n, 4),
        "format_rate": round(format_ok / n, 4),
        "mean_reward": round(total_reward / n, 4),
        "mean_response_len": round(total_len / n, 1),
        "samples": samples,
    }


def plot_rlvr_training(payload: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = payload["history"]
    evals = payload["eval_checkpoints"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=160)

    steps = [h["step"] + 1 for h in hist]
    rewards = [h["mean_reward"] for h in hist]
    # Smooth rolling mean (window=5) alongside raw step rewards
    smooth_r = [
        sum(rewards[max(0, i - 4) : i + 1]) / len(rewards[max(0, i - 4) : i + 1])
        for i in range(len(rewards))
    ]
    fmt_rates = [100.0 * h["format_rate"] for h in hist]
    train_acc = [100.0 * h["exact_accuracy"] for h in hist]

    # Panel 1: Online Training Reward & Rolling Average
    axes[0, 0].plot(steps, rewards, color="#93c5fd", linewidth=1.2, alpha=0.85, label="Step Mean Reward")
    axes[0, 0].plot(steps, smooth_r, color="#1d4ed8", linewidth=2.2, label="5-Step Moving Avg")
    axes[0, 0].set_xlabel("GRPO Update Step")
    axes[0, 0].set_ylabel("Mean Verifiable Reward [0, 1]")
    axes[0, 0].set_title("Qwen2.5-0.5B Online GRPO Reward Trajectory (Countdown-3)")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].legend(fontsize=8.5)

    # Panel 2: Held-Out Test Accuracy & Format Compliance Across Training
    ev_steps = [e["step"] for e in evals]
    ev_acc = [100.0 * e["exact_accuracy"] for e in evals]
    ev_fmt = [100.0 * e["format_rate"] for e in evals]
    axes[0, 1].plot(ev_steps, ev_acc, marker="o", linewidth=2.3, color="#0d9488", label="Held-Out Exact Acc (%)")
    axes[0, 1].plot(ev_steps, ev_fmt, marker="s", linewidth=2.0, linestyle="--", color="#f59e0b", label="Held-Out <think>/<answer> Format (%)")
    for sx, ax_v, fx_v in zip(ev_steps, ev_acc, ev_fmt):
        axes[0, 1].text(sx, ax_v + 2.8, f"{ax_v:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")
        if fx_v < 8.0:
            axes[0, 1].text(sx, fx_v + 2.2, f"{fx_v:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#b45309")
        else:
            axes[0, 1].text(sx, fx_v - 4.5, f"{fx_v:.0f}%", ha="center", va="top", fontsize=8.0, color="#b45309")
    axes[0, 1].set_xlabel("GRPO Update Step (0 = Untrained Base)")
    axes[0, 1].set_ylabel("Held-Out Test Score (%, N=100)")
    axes[0, 1].set_title(
        f"Held-Out Generalization: {ev_acc[0]:.0f}% -> {ev_acc[-1]:.0f}% Exact ({payload['config']['total_trajectories']} trajs)"
    )
    axes[0, 1].set_ylim(-4, 108)
    axes[0, 1].legend(fontsize=8.3, loc="center right")

    # Panel 3: Policy KL Divergence & Mean Entropy Stability
    kls = [h["mean_kl"] for h in hist]
    ents = [h["mean_entropy"] for h in hist]
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    l1 = ax3.plot(steps, kls, color="#7c3aed", linewidth=1.8, label="Schulman k3 KL (vs ref)")
    l2 = ax3_r.plot(steps, ents, color="#e11d48", linewidth=1.6, linestyle="-.", label="Token Entropy")
    ax3.set_xlabel("GRPO Update Step")
    ax3.set_ylabel("Mean k3 KL Divergence", color="#7c3aed")
    ax3_r.set_ylabel("Policy Entropy (nats)", color="#e11d48")
    ax3.set_title("Policy KL & Entropy Stability (LoRA Reference Toggle, 0 Extra VRAM)")
    lines = l1 + l2
    ax3.legend(lines, [ln.get_label() for ln in lines], fontsize=8.3, loc="upper right")

    # Panel 4: Rollout Throughput & Step Wall Time + Peak VRAM
    tps = [h["rollout_tok_s"] for h in hist]
    step_s = [
        h["rollout_time_s"] + h["reward_time_s"] + h["logprob_time_s"] + h["train_time_s"] + h["sync_time_s"]
        for h in hist
    ]
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    b1 = ax4.plot(steps, tps, color="#2563eb", linewidth=1.8, label="W8A16 Paged Rollout (tok/s)")
    b2 = ax4_r.plot(steps, step_s, color="#10b981", linewidth=1.6, label="Full Step Time (s)")
    ax4.set_xlabel("GRPO Update Step")
    ax4.set_ylabel("Rollout Throughput (tok/s)", color="#2563eb")
    ax4_r.set_ylabel("Step Wall Latency (s)", color="#047857")
    ax4.set_title(f"Colocated RTX 4070 Throughput & Latency (Peak VRAM: {payload['summary']['max_peak_vram_mb']:.0f} MB)")
    ax4.set_ylim(0, max(tps) * 1.22)
    ax4_r.set_ylim(3.5, max(step_s) * 1.15)
    lines4 = b1 + b2
    ax4.legend(lines4, [ln.get_label() for ln in lines4], fontsize=8.3, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end RLVR GRPO post-training on Qwen2.5-0.5B-Instruct.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    json_path = out_dir / "rlvr_training.json"
    png_path = out_dir / "rlvr_training.png"
    if args.replot_only and json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        plot_rlvr_training(payload, png_path)
        print(f"Replotted -> {png_path}", flush=True)
        return

    from transformers import AutoTokenizer

    # Warmup GPU clocks cleanly
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w
    gc.collect()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)

    # Disjoint deterministic splits: train seed=42 vs held-out test seed=999
    train_problems = generate_countdown_dataset(args.steps * args.prompts_per_step + 32, num_operands=3, seed=42)
    test_problems = generate_countdown_dataset(100, num_operands=3, seed=999)
    train_prompts = [format_countdown_prompt(tokenizer, p.nums, p.target) for p in train_problems]
    test_prompts = [format_countdown_prompt(tokenizer, p.nums, p.target) for p in test_problems]

    actor = load_hf_actor_model(
        args.model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        use_triton_kernels=True,
        gradient_checkpointing=True,
        lm_chunk_size=128,
    )
    inject_lora(actor, rank=16, alpha=32.0)
    optimizer = ZeROShardedAdamW(
        actor.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        max_grad_norm=1.0,
        stage=2,
        offload_to_cpu=False,
    )

    rollout_worker = LitePagedRolloutWorker(
        args.model_dir,
        num_blocks=512,
        block_size=16,
        max_num_seqs=max(32, args.prompts_per_step * args.group_size),
        max_num_batched_tokens=2048,
        weight_quant="int8",
        kv_quant="none",
        use_cuda_graph=True,
        colocate_sleep=False,
        device="cuda",
        dtype=torch.float16,
    )

    trainer = GRPOTrainer(
        actor=actor,
        optimizer=optimizer,
        rollout_worker=rollout_worker,
        tokenizer=tokenizer,
        config=GRPOConfig(
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            clip_low=0.2,
            clip_high=0.28,
            kl_coef=0.02,
            entropy_coef=0.01,
            ppo_epochs=1,
            micro_batch_size=4,
            scale_by_std=True,
            logprob_chunk_size=128,
            use_fused_chunked_logprob=True,
        ),
        rollout_dtype=torch.float16,
        has_lora_ref=True,
    )

    # Initial sync (ensures identical starting weights) + Step 0 held-out eval
    rollout_worker.sync_weights_inplace(export_merged_hf_state_dict(actor, target_dtype=torch.float16))
    eval_checkpoints: list[dict] = []
    ev0 = evaluate_heldout_countdown(rollout_worker, tokenizer, test_problems, test_prompts, args.max_new_tokens)
    ev0["step"] = 0
    eval_checkpoints.append(ev0)
    print(f"[Eval step=0] acc={ev0['exact_accuracy']*100:.1f}% fmt={ev0['format_rate']*100:.1f}% reward={ev0['mean_reward']:.3f}", flush=True)

    history: list[dict] = []
    t_run0 = time.perf_counter()

    for step in range(args.steps):
        s0 = (step * args.prompts_per_step) % len(train_problems)
        batch_probs = train_problems[s0 : s0 + args.prompts_per_step]
        batch_prompts = train_prompts[s0 : s0 + args.prompts_per_step]

        def _scorer(p_i: int, _r_ids: list[int], text: str):
            pr = batch_probs[p_i]
            return score_countdown_completion(text, pr.nums, pr.target)

        m = trainer.train_step(
            step_idx=step,
            prompts_token_ids=batch_prompts,
            scorer=_scorer,
            seed=1000 + step * 37,
        )
        rec = {
            "step": m.step,
            "mean_reward": round(m.mean_reward, 4),
            "exact_accuracy": round(m.exact_accuracy, 4),
            "format_rate": round(m.format_rate, 4),
            "frac_zero_std_groups": round(m.frac_zero_std_groups, 4),
            "policy_loss": round(m.policy_loss, 5),
            "mean_kl": round(m.mean_kl, 5),
            "clip_frac": round(m.clip_frac, 4),
            "mean_entropy": round(m.mean_entropy, 4),
            "mean_response_len": round(m.mean_response_len, 1),
            "grad_norm": round(m.grad_norm, 4),
            "rollout_tok_s": round(m.rollout_tok_s, 1),
            "prefix_cache_hit_rate": round(m.prefix_cache_hit_rate, 4),
            "rollout_time_s": round(m.rollout_time_s, 3),
            "reward_time_s": round(m.reward_time_s, 4),
            "logprob_time_s": round(m.logprob_time_s, 3),
            "train_time_s": round(m.train_time_s, 3),
            "sync_time_s": round(m.sync_time_s, 4),
            "peak_vram_mb": round(m.peak_vram_mb, 1),
        }
        history.append(rec)
        print(
            f"[Step {step+1:02d}/{args.steps}] rew={rec['mean_reward']:.3f} acc={rec['exact_accuracy']*100:.0f}% "
            f"fmt={rec['format_rate']*100:.0f}% kl={rec['mean_kl']:.4f} ent={rec['mean_entropy']:.3f} "
            f"len={rec['mean_response_len']:.0f} tok/s={rec['rollout_tok_s']:.0f} vram={rec['peak_vram_mb']:.0f}MB",
            flush=True,
        )

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            gc.collect()
            torch.cuda.empty_cache()
            ev = evaluate_heldout_countdown(rollout_worker, tokenizer, test_problems, test_prompts, args.max_new_tokens)
            ev["step"] = step + 1
            eval_checkpoints.append(ev)
            print(
                f"[Eval step={step+1}] acc={ev['exact_accuracy']*100:.1f}% fmt={ev['format_rate']*100:.1f}% "
                f"reward={ev['mean_reward']:.3f} len={ev['mean_response_len']:.1f}",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t_run0
    rollout_worker.close()

    payload = {
        "hardware": torch.cuda.get_device_name(0),
        "model_dir": args.model_dir,
        "config": {
            "steps": args.steps,
            "prompts_per_step": args.prompts_per_step,
            "group_size": args.group_size,
            "total_trajectories": args.steps * args.prompts_per_step * args.group_size,
            "max_new_tokens": args.max_new_tokens,
            "lr": args.lr,
            "lora_rank": 16,
            "kl_coef": 0.02,
            "entropy_coef": 0.01,
        },
        "summary": {
            "total_wall_time_s": round(total_wall_s, 1),
            "baseline_eval_acc": eval_checkpoints[0]["exact_accuracy"],
            "final_eval_acc": eval_checkpoints[-1]["exact_accuracy"],
            "baseline_eval_fmt": eval_checkpoints[0]["format_rate"],
            "final_eval_fmt": eval_checkpoints[-1]["format_rate"],
            "baseline_eval_reward": eval_checkpoints[0]["mean_reward"],
            "final_eval_reward": eval_checkpoints[-1]["mean_reward"],
            "mean_rollout_tok_s": round(sum(h["rollout_tok_s"] for h in history) / len(history), 1),
            "mean_prefix_cache_hit_rate": round(sum(h["prefix_cache_hit_rate"] for h in history) / len(history), 4),
            "max_peak_vram_mb": max(h["peak_vram_mb"] for h in history),
        },
        "eval_checkpoints": eval_checkpoints,
        "history": history,
    }

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rlvr_training.json"
    png_path = out_dir / "rlvr_training.png"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_rlvr_training(payload, png_path)
    print(f"Saved -> {json_path} and {png_path} | Summary: {payload['summary']}", flush=True)


if __name__ == "__main__":
    main()
