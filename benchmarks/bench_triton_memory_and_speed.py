from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_verl.kernels import (
    triton_chunked_log_probs,
    triton_grpo_loss,
    triton_rms_norm,
    triton_rope,
    triton_swiglu,
)


def _peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def _bench_cuda(fn, warmup: int = 4, rep: int = 15) -> tuple[float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / rep, _peak_mb()


def bench_vocab_logits_wall(vocab_size: int = 151936, hidden_size: int = 896) -> list[dict]:
    """Compare Naive PyTorch LogProb+Entropy vs Triton Chunked (Qwen2.5-0.5B vocab wall)."""
    w_lm = torch.randn((vocab_size, hidden_size), device="cuda", dtype=torch.bfloat16) * 0.02
    rows: list[dict] = []

    for n_tok in (512, 1024, 2048, 4096):
        h0 = torch.randn((n_tok, hidden_size), device="cuda", dtype=torch.bfloat16) * 0.1
        tgt = torch.randint(0, vocab_size, (n_tok,), device="cuda", dtype=torch.long)

        def run_naive() -> None:
            h = h0.clone().detach().requires_grad_(True)
            logits = F.linear(h, w_lm).float()
            lsm = F.log_softmax(logits, dim=-1)
            probs = lsm.exp()
            lp = lsm.gather(1, tgt.unsqueeze(-1)).squeeze(-1)
            ent = -(probs * lsm).sum(dim=-1)
            loss = -(lp.mean() + 0.01 * ent.mean())
            loss.backward()

        def run_triton(csz: int) -> None:
            h = h0.clone().detach().requires_grad_(True)
            lp, ent = triton_chunked_log_probs(h, w_lm, tgt, temperature=1.0, chunk_size=csz)
            loss = -(lp.mean() + 0.01 * ent.mean())
            loss.backward()

        # Measure peak memory delta above resident weights + inputs cleanly!
        base_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        try:
            naive_ms, naive_peak = _bench_cuda(run_naive, warmup=2, rep=6)
            naive_delta_mb = round(naive_peak - base_mb, 2)
            naive_oom = False
        except torch.OutOfMemoryError:
            naive_ms, naive_delta_mb, naive_oom = None, None, True
            gc.collect()
            torch.cuda.empty_cache()

        tri128_ms, tri128_peak = _bench_cuda(lambda: run_triton(128), warmup=2, rep=6)
        tri256_ms, tri256_peak = _bench_cuda(lambda: run_triton(256), warmup=2, rep=6)

        rec = {
            "num_tokens": n_tok,
            "vocab_size": vocab_size,
            "naive_ms": round(naive_ms, 2) if naive_ms is not None else None,
            "naive_extra_vram_mb": naive_delta_mb,
            "naive_oom": naive_oom,
            "triton_chunk128_ms": round(tri128_ms, 2),
            "triton_chunk128_extra_vram_mb": round(tri128_peak - base_mb, 2),
            "triton_chunk256_ms": round(tri256_ms, 2),
            "triton_chunk256_extra_vram_mb": round(tri256_peak - base_mb, 2),
        }
        rows.append(rec)
        print(
            f"[Vocab LogProb Wall N={n_tok:4d}] naive={naive_delta_mb} MB ({naive_ms} ms) | "
            f"Triton c128={rec['triton_chunk128_extra_vram_mb']} MB ({rec['triton_chunk128_ms']} ms) | "
            f"c256={rec['triton_chunk256_extra_vram_mb']} MB ({rec['triton_chunk256_ms']} ms)",
            flush=True,
        )

    del w_lm
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_fwd_bwd_operators() -> list[dict]:
    """Compare PyTorch vs Triton Forward+Backward for RMSNorm, SwiGLU, RoPE, and GRPO Loss."""
    rows: list[dict] = []
    dt = torch.bfloat16

    # 1. RMSNorm fwd+bwd (24 layers simulated at N=2048, H=896)
    x_rms = torch.randn((2048, 896), device="cuda", dtype=dt, requires_grad=True)
    w_rms = torch.ones((896,), device="cuda", dtype=dt, requires_grad=True)
    dy_rms = torch.randn_like(x_rms)

    def rms_pt():
        x_rms.grad = None; w_rms.grad = None
        xf = x_rms.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_rms.float()).to(dt)
        y.backward(dy_rms)

    def rms_tri():
        x_rms.grad = None; w_rms.grad = None
        y = triton_rms_norm(x_rms, w_rms, 1e-6)
        y.backward(dy_rms)

    t_pt, m_pt = _bench_cuda(rms_pt)
    t_tri, m_tri = _bench_cuda(rms_tri)
    rows.append({"op": "RMSNorm (2048x896 fwd+bwd)", "pytorch_ms": round(t_pt, 3), "triton_ms": round(t_tri, 3), "speedup": round(t_pt / t_tri, 2), "pytorch_peak_mb": round(m_pt, 1), "triton_peak_mb": round(m_tri, 1)})

    # 2. SwiGLU fwd+bwd (2048 x 4864)
    g = torch.randn((2048, 4864), device="cuda", dtype=dt, requires_grad=True)
    u = torch.randn((2048, 4864), device="cuda", dtype=dt, requires_grad=True)
    do = torch.randn_like(g)

    def swi_pt():
        g.grad = None; u.grad = None
        (F.silu(g) * u).backward(do)

    def swi_tri():
        g.grad = None; u.grad = None
        triton_swiglu(g, u).backward(do)

    t_pt, m_pt = _bench_cuda(swi_pt)
    t_tri, m_tri = _bench_cuda(swi_tri)
    rows.append({"op": "SwiGLU (2048x4864 fwd+bwd)", "pytorch_ms": round(t_pt, 3), "triton_ms": round(t_tri, 3), "speedup": round(t_pt / t_tri, 2), "pytorch_peak_mb": round(m_pt, 1), "triton_peak_mb": round(m_tri, 1)})

    # 3. RoPE fwd+bwd (8x256, Q=14, KV=2, D=64)
    q = torch.randn((8, 256, 14, 64), device="cuda", dtype=dt, requires_grad=True)
    k = torch.randn((8, 256, 2, 64), device="cuda", dtype=dt, requires_grad=True)
    ang = torch.randn((8, 256, 64), device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)
    dq, dk = torch.randn_like(q), torch.randn_like(k)

    def _rot(t):
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat((-t2, t1), dim=-1)

    def rope_pt():
        q.grad = None; k.grad = None
        c, s = cos.to(dt).unsqueeze(-2), sin.to(dt).unsqueeze(-2)
        qo = q * c + _rot(q) * s
        ko = k * c + _rot(k) * s
        torch.autograd.backward([qo, ko], [dq, dk])

    def rope_tri():
        q.grad = None; k.grad = None
        qo, ko = triton_rope(q, k, cos, sin)
        torch.autograd.backward([qo, ko], [dq, dk])

    t_pt, m_pt = _bench_cuda(rope_pt)
    t_tri, m_tri = _bench_cuda(rope_tri)
    rows.append({"op": "RoPE Q+K (8x256 fwd+bwd)", "pytorch_ms": round(t_pt, 3), "triton_ms": round(t_tri, 3), "speedup": round(t_pt / t_tri, 2), "pytorch_peak_mb": round(m_pt, 1), "triton_peak_mb": round(m_tri, 1)})

    # 4. GRPO Surrogate + k3 KL Loss (N=8192 tokens)
    lp = torch.randn((8192,), device="cuda", dtype=torch.float32, requires_grad=True)
    olp = torch.randn((8192,), device="cuda", dtype=torch.float32)
    rlp = torch.randn((8192,), device="cuda", dtype=torch.float32)
    adv = torch.randn((8192,), device="cuda", dtype=torch.float32)
    msk = torch.ones((8192,), device="cuda", dtype=torch.float32)

    def grpo_pt():
        lp.grad = None
        lr = torch.clamp(lp - olp, -20.0, 20.0)
        r = torch.exp(lr)
        rc = torch.clamp(r, 0.8, 1.28)
        pg = torch.maximum(-adv * r, -adv * rc)
        kd = torch.clamp(rlp - lp, -20.0, 20.0)
        kl = torch.exp(kd) - kd - 1.0
        loss = (msk * (pg + 0.04 * kl)).sum() / 8192.0
        loss.backward()

    def grpo_tri():
        lp.grad = None
        loss, _, _ = triton_grpo_loss(lp, olp, adv, msk, ref_logp=rlp, clip_low=0.2, clip_high=0.28, kl_coef=0.04)
        loss.backward()

    t_pt, m_pt = _bench_cuda(grpo_pt, rep=30)
    t_tri, m_tri = _bench_cuda(grpo_tri, rep=30)
    rows.append({"op": "GRPO+KL Loss (8192 toks fwd+bwd)", "pytorch_ms": round(t_pt, 3), "triton_ms": round(t_tri, 3), "speedup": round(t_pt / t_tri, 2), "pytorch_peak_mb": round(m_pt, 1), "triton_peak_mb": round(m_tri, 1)})

    for r in rows:
        print(f"[{r['op']}] PT={r['pytorch_ms']}ms ({r['pytorch_peak_mb']}MB) | Triton={r['triton_ms']}ms ({r['triton_peak_mb']}MB) -> {r['speedup']}x", flush=True)
    return rows


def plot_results(payload: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vocab_rows = payload["vocab_logits_wall"]
    op_rows = payload["fwd_bwd_operators"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=160)

    # Panel 1: Vocab Logits Memory Wall
    xs = [str(r["num_tokens"]) for r in vocab_rows]
    x_pos = list(range(len(xs)))
    naive_mb = [r["naive_extra_vram_mb"] if r["naive_extra_vram_mb"] is not None else 0.0 for r in vocab_rows]
    tri128_mb = [r["triton_chunk128_extra_vram_mb"] for r in vocab_rows]
    w = 0.36

    b1 = axes[0].bar([x - w / 2 for x in x_pos], naive_mb, width=w, color="#dc2626", label="PyTorch Full Logits (FP32)")
    b2 = axes[0].bar([x + w / 2 for x in x_pos], tri128_mb, width=w, color="#0d9488", label="Triton Chunked LogProb (chunk=128)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(xs)
    axes[0].set_xlabel("Batch Sequence Tokens (N)")
    axes[0].set_ylabel("Extra Peak VRAM Above Weights (MB)")
    axes[0].set_title("152K-Vocab LM-Head Forward+Backward Memory Wall")
    axes[0].legend(fontsize=8.5)
    max_y = max(naive_mb + tri128_mb)
    axes[0].set_ylim(0, max(max_y * 1.18, 200.0))
    for i, r in enumerate(vocab_rows):
        if r["naive_oom"]:
            axes[0].text(i - w / 2, 120.0, "OOM!", ha="center", va="bottom", color="#991b1b", fontweight="bold", fontsize=9)
        else:
            axes[0].text(i - w / 2, naive_mb[i] + max_y * 0.02, f"{naive_mb[i]:.0f}MB", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + w / 2, tri128_mb[i] + max_y * 0.02, f"{tri128_mb[i]:.0f}MB", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0f766e")

    # Panel 2: Operator Forward+Backward Speedup
    op_names = [r["op"].replace(" fwd+bwd", "") for r in op_rows]
    speedups = [r["speedup"] for r in op_rows]
    y_pos = list(range(len(op_names)))
    bars = axes[1].barh(y_pos, speedups, color="#2563eb", height=0.55)
    axes[1].axvline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(op_names, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Speedup vs. PyTorch Eager (Forward + Backward)")
    axes[1].set_title(f"Triton Autograd Operators ({payload['hardware']})")
    axes[1].set_xlim(0, max(speedups) * 1.25)
    for bar, r in zip(bars, op_rows):
        axes[1].text(
            r["speedup"] + max(speedups) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{r['speedup']:.2f}x ({r['triton_ms']} vs {r['pytorch_ms']}ms)",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Triton forward+backward kernels and vocab memory wall.")
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--hidden-size", type=int, default=896)
    args = parser.parse_args()

    # Warmup GPU clocks cleanly
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w
    torch.cuda.empty_cache()

    vocab_rows = bench_vocab_logits_wall(vocab_size=args.vocab_size, hidden_size=args.hidden_size)
    op_rows = bench_fwd_bwd_operators()
    payload = {
        "hardware": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "vocab_logits_wall": vocab_rows,
        "fwd_bwd_operators": op_rows,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "triton_backward_ablation.json"
    png_path = out_dir / "triton_backward_ablation.png"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_results(payload, png_path)
    print(f"Saved -> {json_path} and {png_path}", flush=True)


if __name__ == "__main__":
    main()
