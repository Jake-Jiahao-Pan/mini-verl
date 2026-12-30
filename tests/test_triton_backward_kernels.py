from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from mini_verl.kernels import (
    TRITON_AVAILABLE,
    triton_chunked_log_probs,
    triton_grpo_loss,
    triton_rms_norm,
    triton_rope,
    triton_swiglu,
)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _ref_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat((-t2, t1), dim=-1)

    c = cos.to(q.dtype).unsqueeze(-2)
    s = sin.to(q.dtype).unsqueeze(-2)
    return q * c + _rot(q) * s, k * c + _rot(k) * s


class TestTritonBackwardKernels(unittest.TestCase):
    def test_rmsnorm_swiglu_rope_logprob_grpo_cpu_fallback(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(4, 16, 64, requires_grad=True)
        w = torch.randn(64, requires_grad=True)
        y = triton_rms_norm(x, w, 1e-6)
        loss = (y * torch.randn_like(y)).sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)

        g = torch.randn(4, 16, 128, requires_grad=True)
        u = torch.randn(4, 16, 128, requires_grad=True)
        s = triton_swiglu(g, u)
        s.sum().backward()
        self.assertIsNotNone(g.grad)
        self.assertIsNotNone(u.grad)

        h = torch.randn(32, 64, requires_grad=True)
        lm_w = torch.randn(128, 64, requires_grad=True)
        tgt = torch.randint(0, 128, (32,))
        tgt[0] = -100
        lp, ent = triton_chunked_log_probs(h, lm_w, tgt, temperature=0.8, chunk_size=16)
        self.assertEqual(lp[0].item(), 0.0)
        self.assertEqual(ent[0].item(), 0.0)
        (lp.sum() - 0.01 * ent.sum()).backward()
        self.assertIsNotNone(h.grad)
        self.assertIsNotNone(lm_w.grad)

    @unittest.skipUnless(torch.cuda.is_available() and TRITON_AVAILABLE, "Requires CUDA and Triton")
    def test_triton_autograd_kernels_exact_cuda_parity(self) -> None:
        torch.manual_seed(2026)

        # 1. RMSNorm fwd + bwd parity (fp32 exact + fp16)
        for dtype, tol in [(torch.float32, 1e-5), (torch.float16, 5e-3)]:
            x0 = torch.randn(64, 896, device="cuda", dtype=dtype) * 0.5
            w0 = torch.randn(896, device="cuda", dtype=dtype)
            dy = torch.randn(64, 896, device="cuda", dtype=dtype) * 0.3

            x_t = x0.clone().detach().requires_grad_(True)
            w_t = w0.clone().detach().requires_grad_(True)
            y_t = triton_rms_norm(x_t, w_t, 1e-6)
            y_t.backward(dy)

            x_r = x0.clone().detach().requires_grad_(True)
            w_r = w0.clone().detach().requires_grad_(True)
            y_r = _ref_rmsnorm(x_r, w_r, 1e-6)
            y_r.backward(dy)

            self.assertLess((y_t - y_r).abs().max().item(), tol)
            self.assertLess((x_t.grad - x_r.grad).abs().max().item(), tol * 2)
            self.assertLess((w_t.grad - w_r.grad).abs().max().item(), tol * 4)

        # 2. SwiGLU fwd + bwd parity
        g0 = torch.randn(48, 2048, device="cuda", dtype=torch.float32) * 0.5
        u0 = torch.randn(48, 2048, device="cuda", dtype=torch.float32) * 0.5
        dout = torch.randn(48, 2048, device="cuda", dtype=torch.float32) * 0.4
        gt, ut = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        gr, ur = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        st = triton_swiglu(gt, ut)
        sr = F.silu(gr) * ur
        st.backward(dout)
        sr.backward(dout)
        self.assertLess((st - sr).abs().max().item(), 1e-5)
        self.assertLess((gt.grad - gr.grad).abs().max().item(), 1e-5)
        self.assertLess((ut.grad - ur.grad).abs().max().item(), 1e-5)

        # 3. RoPE fwd + bwd parity
        q0 = torch.randn(2, 32, 8, 64, device="cuda", dtype=torch.float32)
        k0 = torch.randn(2, 32, 2, 64, device="cuda", dtype=torch.float32)
        ang = torch.randn(2, 32, 64, device="cuda", dtype=torch.float32)
        cos, sin = torch.cos(ang), torch.sin(ang)
        dq = torch.randn_like(q0)
        dk = torch.randn_like(k0)

        qt, kt = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
        qr, kr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
        q_out_t, k_out_t = triton_rope(qt, kt, cos, sin)
        q_out_r, k_out_r = _ref_rope(qr, kr, cos, sin)
        torch.autograd.backward([q_out_t, k_out_t], [dq, dk])
        torch.autograd.backward([q_out_r, k_out_r], [dq, dk])
        self.assertLess((q_out_t - q_out_r).abs().max().item(), 1e-5)
        self.assertLess((k_out_t - k_out_r).abs().max().item(), 1e-5)
        self.assertLess((qt.grad - qr.grad).abs().max().item(), 1e-5)
        self.assertLess((kt.grad - kr.grad).abs().max().item(), 1e-5)

        # 4. Chunked Fused LogProb + Entropy + GRPO Loss fwd + bwd parity (large vocab & mixed weights)
        for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 1.5e-2)]:
            n_tok, h_dim, v_dim = 192, 128, 12345  # non-power-of-2 vocab boundary test!
            h0 = torch.randn(n_tok, h_dim, device="cuda", dtype=dtype) * 0.15
            w_lm0 = torch.randn(v_dim, h_dim, device="cuda", dtype=dtype) * 0.05
            tgts = torch.randint(0, v_dim, (n_tok,), device="cuda", dtype=torch.long)
            tgts[:12] = -100  # prompt masked positions
            olp = torch.randn(n_tok, device="cuda", dtype=torch.float32) * 0.2 - 5.0
            rlp = torch.randn(n_tok, device="cuda", dtype=torch.float32) * 0.2 - 5.0
            adv = torch.randn(n_tok, device="cuda", dtype=torch.float32) * 1.5
            mask = (tgts >= 0).float()

            # Triton chunked logp + entropy + Triton GRPO loss
            ht = h0.clone().detach().requires_grad_(True)
            wt = w_lm0.clone().detach().requires_grad_(True)
            lp_t, ent_t = triton_chunked_log_probs(ht, wt, tgts, temperature=0.85, chunk_size=64)
            loss_t, kl_t, clip_t = triton_grpo_loss(
                lp_t, olp, adv, mask, ref_logp=rlp, clip_low=0.2, clip_high=0.28, kl_coef=0.05
            )
            total_t = loss_t - 0.01 * (ent_t * mask).sum() / mask.sum()
            total_t.backward()

            # Naive PyTorch full-logits reference
            hr = h0.clone().detach().requires_grad_(True)
            wr = w_lm0.clone().detach().requires_grad_(True)
            logits_r = F.linear(hr, wr).float() / 0.85
            lsm_r = F.log_softmax(logits_r, dim=-1)
            probs_r = lsm_r.exp()
            lp_raw = lsm_r.gather(1, tgts.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            lp_r = torch.where(tgts >= 0, lp_raw, torch.zeros_like(lp_raw))
            ent_r = torch.where(tgts >= 0, -(probs_r * lsm_r).sum(dim=-1), torch.zeros_like(lp_raw))
            lr = torch.clamp(lp_r - olp, -20.0, 20.0)
            ratio = torch.exp(lr)
            clip_ratio = torch.clamp(ratio, 0.8, 1.28)
            pg1, pg2 = -adv * ratio, -adv * clip_ratio
            pg = torch.maximum(pg1, pg2)
            kd = torch.clamp(rlp - lp_r, -20.0, 20.0)
            kl = torch.exp(kd) - kd - 1.0
            denom = mask.sum()
            loss_r = (mask * (pg + 0.05 * kl)).sum() / denom
            total_r = loss_r - 0.01 * (ent_r * mask).sum() / denom
            total_r.backward()

            self.assertLess((lp_t - lp_r).abs().max().item(), tol)
            self.assertLess((ent_t - ent_r).abs().max().item(), tol * 2)
            self.assertLess((loss_t - loss_r).abs().item(), tol)
            self.assertLess((kl_t - (mask * kl).sum() / denom).abs().item(), tol)
            self.assertLess((clip_t - ((pg2 > pg1) & (mask > 0)).float().sum() / denom).abs().item(), 1e-5)
            self.assertLess((ht.grad - hr.grad).abs().max().item(), tol)
            self.assertLess((wt.grad - wr.grad).abs().max().item(), tol)


if __name__ == "__main__":
    unittest.main()
