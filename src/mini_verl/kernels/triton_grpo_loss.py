from __future__ import annotations

import torch

from mini_verl.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _grpo_token_loss_fwd_kernel(
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        loss_ptr,
        kl_ptr,
        clip_ptr,
        n_items,
        clip_low,
        clip_high,
        kl_coef,
        scale,
        HAS_REF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Compute token-level GRPO asymmetric clipped surrogate + Schulman k3 KL loss."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < n_items

        lp = tl.load(logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        olp = tl.load(old_logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        adv = tl.load(adv_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        msk = tl.load(mask_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)

        log_ratio = tl.maximum(tl.minimum(lp - olp, 20.0), -20.0)
        ratio = tl.exp(log_ratio)
        ratio_clipped = tl.maximum(tl.minimum(ratio, 1.0 + clip_high), 1.0 - clip_low)

        pg1 = -adv * ratio
        pg2 = -adv * ratio_clipped
        pg_loss = tl.maximum(pg1, pg2)
        is_clipped = (pg2 > pg1) & (msk > 0.0)

        if HAS_REF:
            rlp = tl.load(ref_logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
            kl_diff = tl.maximum(tl.minimum(rlp - lp, 20.0), -20.0)
            kl_val = tl.exp(kl_diff) - kl_diff - 1.0
        else:
            kl_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        tok_loss = msk * scale * (pg_loss + kl_coef * kl_val)
        tl.store(loss_ptr + offs, tok_loss, mask=in_bounds)
        tl.store(kl_ptr + offs, msk * kl_val, mask=in_bounds)
        tl.store(clip_ptr + offs, tl.where(is_clipped, 1.0, 0.0), mask=in_bounds)

    @triton.jit
    def _grpo_token_loss_bwd_kernel(
        upstream_grad_ptr,
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        d_logp_ptr,
        n_items,
        clip_low,
        clip_high,
        kl_coef,
        scale,
        HAS_REF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Exact analytic GRPO + Schulman k3 KL backward pass w.r.t. policy logp."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < n_items

        ug = tl.load(upstream_grad_ptr)
        lp = tl.load(logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        olp = tl.load(old_logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        adv = tl.load(adv_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)
        msk = tl.load(mask_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32)

        raw_lr = lp - olp
        log_ratio = tl.maximum(tl.minimum(raw_lr, 20.0), -20.0)
        ratio = tl.exp(log_ratio)
        ratio_clipped = tl.maximum(tl.minimum(ratio, 1.0 + clip_high), 1.0 - clip_low)
        pg1 = -adv * ratio
        pg2 = -adv * ratio_clipped

        # Derivative of pessimistic min(r*A, clip(r)*A) is 0 when clipped surrogate strictly dominates.
        lr_active = (raw_lr > -20.0) & (raw_lr < 20.0)
        d_pg = tl.where((pg2 > pg1) | (~lr_active), 0.0, -adv * ratio)

        if HAS_REF:
            raw_kd = tl.load(ref_logp_ptr + offs, mask=in_bounds, other=0.0).to(tl.float32) - lp
            kd_active = (raw_kd > -20.0) & (raw_kd < 20.0)
            kl_diff = tl.maximum(tl.minimum(raw_kd, 20.0), -20.0)
            d_kl = tl.where(kd_active, 1.0 - tl.exp(kl_diff), 0.0)
        else:
            d_kl = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        d_lp = ug * msk * scale * (d_pg + kl_coef * d_kl)
        tl.store(d_logp_ptr + offs, d_lp, mask=in_bounds)


class _TritonGRPOLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        logp: torch.Tensor,
        old_logp: torch.Tensor,
        ref_logp: torch.Tensor | None,
        advantages: torch.Tensor,
        mask: torch.Tensor,
        clip_low: float,
        clip_high: float,
        kl_coef: float,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lp = logp.contiguous().view(-1)
        olp = old_logp.contiguous().view(-1)
        rlp = ref_logp.contiguous().view(-1) if ref_logp is not None else lp
        adv = advantages.contiguous().view(-1)
        msk = mask.contiguous().view(-1)
        n_items = lp.numel()

        tok_loss = torch.empty((n_items,), device=lp.device, dtype=torch.float32)
        tok_kl = torch.empty((n_items,), device=lp.device, dtype=torch.float32)
        tok_clip = torch.empty((n_items,), device=lp.device, dtype=torch.float32)

        if n_items > 0:
            block_size = 1024
            _grpo_token_loss_fwd_kernel[(triton.cdiv(n_items, block_size),)](
                lp,
                olp,
                rlp,
                adv,
                msk,
                tok_loss,
                tok_kl,
                tok_clip,
                n_items,
                clip_low,
                clip_high,
                kl_coef,
                scale,
                HAS_REF=(ref_logp is not None),
                BLOCK_SIZE=block_size,
                num_warps=4,
            )

        denom = msk.sum().clamp_min(1.0)
        total_loss = tok_loss.sum()
        mean_kl = (tok_kl.sum() / denom).detach()
        clip_frac = (tok_clip.sum() / denom).detach()

        ctx.save_for_backward(lp, olp, rlp if ref_logp is not None else torch.empty(0, device=lp.device), adv, msk)
        ctx.has_ref = ref_logp is not None  # type: ignore[attr-defined]
        ctx.clip_low = clip_low  # type: ignore[attr-defined]
        ctx.clip_high = clip_high  # type: ignore[attr-defined]
        ctx.kl_coef = kl_coef  # type: ignore[attr-defined]
        ctx.scale = scale  # type: ignore[attr-defined]
        ctx.orig_shape = logp.shape  # type: ignore[attr-defined]
        ctx.mark_non_differentiable(mean_kl, clip_frac)
        return total_loss, mean_kl, clip_frac

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_loss: torch.Tensor,
        _grad_kl: torch.Tensor | None,
        _grad_clip: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None, None, None]:
        lp, olp, rlp_saved, adv, msk = ctx.saved_tensors
        rlp = rlp_saved if ctx.has_ref else lp  # type: ignore[attr-defined]
        n_items = lp.numel()
        d_lp = torch.empty_like(lp)
        ug = grad_loss.to(torch.float32).contiguous()

        if n_items > 0:
            block_size = 1024
            _grpo_token_loss_bwd_kernel[(triton.cdiv(n_items, block_size),)](
                ug,
                lp,
                olp,
                rlp,
                adv,
                msk,
                d_lp,
                n_items,
                ctx.clip_low,  # type: ignore[attr-defined]
                ctx.clip_high,  # type: ignore[attr-defined]
                ctx.kl_coef,  # type: ignore[attr-defined]
                ctx.scale,  # type: ignore[attr-defined]
                HAS_REF=ctx.has_ref,  # type: ignore[attr-defined]
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        return d_lp.view(*ctx.orig_shape), None, None, None, None, None, None, None, None  # type: ignore[attr-defined]


def triton_grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    ref_logp: torch.Tensor | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_coef: float = 0.04,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fused GRPO surrogate + Schulman k3 KL loss, returning (loss, mean_kl, clip_frac)."""
    m_f = mask.to(torch.float32)
    denom_val = float(normalizer) if normalizer is not None else max(float(m_f.sum().item()), 1.0)
    scale = 1.0 / max(denom_val, 1.0)

    if TRITON_AVAILABLE and logp.is_cuda and logp.numel() > 0:
        return _TritonGRPOLossFn.apply(
            logp.to(torch.float32),
            old_logp.to(torch.float32),
            ref_logp.to(torch.float32) if ref_logp is not None else None,
            advantages.to(torch.float32),
            m_f,
            float(clip_low),
            float(clip_high),
            float(kl_coef),
            scale,
        )

    lp = logp.to(torch.float32)
    olp = old_logp.to(torch.float32)
    adv = advantages.to(torch.float32)
    log_ratio = torch.clamp(lp - olp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    pg1 = -adv * ratio
    pg2 = -adv * clipped
    pg_loss = torch.maximum(pg1, pg2)
    if ref_logp is not None:
        kd = torch.clamp(ref_logp.to(torch.float32) - lp, -20.0, 20.0)
        kl = torch.exp(kd) - kd - 1.0
    else:
        kl = torch.zeros_like(lp)

    loss = (m_f * (pg_loss + kl_coef * kl)).sum() * scale
    tok_cnt = m_f.sum().clamp_min(1.0)
    mean_kl = ((m_f * kl).sum() / tok_cnt).detach()
    clip_frac = (((pg2 > pg1) & (m_f > 0)).float().sum() / tok_cnt).detach()
    return loss, mean_kl, clip_frac
