from __future__ import annotations

import torch

from mini_verl.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_fwd_bwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_ct,
        stride_st,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HALF_D: tl.constexpr,
        HALF_D_PAD: tl.constexpr,
        IS_BACKWARD: tl.constexpr,
    ) -> None:
        """Apply split-half RoPE (forward: +theta, backward: -theta) across Q and K heads."""
        tok = tl.program_id(0)
        head = tl.program_id(1)
        offs = tl.arange(0, HALF_D_PAD)
        mask = offs < HALF_D

        c1 = tl.load(cos_ptr + tok * stride_ct + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + tok * stride_ct + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + tok * stride_st + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + tok * stride_st + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        if head < NUM_Q_HEADS:
            in_base = q_ptr + tok * stride_qt + head * stride_qh
            out_base = q_out_ptr + tok * stride_qt + head * stride_qh
        else:
            kv_h = head - NUM_Q_HEADS
            in_base = k_ptr + tok * stride_kt + kv_h * stride_kh
            out_base = k_out_ptr + tok * stride_kt + kv_h * stride_kh

        x1 = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        if IS_BACKWARD:
            y1 = x1 * c1 + x2 * s2
            y2 = x2 * c2 - x1 * s1
        else:
            y1 = x1 * c1 - x2 * s1
            y2 = x2 * c2 + x1 * s2

        tl.store(out_base + offs, y1, mask=mask)
        tl.store(out_base + HALF_D + offs, y2, mask=mask)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _pytorch_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.to(q.dtype).unsqueeze(-2)
    s = sin.to(q.dtype).unsqueeze(-2)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class _TritonRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k have shape [..., H, D]; cos, sin have shape [..., D]
        q_shape = q.shape
        k_shape = k.shape
        num_q_heads, head_dim = q_shape[-2], q_shape[-1]
        num_kv_heads = k_shape[-2]
        n_tok = q.numel() // (num_q_heads * head_dim)

        q_3d = q.contiguous().view(n_tok, num_q_heads, head_dim)
        k_3d = k.contiguous().view(n_tok, num_kv_heads, head_dim)
        c_2d = cos.contiguous().view(n_tok, head_dim)
        s_2d = sin.contiguous().view(n_tok, head_dim)

        q_out = torch.empty_like(q_3d)
        k_out = torch.empty_like(k_3d)
        half_d = head_dim // 2
        half_d_pad = max(16, triton.next_power_of_2(half_d))

        if n_tok > 0:
            _rope_fwd_bwd_kernel[(n_tok, num_q_heads + num_kv_heads)](
                q_3d,
                k_3d,
                c_2d,
                s_2d,
                q_out,
                k_out,
                q_3d.stride(0),
                q_3d.stride(1),
                k_3d.stride(0),
                k_3d.stride(1),
                c_2d.stride(0),
                s_2d.stride(0),
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=num_kv_heads,
                HALF_D=half_d,
                HALF_D_PAD=half_d_pad,
                IS_BACKWARD=False,
                num_warps=2,
            )

        ctx.save_for_backward(c_2d, s_2d)
        ctx.q_shape = q_shape  # type: ignore[attr-defined]
        ctx.k_shape = k_shape  # type: ignore[attr-defined]
        ctx.half_d = half_d  # type: ignore[attr-defined]
        ctx.half_d_pad = half_d_pad  # type: ignore[attr-defined]
        return q_out.view(*q_shape), k_out.view(*k_shape)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dq: torch.Tensor,
        dk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        c_2d, s_2d = ctx.saved_tensors
        q_shape = ctx.q_shape  # type: ignore[attr-defined]
        k_shape = ctx.k_shape  # type: ignore[attr-defined]
        num_q_heads, head_dim = q_shape[-2], q_shape[-1]
        num_kv_heads = k_shape[-2]
        n_tok = c_2d.shape[0]

        dq_3d = dq.contiguous().view(n_tok, num_q_heads, head_dim)
        dk_3d = dk.contiguous().view(n_tok, num_kv_heads, head_dim)
        dq_in = torch.empty_like(dq_3d)
        dk_in = torch.empty_like(dk_3d)

        if n_tok > 0:
            _rope_fwd_bwd_kernel[(n_tok, num_q_heads + num_kv_heads)](
                dq_3d,
                dk_3d,
                c_2d,
                s_2d,
                dq_in,
                dk_in,
                dq_3d.stride(0),
                dq_3d.stride(1),
                dk_3d.stride(0),
                dk_3d.stride(1),
                c_2d.stride(0),
                s_2d.stride(0),
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=num_kv_heads,
                HALF_D=ctx.half_d,  # type: ignore[attr-defined]
                HALF_D_PAD=ctx.half_d_pad,  # type: ignore[attr-defined]
                IS_BACKWARD=True,
                num_warps=2,
            )
        return dq_in.view(*q_shape), dk_in.view(*k_shape), None, None


def triton_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable fused RoPE over Q and K without intermediate slice/concat allocations."""
    if TRITON_AVAILABLE and q.is_cuda and k.is_cuda and q.numel() > 0:
        return _TritonRoPEFn.apply(q, k, cos, sin)
    return _pytorch_rope(q, k, cos, sin)
