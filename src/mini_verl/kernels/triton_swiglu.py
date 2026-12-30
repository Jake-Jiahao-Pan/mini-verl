from __future__ import annotations

import torch
import torch.nn.functional as F

from mini_verl.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        stride_g,
        stride_u,
        stride_o,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Compute out = silu(gate) * up saving only (gate, up) for backward."""
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        g = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + row * stride_o + cols, out, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        dout_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        stride_do,
        stride_g,
        stride_u,
        stride_dg,
        stride_du,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Recompute sigmoid(gate) in registers to emit (dgate, dup) without intermediate buffers."""
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        dout = tl.load(dout_ptr + row * stride_do + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        dg = dout * u * dsilu
        du = dout * silu_g

        tl.store(dgate_ptr + row * stride_dg + cols, dg, mask=mask)
        tl.store(dup_ptr + row * stride_du + cols, du, mask=mask)


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> torch.Tensor:
        out_shape = gate.shape
        n_cols = out_shape[-1]
        g_2d = gate.contiguous().view(-1, n_cols)
        u_2d = up.contiguous().view(-1, n_cols)
        n_rows = g_2d.shape[0]
        out = torch.empty_like(g_2d)

        if n_rows > 0:
            block_size = 1024 if n_cols >= 1024 else triton.next_power_of_2(n_cols)
            grid = (n_rows, triton.cdiv(n_cols, block_size))
            _swiglu_fwd_kernel[grid](
                g_2d,
                u_2d,
                out,
                g_2d.stride(0),
                u_2d.stride(0),
                out.stride(0),
                n_cols,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )

        ctx.save_for_backward(g_2d, u_2d)
        ctx.out_shape = out_shape  # type: ignore[attr-defined]
        return out.view(*out_shape)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dout: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_2d, u_2d = ctx.saved_tensors
        out_shape = ctx.out_shape  # type: ignore[attr-defined]
        n_cols = out_shape[-1]
        n_rows = g_2d.shape[0]

        do_2d = dout.contiguous().view(-1, n_cols)
        dgate = torch.empty_like(g_2d)
        dup = torch.empty_like(u_2d)
        if n_rows > 0:
            block_size = 1024 if n_cols >= 1024 else triton.next_power_of_2(n_cols)
            grid = (n_rows, triton.cdiv(n_cols, block_size))
            _swiglu_bwd_kernel[grid](
                do_2d,
                g_2d,
                u_2d,
                dgate,
                dup,
                do_2d.stride(0),
                g_2d.stride(0),
                u_2d.stride(0),
                dgate.stride(0),
                dup.stride(0),
                n_cols,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        return dgate.view(*out_shape), dup.view(*out_shape)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Differentiable SwiGLU activation silu(gate) * up with fused Triton forward & backward."""
    if TRITON_AVAILABLE and gate.is_cuda and up.is_cuda and gate.numel() > 0:
        return _TritonSwiGLUFn.apply(gate, up)
    return F.silu(gate) * up
