from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        stride_x,
        stride_y,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Compute y = (x * rsqrt(mean(x^2) + eps)) * w and store per-row rstd for backward."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(mean_sq + eps)
        y = (x * rstd) * w

        tl.store(y_ptr + row * stride_y + cols, y, mask=mask)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _rms_norm_bwd_dx_dw_part_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        stride_dw,
        n_rows,
        n_cols,
        ROWS_PER_GROUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Compute exact RMSNorm dx per row and accumulate deterministic group-level partial dw."""
        gid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        row_start = gid * ROWS_PER_GROUP
        row_end = tl.minimum(row_start + ROWS_PER_GROUP, n_rows)
        for row in range(row_start, row_end):
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)

            x_hat = x * rstd
            m = dy * w
            dot_mx = tl.sum(m * x_hat, axis=0) / n_cols
            dx = rstd * (m - x_hat * dot_mx)
            tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
            dw_acc += dy * x_hat

        tl.store(dw_part_ptr + gid * stride_dw + cols, dw_acc, mask=mask)


def _pytorch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rstd * weight.float()).to(x.dtype)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        block_size = triton.next_power_of_2(n_cols)

        y = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
            _rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                weight,
                y,
                rstd,
                x_2d.stride(0),
                y.stride(0),
                n_cols,
                eps,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape  # type: ignore[attr-defined]
        ctx.n_cols = n_cols  # type: ignore[attr-defined]
        ctx.block_size = block_size  # type: ignore[attr-defined]
        return y.view(*orig_shape)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        x_2d, weight, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape  # type: ignore[attr-defined]
        n_cols = ctx.n_cols  # type: ignore[attr-defined]
        block_size = ctx.block_size  # type: ignore[attr-defined]
        n_rows = x_2d.shape[0]

        dy_2d = dy.contiguous().view(-1, n_cols)
        dx = torch.empty_like(x_2d)
        if n_rows == 0:
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return dx.view(*orig_shape), dw, None

        rows_per_group = max(1, min(32, (n_rows + 127) // 128))
        num_groups = (n_rows + rows_per_group - 1) // rows_per_group
        dw_part = torch.empty((num_groups, n_cols), device=x_2d.device, dtype=torch.float32)

        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _rms_norm_bwd_dx_dw_part_kernel[(num_groups,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx,
            dw_part,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx.stride(0),
            dw_part.stride(0),
            n_rows,
            n_cols,
            ROWS_PER_GROUP=rows_per_group,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return dx.view(*orig_shape), dw, None


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable RMSNorm using fused Triton forward & deterministic backward kernels."""
    n_cols = x.shape[-1]
    if (
        TRITON_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and triton.next_power_of_2(n_cols) <= 8192
    ):
        return _TritonRMSNormFn.apply(x, weight, eps)
    return _pytorch_rms_norm(x, weight, eps)
