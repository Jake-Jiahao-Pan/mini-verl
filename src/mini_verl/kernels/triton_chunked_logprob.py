from __future__ import annotations

import torch
import torch.nn.functional as F

from mini_verl.kernels.triton_rmsnorm import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _chunk_lse_logp_entropy_fwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        logp_ptr,
        entropy_ptr,
        stride_row,
        vocab_size,
        inv_temp,
        BLOCK_V: tl.constexpr,
    ) -> None:
        """Compute online LogSumExp, target log-prob, and Shannon entropy in 1 pass over vocab."""
        row = tl.program_id(0)
        row_ptr = logits_ptr + row * stride_row

        m_i = -float("inf")
        d_i = 0.0
        ez_i = 0.0

        for v0 in range(0, vocab_size, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < vocab_size
            z = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_temp
            z_masked = tl.where(mask, z, -float("inf"))
            m_blk = tl.max(z_masked, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            rescale = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
            exp_z = tl.where(mask, tl.exp(z_masked - m_new), 0.0)

            d_i = d_i * rescale + tl.sum(exp_z, axis=0)
            ez_i = ez_i * rescale + tl.sum(exp_z * tl.where(mask, z, 0.0), axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        tgt = tl.load(targets_ptr + row)
        safe_tgt = tl.where(tgt >= 0, tgt, 0)
        tgt_u = tl.load(row_ptr + safe_tgt).to(tl.float32)
        logp = tgt_u * inv_temp - lse
        ent = lse - ez_i / d_i

        valid = tgt >= 0
        tl.store(lse_ptr + row, lse)
        tl.store(logp_ptr + row, tl.where(valid, logp, 0.0))
        tl.store(entropy_ptr + row, tl.where(valid, ent, 0.0))

    @triton.jit
    def _chunk_logp_entropy_bwd_inplace_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        ent_ptr,
        grad_logp_ptr,
        grad_ent_ptr,
        stride_row,
        vocab_size,
        inv_temp,
        BLOCK_V: tl.constexpr,
    ) -> None:
        """Overwrite FP16/BF16 logits chunk in-place with exact dL/d_logits gradient."""
        row = tl.program_id(0)
        row_ptr = logits_ptr + row * stride_row

        tgt = tl.load(targets_ptr + row)
        lse = tl.load(lse_ptr + row)
        ent = tl.load(ent_ptr + row)
        glp = tl.load(grad_logp_ptr + row).to(tl.float32)
        gent = tl.load(grad_ent_ptr + row).to(tl.float32)
        is_valid = tgt >= 0

        for v0 in range(0, vocab_size, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < vocab_size
            u = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            z = u * inv_temp
            p = tl.where(mask, tl.exp(z - lse), 0.0)
            is_tgt = offs == tgt
            d_logp_z = glp * (tl.where(is_tgt, 1.0, 0.0) - p)
            d_ent_z = gent * (-p * (z - lse + ent))
            du = tl.where(is_valid, (d_logp_z + d_ent_z) * inv_temp, 0.0)
            tl.store(row_ptr + offs, du.to(logits_ptr.dtype.element_ty), mask=mask)


def _chunked_logprobs_pytorch(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tok = hidden.shape[0]
    inv_temp = 1.0 / max(temperature, 1e-6)
    safe_targets = targets.clamp_min(0)
    logp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        logits = F.linear(hidden[start:end], lm_head_weight).float() * inv_temp
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        chosen = log_probs.gather(1, safe_targets[start:end].unsqueeze(-1)).squeeze(-1)
        ent = -(probs * log_probs).sum(dim=-1)
        valid = targets[start:end] >= 0
        logp_chunks.append(torch.where(valid, chosen, torch.zeros_like(chosen)))
        ent_chunks.append(torch.where(valid, ent, torch.zeros_like(ent)))
    return torch.cat(logp_chunks, dim=0), torch.cat(ent_chunks, dim=0)


class _TritonChunkedLogProbFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
        temperature: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, hidden_dim = hidden.shape
        vocab_size = lm_head_weight.shape[0]
        inv_temp = 1.0 / max(temperature, 1e-6)

        lse = torch.empty((n_tok,), device=hidden.device, dtype=torch.float32)
        logp = torch.empty((n_tok,), device=hidden.device, dtype=torch.float32)
        ent = torch.empty((n_tok,), device=hidden.device, dtype=torch.float32)
        block_v = 4096 if vocab_size >= 4096 else max(256, triton.next_power_of_2(vocab_size))

        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                rows = end - start
                logits_c = torch.matmul(hidden[start:end], lm_head_weight.t()).contiguous()
                _chunk_lse_logp_entropy_fwd_kernel[(rows,)](
                    logits_c,
                    targets[start:end],
                    lse[start:end],
                    logp[start:end],
                    ent[start:end],
                    logits_c.stride(0),
                    vocab_size,
                    inv_temp,
                    BLOCK_V=block_v,
                    num_warps=8 if block_v >= 2048 else 4,
                )

        ctx.save_for_backward(hidden, lm_head_weight, targets, lse, ent)
        ctx.inv_temp = inv_temp  # type: ignore[attr-defined]
        ctx.chunk_size = chunk_size  # type: ignore[attr-defined]
        ctx.block_v = block_v  # type: ignore[attr-defined]
        ctx.vocab_size = vocab_size  # type: ignore[attr-defined]
        return logp, ent

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_logp: torch.Tensor | None,
        grad_ent: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        hidden, lm_head_weight, targets, lse, ent = ctx.saved_tensors
        n_tok = hidden.shape[0]
        vocab_size = ctx.vocab_size  # type: ignore[attr-defined]
        inv_temp = ctx.inv_temp  # type: ignore[attr-defined]
        chunk_size = ctx.chunk_size  # type: ignore[attr-defined]
        block_v = ctx.block_v  # type: ignore[attr-defined]

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        grad_hidden = torch.empty_like(hidden) if need_dh else None
        grad_weight = torch.zeros_like(lm_head_weight) if need_dw else None

        glp = (
            grad_logp.contiguous()
            if grad_logp is not None
            else torch.zeros((n_tok,), device=hidden.device, dtype=torch.float32)
        )
        gent = (
            grad_ent.contiguous()
            if grad_ent is not None
            else torch.zeros((n_tok,), device=hidden.device, dtype=torch.float32)
        )

        w_t = lm_head_weight.t()
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            rows = end - start
            h_c = hidden[start:end]
            logits_c = torch.matmul(h_c, w_t).contiguous()
            _chunk_logp_entropy_bwd_inplace_kernel[(rows,)](
                logits_c,
                targets[start:end],
                lse[start:end],
                ent[start:end],
                glp[start:end],
                gent[start:end],
                logits_c.stride(0),
                vocab_size,
                inv_temp,
                BLOCK_V=block_v,
                num_warps=8 if block_v >= 2048 else 4,
            )
            if grad_hidden is not None:
                torch.matmul(logits_c, lm_head_weight, out=grad_hidden[start:end])
            if grad_weight is not None:
                grad_weight.addmm_(logits_c.t(), h_c)

        return grad_hidden, grad_weight, None, None, None


def triton_chunked_log_probs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact chosen-token logp & entropy without materializing full [N, V] logits."""
    orig_shape = hidden.shape[:-1]
    hidden_dim = hidden.shape[-1]
    h_2d = hidden.contiguous().view(-1, hidden_dim)
    t_1d = targets.contiguous().view(-1)

    if h_2d.shape[0] == 0:
        z = torch.empty(orig_shape, device=hidden.device, dtype=torch.float32)
        return z, z.clone()

    if (
        TRITON_AVAILABLE
        and h_2d.is_cuda
        and lm_head_weight.is_cuda
        and h_2d.dtype == lm_head_weight.dtype
    ):
        logp, ent = _TritonChunkedLogProbFn.apply(
            h_2d, lm_head_weight, t_1d, float(temperature), int(chunk_size)
        )
    else:
        logp, ent = _chunked_logprobs_pytorch(
            h_2d, lm_head_weight, t_1d, float(temperature), int(chunk_size)
        )
    return logp.view(*orig_shape), ent.view(*orig_shape)
