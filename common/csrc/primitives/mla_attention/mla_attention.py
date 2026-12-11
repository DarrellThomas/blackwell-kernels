# Copyright (c) 2026 Darrell Thomas. MIT License. See LICENSE file.

"""Python bindings for Multi-Latent Attention (MLA) on sm_120."""

import torch


def _is_bthd(layout: str) -> bool:
    lay = layout.lower()
    if lay not in ("bhtd", "bthd"):
        raise ValueError(f"layout must be 'bhtd' or 'bthd', got {layout!r}")
    return lay == "bthd"


def mla_attn_forward(
    Q_nope: torch.Tensor,   # [B, H, T, D_NOPE] or [B, T, H, D_NOPE] BF16
    Q_rope: torch.Tensor,   # [B, H, T, D_ROPE] or [B, T, H, D_ROPE] BF16
    K_nope: torch.Tensor,   # [B, H, S, D_NOPE] or [B, S, H, D_NOPE] BF16
    K_rope: torch.Tensor,   # [B, H, S, D_ROPE] or [B, S, H, D_ROPE] BF16
    V: torch.Tensor,        # [B, H, S, D_V] or [B, S, H, D_V] BF16
    causal: bool = True,
    scale: float | None = None,
    layout: str = "bhtd",   # "bhtd" or "bthd"
) -> tuple[torch.Tensor, torch.Tensor]:
    """MLA forward pass optimized for RTX 5090 (sm_120).

    Args:
        layout: "bhtd" for [B,H,T,D] (default), "bthd" for [B,T,H,D]

    Returns:
        O: [B, H, T, D_V] or [B, T, H, D_V] BF16 (same layout as the inputs)
        L: [B, H, T]       FP32  (logsumexp for backward, always BHT)

    Inputs are read in place via strides; any view with a contiguous last dim and
    16-byte-aligned B/H/T strides works (no transpose copies are made).
    """
    from blackwell_kernels._C import mla_attn_forward as _mla_fwd

    if scale is None:
        d_qk = Q_nope.shape[-1] + Q_rope.shape[-1]
        scale = d_qk ** -0.5

    bthd = _is_bthd(layout)
    return _mla_fwd(Q_nope, Q_rope, K_nope, K_rope, V, scale, causal, bthd)


class MLAAttentionFunc(torch.autograd.Function):
    """torch.autograd wrapper for MLA forward + backward."""

    @staticmethod
    def forward(ctx, Q_nope, Q_rope, K_nope, K_rope, V, causal, scale, layout="bhtd"):
        O, L = mla_attn_forward(Q_nope, Q_rope, K_nope, K_rope, V, causal, scale, layout)
        ctx.save_for_backward(Q_nope, Q_rope, K_nope, K_rope, V, O, L)
        ctx.causal = causal
        ctx.scale = scale
        ctx.bthd = _is_bthd(layout)
        return O

    @staticmethod
    def backward(ctx, dO):
        from blackwell_kernels._C import mla_attn_backward as _mla_bwd
        Q_nope, Q_rope, K_nope, K_rope, V, O, L = ctx.saved_tensors
        # dO arrives in O's layout; .contiguous() is a no-op unless autograd handed
        # us an unusual view (kernel needs contiguous D + 16B-aligned strides).
        dO = dO.contiguous()
        dQ_nope, dQ_rope, dK_nope, dK_rope, dV = _mla_bwd(
            dO, Q_nope, Q_rope, K_nope, K_rope, V, O, L,
            ctx.scale, ctx.causal, ctx.bthd)
        return dQ_nope, dQ_rope, dK_nope, dK_rope, dV, None, None, None


def mla_attention(
    Q_nope: torch.Tensor,
    Q_rope: torch.Tensor,
    K_nope: torch.Tensor,
    K_rope: torch.Tensor,
    V: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
    layout: str = "bhtd",
) -> torch.Tensor:
    """Drop-in replacement for the attention portion of MLAttention.forward().

    layout="bthd" takes [B,T,H,D] tensors directly (e.g. straight out of the
    projection reshape, no .transpose(1, 2)) and returns O and all gradients in
    [B,T,H,D]. layout="bhtd" (default) keeps the original [B,H,T,D] contract.
    """
    if scale is None:
        d_qk = Q_nope.shape[-1] + Q_rope.shape[-1]
        scale = d_qk ** -0.5
    _is_bthd(layout)  # validate early
    return MLAAttentionFunc.apply(Q_nope, Q_rope, K_nope, K_rope, V, causal, scale, layout)
