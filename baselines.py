"""Control Baselines for Stage-1 Kill-Arena (matched parameter budget ~1.4M, RoPE for length OOD).

Ctrl-0: StandardTransformer (L=4 non-tied RoPE layers, single forward pass, Backprop).
Ctrl-1: LoopedTransformer   (2 weight-tied RoPE layers looped T=6 times with gated input injection, BPTT).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arena import VOCAB_SIZE, NUM_NODE_CLASSES


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope_cos_sin(seq_len: int, d_head: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    half = d_head // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (L, half)
    cos = freqs.cos().to(dtype)[None, None, :, :]  # (1, 1, L, half)
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, Dh)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    """Pre-norm bidirectional RoPE Transformer block (shared cleanly across models)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 2 == 0
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = _rope_cos_sin(L, self.d_head, x.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        bias = torch.zeros((B, 1, 1, L), device=x.device, dtype=q.dtype)
        bias.masked_fill_(~attn_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h2)))
        return x


def _extract_heads(
    h: torch.Tensor,
    query_pos: torch.Tensor,
    cls_head: nn.Module,
    node_head: nn.Module,
) -> Dict[str, torch.Tensor]:
    sat_logits = cls_head(h[:, 0])
    B, N = query_pos.shape
    D = h.size(-1)
    idx = query_pos.unsqueeze(-1).expand(B, N, D)
    q_h = torch.gather(h, dim=1, index=idx)
    node_logits = node_head(q_h)
    return {"sat_logits": sat_logits, "node_logits": node_logits}


class StandardTransformer(nn.Module):
    """Ctrl-0: Standard L-layer bidirectional RoPE Transformer (single pass, fixed depth)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 512,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.tok_emb(tokens)
        x = x + F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.norm(x)
        return _extract_heads(x, query_pos, self.cls_head, self.node_head)


class LoopedTransformer(nn.Module):
    """Ctrl-1: Weight-tied RoPE Looped Transformer with residual input injection (BPTT)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        n_inner_layers: int = 2,
        default_steps: int = 6,
    ):
        super().__init__()
        self.default_steps = default_steps
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.in_gate = nn.Linear(d_model, d_model, bias=False)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_inner_layers)])
        self.norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        u = self.tok_emb(tokens)
        u = u + F.silu(self.local_conv(u.transpose(1, 2)).transpose(1, 2))
        u_inj = self.in_gate(u)
        x = u
        for step in range(T):
            if step > 0:
                x = x + u_inj
            for blk in self.blocks:
                x = blk(x, attn_mask)
        x = self.norm(x)
        return _extract_heads(x, query_pos, self.cls_head, self.node_head)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def supervised_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    is_sat = batch["is_sat"].to(device)
    node_labels = batch["node_labels"].to(device)
    loss_sat = F.cross_entropy(out["sat_logits"], is_sat)
    valid = node_labels != -100
    if valid.any():
        loss_node = F.cross_entropy(out["node_logits"][valid], node_labels[valid])
    else:
        loss_node = torch.tensor(0.0, device=device)
    return loss_sat + loss_node
