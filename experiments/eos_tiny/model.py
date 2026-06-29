"""Tiny softmax-attention transformer for the Edge-of-Stability study (003-K2).

Adapted from the grokking GrokTransformer skeleton, with two deliberate changes
that matter for *this* study:

  1. **Explicit softmax attention.** We compute attention as
     softmax(QK^T / sqrt(d_head)) @ V written out by hand (not the fused SDPA
     kernel). The softmax / quadratic QK interaction is the load-bearing object
     of the study (does it break the minimalist linear-net sharpening law?), so
     it must be a plain, twice-differentiable autograd path for Hessian-vector
     products. A `attn_temp` knob scales the QK logits (the K2 falsifiable
     prediction #2 sweeps this).

  2. **Encoder-style, full-sequence, non-causal.** This is sequence
     classification: we attend over the whole sequence (no causal mask) and mean-pool
     the final hidden states before the classifier head.

Tiny by design: d_model=128, 1-2 layers. GELU/softmax everything is smooth, so
the loss is C^2 and the Hessian is well-defined for the power-iteration probe.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4,
                 attn_temp: float = 1.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.attn_temp = attn_temp
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.fc1 = nn.Linear(d_model, mlp_ratio * d_model, bias=False)
        self.fc2 = nn.Linear(mlp_ratio * d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)        # each [B, T, n_heads, d_head]
        q = q.transpose(1, 2)             # [B, n_heads, T, d_head]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # Explicit (hand-written) softmax attention; non-causal; temperature knob.
        scale = self.attn_temp / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, nh, T, T]
        attn = F.softmax(scores, dim=-1)
        # Softmax-saturation probe (P3/P4): mean attention entropy, detached so
        # it never enters the autograd graph or the Hessian.
        self.last_attn_entropy = (
            -(attn.clamp_min(1e-12).log() * attn).sum(-1)
        ).mean().detach()
        out = torch.matmul(attn, v)        # [B, nh, T, d_head]
        out = out.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(out)
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, n_classes: int = 2,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 1,
                 mlp_ratio: int = 4, attn_temp: float = 1.0,
                 init_scale: float = 1.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, mlp_ratio, attn_temp) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, bias=False)
        self.seq_len = seq_len
        self.init_scale = init_scale
        self.apply(self._init)

    def _init(self, m):
        s = self.init_scale
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02 * s)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02 * s)

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        x = x.mean(dim=1)          # mean-pool over sequence -> [B, d_model]
        return self.head(x)        # [B, n_classes]
