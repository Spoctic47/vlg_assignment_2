"""Decoder-only Transformer, with mathematical operations written explicitly."""

import math
import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x):
        return x @ self.weight.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, std=1, a=-3, b=3)

    def forward(self, token_ids):
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x):
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        rms = (work.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        return (work / rms * self.weight).to(x.dtype)


def silu(x):
    return x * torch.sigmoid(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, gated=True):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff) if gated else None

    def forward(self, x):
        hidden = silu(self.w1(x))
        if self.w3 is not None:
            hidden = hidden * self.w3(x)  # SwiGLU
        return self.w2(hidden)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        if d_k % 2:
            raise ValueError("RoPE needs an even head dimension")
        frequencies = theta ** (-torch.arange(0, d_k, 2, device=device).float() / d_k)
        angles = torch.arange(max_seq_len, device=device)[:, None] * frequencies
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, token_positions):
        cos = self.cos[token_positions].to(x.dtype)
        sin = self.sin[token_positions].to(x.dtype)

        # Rotate each consecutive pair of features by its positional angle.
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def softmax(x, dim):
    exp = (x - x.amax(dim=dim, keepdim=True)).exp()
    return exp / exp.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
        # Avoid NaNs when an entire row is masked.
        scores = scores.masked_fill(~mask.any(dim=-1, keepdim=True), 0)
    weights = softmax(scores, dim=-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0)
    return weights @ v


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len) if theta is not None else None

    def _split_heads(self, x):
        # (..., T, D) -> (..., H, T, D/H)
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)

    def forward(self, x, token_positions=None):
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        positions = torch.arange(x.size(-2), device=x.device)
        if self.rope is not None:
            pos = positions if token_positions is None else token_positions.unsqueeze(-2)
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        mask = positions[:, None] >= positions[None, :]
        out = scaled_dot_product_attention(q, k, v, mask)
        return self.output_proj(out.transpose(-2, -3).flatten(-2))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, context_length, rope_theta,
                 remove_rmsnorm=False, use_post_norm=False, ffn_type=None):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, num_heads, context_length, rope_theta)
        self.ln1 = nn.Identity() if remove_rmsnorm else RMSNorm(d_model)
        self.ln2 = nn.Identity() if remove_rmsnorm else RMSNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, gated=ffn_type != "silu")
        self.use_post_norm = use_post_norm

    def forward(self, x):
        # Default: pre-normalization with residual connections.
        if self.use_post_norm:
            x = self.ln1(x + self.attn(x))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff,
                 rope_theta=10000.0, remove_rmsnorm=False, use_post_norm=False,
                 remove_rope=False, ffn_type=None, tie_embeddings=False):
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model)
        theta = None if remove_rope else rope_theta
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, theta,
                             remove_rmsnorm, use_post_norm, ffn_type)
            for _ in range(num_layers)
        ])
        self.ln_final = nn.Identity() if remove_rmsnorm else RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)
        if tie_embeddings:
            self.lm_head.weight = self.token_embeddings.weight

    def forward(self, token_ids):
        if token_ids.size(-1) > self.context_length:
            raise ValueError("Input exceeds context length")
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))
