from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 4
    d_head: int = 64
    n_kv_heads: int = 2
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_base: int = 10000

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.d_model != self.n_heads * self.d_head:
            raise ValueError("Use positive sizes and ensure d_model = n_heads * d_head.")
        if self.d_head % 2:
            raise ValueError("RoPE requires an even d_head.")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads.")


class RotaryPositionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, c, s):
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        y_even = x_even * c - x_odd * s
        y_odd = x_even * s + x_odd * c

        return torch.stack([y_even, y_odd], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.n_kv_heads = cfg.n_kv_heads
        self.qkv = nn.Linear(
            cfg.d_model,
            (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.d_head
        )
        self.rope = RotaryPositionEmbedding()
        self.out = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x, t, c, s, k_cache, v_cache, mask=None):
        B, T, C = x.shape  # batch, sequence length, model dimension
        H, H_kv, D = self.n_heads, self.n_kv_heads, self.d_head
        group_size = H // H_kv

        q, k, v = self.qkv(x).split(
            [H * D, H_kv * D, H_kv * D],
            dim=-1
        )

        q = q.reshape(B, T, H, D).transpose(1, 2)   # [B, H, T, D]
        k = k.reshape(B, T, H_kv, D).transpose(1, 2)    # [B, H_kv, T, D]
        v = v.reshape(B, T, H_kv, D).transpose(1, 2)    # [B, H_kv, T, D]

        c = c.to(q.dtype)
        s = s.to(q.dtype)

        q = self.rope(q, c, s)
        k = self.rope(k, c, s)

        if k_cache is not None and v_cache is not None:
            k_cache[:,:,t:t+T,:] = k
            v_cache[:,:,t:t+T,:] = v
            k = k_cache[:,:,:t+T,:]
            v = v_cache[:,:,:t+T,:]

        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)

        scores = q @ k.transpose(-2, -1) # [B, H, T, t + T]
        scores = scores / sqrt(D)

        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        y = weights @ v  # [B, H, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.out(y)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.gelu(gate) * value)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.ff = FeedForward(cfg)

    def forward(self, x, t, c, s, k_cache, v_cache, mask=None):
        out = self.attn(self.norm1(x), t, c, s, k_cache, v_cache, mask)
        x = x + out
        x = x + self.ff(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg=GPTConfig()):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_buffers(cfg)
        self.apply(self._init_weights)

    def _init_buffers(self, cfg):
        causal_mask = torch.ones(
            cfg.max_seq_len, 
            cfg.max_seq_len, 
            dtype=torch.bool
        ).tril()
        
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        inv_freq = 1.0 / (
            cfg.rope_base ** (torch.arange(0, cfg.d_head, 2).float() / cfg.d_head)
        )
        positions = torch.arange(
            0,
            cfg.max_seq_len,
            dtype=torch.float32
        )
        angles = torch.outer(positions, inv_freq)
        c = angles.cos()
        s = angles.sin()

        self.register_buffer("c", c, persistent=False)
        self.register_buffer("s", s, persistent=False)

    @staticmethod
    def _init_weights(layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                nn.init.zeros_(layer.bias)
    
    def forward(self, ids, t=0, k_caches=None, v_caches=None):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("Expected nonempty [B, T] input.")
        if t < 0:
            raise ValueError("Cache position must be nonnegative.")
        if (k_caches is None) != (v_caches is None):
            raise ValueError("Both K and V caches must be provided together.")
        if t > 0 and k_caches is None:
            raise ValueError("Nonzero cache position requires KV caches.")
        
        B, T = ids.shape
        
        if t + T > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")
        
        mask = None
        if T > 1:
            mask = self.causal_mask[t:t + T, :t + T]

        x = self.token(ids)

        c = self.c[t:t + T]
        s = self.s[t:t + T]

        for i, block in enumerate(self.blocks):
            k_cache = None if k_caches is None else k_caches[i]
            v_cache = None if v_caches is None else v_caches[i]
            x = block(x, t, c, s, k_cache, v_cache, mask)

        return self.head(self.norm(x)), t + T

    def allocate_kv_cache(self, batch_size, cache_len):
        cfg = self.cfg

        shape = (
            cfg.n_layers,
            batch_size,
            cfg.n_kv_heads,
            cache_len,
            cfg.d_head,
        )

        k_caches = self.token.weight.new_empty(shape)
        v_caches = self.token.weight.new_empty(shape)

        return k_caches, v_caches

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens: int):
        """Greedy baseline. Returns the prompt followed by the generated IDs."""

        if ids.ndim != 2 or ids.size(1) == 0 or max_new_tokens < 0:
            raise ValueError("Use a nonempty [B, T] prompt and a nonnegative token count.")
        if ids.size(1) + max_new_tokens > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")

        for _ in range(max_new_tokens):
            logits, _ = self(ids)
            logits = logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)

        return ids

    @torch.inference_mode()
    def generate_cached(self, ids, max_new_tokens: int):
        """Greedy autoregressive generation with a preallocated KV cache."""

        if ids.ndim != 2 or ids.size(1) == 0 or max_new_tokens < 0:
            raise ValueError("Use a nonempty [B, T] prompt and a nonnegative token count.")
        if ids.size(1) + max_new_tokens > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")
        if max_new_tokens == 0:
            return ids

        B, T = ids.shape

        k_caches, v_caches = self.allocate_kv_cache(
            B, T + max_new_tokens
        )

        param = next(self.parameters())
        device, dtype = param.device, param.dtype

        k_caches = [torch.empty(
            B,
            self.cfg.n_kv_heads,
            self.cfg.max_seq_len,
            self.cfg.d_head,
            device=device,
            dtype=dtype,
        ) for _ in range(self.cfg.n_layers)]

        v_caches = [torch.empty(
            B,
            self.cfg.n_kv_heads,
            self.cfg.max_seq_len,
            self.cfg.d_head,
            device=device,
            dtype=dtype,
        ) for _ in range(self.cfg.n_layers)]

        # --------------------------------------------------
        # Phase 1: Prefill
        # --------------------------------------------------

        t = 0
        logits, t = self(ids, t, k_caches, v_caches)

        # [B, T, vocab_size] -> [B, 1]
        logits = logits[:, -1, :]
        next_id = logits.argmax(dim=-1, keepdim=True)

        generated = [ids, next_id]

        # --------------------------------------------------
        # Phase 2: Decode
        # --------------------------------------------------
        
        for _ in range(max_new_tokens - 1):

            # Only process the most recently generated token.
            logits, t = self(next_id, t, k_caches, v_caches)

            # [B, 1, vocab_size] -> [B, 1]
            logits = logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)

            generated.append(next_id)

        return torch.cat(generated, dim=1)
