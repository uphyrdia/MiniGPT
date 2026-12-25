"""A decoder-only GPT. One token is one UTF-8 byte. No KV cache yet."""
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
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.d_model % self.n_heads:
            raise ValueError("Use positive sizes and make d_model divisible by n_heads.")


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        # One projection is equivalent to three independent linear maps.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        allowed = torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool).tril()
        self.register_buffer("allowed", allowed, persistent=False)

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape  # batch, sequence length, model dimension
        H, D = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, T, H, D).transpose(1, 2)  # [B, H, T, D]
        k = k.reshape(B, T, H, D).transpose(1, 2)
        v = v.reshape(B, T, H, D).transpose(1, 2)

        past_len = 0

        if kv_cache is not None:
            past_k, past_v = kv_cache
            past_len = past_k.size(2)

            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        scores = q @ k.transpose(-2, -1)
        scores = scores / sqrt(D)

        if T > 1:
            mask = self.allowed[past_len : past_len + T, : past_len + T]
            scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        y = weights @ v  # [B, H, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.out(y), (k, v)


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_ff)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(self, x, kv_cache=None):
        out, kv_cache = self.attn(self.ln1(x), kv_cache)
        x = x + out
        x = x + self.ff(self.ln2(x))
        return x, kv_cache


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig = GPTConfig()):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                nn.init.zeros_(layer.bias)
    
    def forward(self, ids, kv_caches=None):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("Expected nonempty [B, T] input.")

        B, T = ids.shape

        past_len = 0 if kv_caches is None else kv_caches[0][0].size(2)

        if past_len + T > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")

        positions = torch.arange(
            past_len, past_len + T, device=ids.device
        )

        x = self.token(ids) + self.position(positions) # (B, T, d_model) + (T, d_model): broadcasting

        new_kv_caches = []

        for i, block in enumerate(self.blocks):
            kv_cache = None if kv_caches is None else kv_caches[i]
            x, kv_cache = block(x, kv_cache)
            new_kv_caches.append(kv_cache)

        return self.head(self.ln_f(x)), new_kv_caches

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens: int):
        """Greedy baseline. Returns the prompt followed by the generated IDs."""

        if ids.ndim != 2 or ids.size(1) == 0 or max_new_tokens < 0:
            raise ValueError("Use a nonempty [B, T] prompt and a nonnegative token count.")
        if ids.size(1) + max_new_tokens > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")

        for _ in range(max_new_tokens):
            # Stage 2: keep this method unchanged as a reference for generate_cached.
            logits, _ = self(ids)
            logits = logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)

        return ids

    @torch.inference_mode()
    def generate_cached(self, ids, max_new_tokens: int):
        """Greedy autoregressive generation with a dynamic KV cache."""

        if ids.ndim != 2 or ids.size(1) == 0 or max_new_tokens < 0:
            raise ValueError("Use a nonempty [B, T] prompt and a nonnegative token count.")
        if ids.size(1) + max_new_tokens > self.cfg.max_seq_len:
            raise ValueError("Maximum sequence length exceeded.")
        if max_new_tokens == 0:
            return ids
        
        # --------------------------------------------------
        # Phase 1: Prefill
        # --------------------------------------------------

        logits, kv_caches = self(ids)

        # [B, T, vocab_size] -> [B, 1]
        logits = logits[:, -1, :]
        next_id = logits.argmax(dim=-1, keepdim=True)

        generated = [ids, next_id]

        # --------------------------------------------------
        # Phase 2: Decode
        # --------------------------------------------------

        for _ in range(max_new_tokens - 1):

            # Only process the most recently generated token.
            logits, kv_caches = self(next_id, kv_caches)

            # [B, 1, vocab_size] -> [B, 1]
            logits = logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)

            generated.append(next_id)

        return torch.cat(generated, dim=1)


def main():
    torch.manual_seed(42)

    model = GPT()
    model.eval()

    ids = torch.randint(0, model.cfg.vocab_size, (2, 16))

    with torch.inference_mode():

        # Without KV cache
        full_logits, _ = model(ids)

        # With KV cache
        cached_logits = []
        kv_caches = None

        for t in range(ids.size(1)):
            logits, kv_caches = model(
                ids[:, t:t+1], kv_caches
            )
            cached_logits.append(logits)

            assert kv_caches[0][0].size(2) == t + 1

        cached_logits = torch.cat(cached_logits, dim=1)

        max_error = (full_logits - cached_logits).abs().max()

        print("Maximum absolute error:", max_error.item())

        torch.testing.assert_close(
            full_logits,
            cached_logits,
            atol=1e-5,
            rtol=1e-4,
        )

        print("KV cache correctness test passed!")

        logits1, cache = model(ids[:, :6])
        logits2, cache = model(ids[:, 6:10], cache)
        logits3, cache = model(ids[:, 10:], cache)

        chunked_logits = torch.cat(
            [logits1, logits2, logits3], dim=1
        )

        torch.testing.assert_close(
            full_logits,
            chunked_logits,
            atol=1e-5,
            rtol=1e-4,
        )

        print("KV cache chunked correctness test passed!")

        for n in [0, 1, 2, 8, 32]:
            output1 = model.generate(ids, n)
            output2 = model.generate_cached(ids, n)

            assert torch.equal(output1, output2), (
                f"Generation mismatch for n={n}"
            )

        print("Cached generation correctness test passed!")

if __name__ == "__main__":
    main()
