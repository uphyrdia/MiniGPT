"""Independent CPU reference for demo.npz. Only NumPy is required."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_demo():
    with np.load(ROOT / "demo.npz", allow_pickle=False) as data:
        cfg = json.loads(data["config"].item())
        weights = {k: data[k].astype(np.float64) for k in data.files if k != "config"}
    return cfg, weights


def reference(ids, cfg, w):
    """One sequence. Compute heads separately for comparison with PyTorch."""
    def linear(x, name):
        return x @ w[name + ".weight"].T + w.get(name + ".bias", 0)

    def norm(x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        rms = np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        return centered / rms * w[name + ".weight"] + w[name + ".bias"]

    x = w["token.weight"][ids] + w["position.weight"][:len(ids)]
    future = np.triu_indices(len(ids), 1)
    for i in range(cfg["n_layers"]):
        p = f"blocks.{i}."
        z = norm(x, p + "ln1")
        qkv = linear(z, p + "attn.qkv")
        q, k, v = np.split(qkv, 3, axis=-1)
        heads = []
        for qh, kh, vh in zip(*(np.split(t, cfg["n_heads"], axis=-1) for t in (q, k, v))):
            scores = qh @ kh.T / math.sqrt(qh.shape[1])
            scores[future] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            heads.append((prob / prob.sum(axis=-1, keepdims=True)) @ vh)
        x = x + linear(np.concatenate(heads, axis=-1), p + "attn.out")
        z = linear(norm(x, p + "ln2"), p + "ff.up")
        gelu = z * 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2)))
        x = x + linear(gelu, p + "ff.down")
    return linear(norm(x, "ln_f"), "head")


if __name__ == "__main__":
    cfg, weights = load_demo()
    for line in (ROOT / "examples.txt").read_bytes().splitlines(keepends=True):
        prefix = list(line[:line.index(b":") + 2])
        full = reference(list(line[:-1]), cfg, weights)
        np.testing.assert_allclose(reference(prefix, cfg, weights), full[:len(prefix)], atol=1e-8)
        while len(prefix) < len(line):
            logits = reference(prefix, cfg, weights)
            prefix.append(int(logits[-1].argmax()))
        if bytes(prefix) != line:
            raise AssertionError(f"Unexpected completion: {bytes(prefix)!r}")
        print(bytes(prefix).decode(), end="")
    print("All four greedy completions and causal prefix checks passed.")
