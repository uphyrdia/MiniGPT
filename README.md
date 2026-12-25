# Mini GPT · Stage 1

A PyTorch decoder-only Transformer with explicit causal attention and a greedy generation loop. You can start working on KV caching immediately. The bundled toy weights have already learned four short lists, so no training or dataset download is required.

## Quick start

In the extracted `mini-gpt` folder, use Python 3.10+ with PyTorch and NumPy. If your WSL environment already has both packages, skip the installation line.

```bash
python -m pip install -r requirements.txt
python generate.py
python -m unittest -v
```

The first command after installation completes the prompt `"Planets: "` with 63 additional bytes, including a newline. Expected output is

```text
Planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune.
```

Try another prompt, or use the independent NumPy check if PyTorch is unavailable.

```bash
python generate.py --prompt "Seasons: " --tokens 32 --device cpu
python check_numpy.py
```

The PyTorch scripts automatically use CUDA if available. To require a GPU, pass `--device cuda`. Each token is one UTF-8 byte. The prompt must be nonempty. The output length is fixed because the model has no special end token. Keep the combined length within the context limit. Unfamiliar prompts can yield nonsense or incomplete UTF-8.

## Where to look first

Open `model.py` and read these three methods in order.

1. **GPT.generate** recomputes the full prefix on each step. Only the logits at the last position choose the next byte. Keep this method as a correctness baseline.
2. **GPT.forward** adds learned position embeddings and applies the blocks. A logit vector at position i predicts the byte at i + 1.
3. **CausalSelfAttention.forward** reshapes the three projections into heads. The mask allows keys j ≤ i. Each row of the softmax sums to one over visible keys.

| Setting | GPTConfig defaults | Bundled demo |
| --- | ---: | ---: |
| Vocabulary | 256 | 256 |
| Layers | 4 | 2 |
| Heads per layer | 4 | 4 |
| Model width | 256 | 64 |
| FFN width | 1024 | 256 |
| Maximum bytes | 512 | 128 |

Both use pre-LayerNorm, GELU, residual connections and independent input/output weights. There is no dropout. The demo checkpoint was trained with a separate NumPy implementation on the four lines in `examples.txt`. Its purpose is to provide predictable outputs for testing. The included PyTorch training script can fit its own checkpoint.

## Your first Stage 2 experiment

For the prompt `"Planets: "`, prefill sees 9 input bytes. With the toy weights and a batch of one, each layer's K and V should each have shape `[1, 4, 9, 16]`. The last logits predict `M`. Feed only `M` next, using position 9. Each layer now has one query and ten keys, with attention scores shaped `[1, 4, 1, 10]`. The next prediction should be `e`.

Keep a separate (K, V) pair per layer and reset the list for each new request. A single new query can see all ten valid keys. Slicing the first row of the original triangular mask would hide nine of them. For a chunk of new queries with P cached tokens, allow key j when j ≤ P + i for local query index i.

Compare the cached logits to the full-prefix logits at each step with `torch.testing.assert_close`. Use the same forced input sequence for both paths so one wrong prediction cannot change all subsequent inputs. You can start with this short reference calculation.

```python
import torch
from checkpoint import load_model

model = load_model()
ids = torch.tensor([list(b"Planets: Mercury")])
with torch.inference_mode():
    for n in range(9, ids.size(1) + 1):
        ref = model(ids[:, :n])[:, -1, :]
        print(n, repr(chr(ref.argmax(dim=-1).item())))
```

For performance experiments, instantiate `GPT().eval().to("cuda")` with random weights and random integer IDs. Correctness and timing do not require trained weights. Use the same model, input IDs, dtype and device for both paths.

## Optional training

```bash
python train.py --tiny --steps 160 --out small.npz
python generate.py --checkpoint small.npz
python train.py --data my_text.txt --steps 1000 --batch-size 4 --out custom.npz
python generate.py --checkpoint custom.npz --prompt "Once " --tokens 100
```

The last two commands assume you supply a UTF-8 file named `my_text.txt`. Without `--tiny`, training uses the four-layer defaults. Without `--data`, it uses all four example lines per update and ignores right padding in the loss. With a file, it draws random contiguous windows with next-byte targets. Use a new output path for each run. Checkpoints store weights and configuration only.

## Checks

`test_model.py` covers output shape, causal invariance, generation, context limits, training pairs, backpropagation, saving/loading, and parity with the NumPy reference. `check_numpy.py` independently evaluates the demo in float64, one head at a time. It checks causal prefixes and all four greedy completions without importing PyTorch.
