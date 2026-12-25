"""Train the four-layer GPT on text or quickly overfit the four demo examples."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from checkpoint import DEMO, ROOT, save_model
from model import GPT, GPTConfig


def examples():
    rows = (ROOT / "examples.txt").read_bytes().splitlines(keepends=True)
    seqs = [torch.tensor(list(row), dtype=torch.long) for row in rows]
    # Right padding cannot affect earlier predictions under causal attention.
    x = pad_sequence([s[:-1] for s in seqs], batch_first=True, padding_value=0)
    y = pad_sequence([s[1:] for s in seqs], batch_first=True, padding_value=-100)
    return x, y


def text_batch(data, batch_size, length):
    starts = torch.randint(len(data) - length, (batch_size,))
    windows = data[starts[:, None] + torch.arange(length + 1)]
    return windows[:, :-1].long(), windows[:, 1:].long()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Optional UTF-8 file for random training windows")
    p.add_argument("--tiny", action="store_true", help="Use the small demo architecture")
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=8, help="Only used with --data")
    p.add_argument("--out", type=Path, default=Path("trained.npz"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        p.error("steps and batch size must be positive")
    if args.out.resolve() == DEMO.resolve() or args.out.exists():
        p.error("Choose a new output path with --out to avoid overwriting a file.")
    torch.manual_seed(42)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    cfg = GPTConfig(d_model=64, n_layers=2, d_ff=256, max_seq_len=128) if args.tiny else GPTConfig()
    if args.data is None:
        x, y = (t.to(args.device) for t in examples())
    else:
        raw = bytearray(args.data.read_bytes())
        if len(raw) < 2:
            p.error("Training text must contain at least two bytes.")
        data = torch.frombuffer(raw, dtype=torch.uint8)
        length = min(cfg.max_seq_len, len(data) - 1)

    model = GPT(cfg).to(args.device).train()
    lr = 0.003 if args.tiny else 0.0005
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99))
    print(f"{sum(t.numel() for t in model.parameters()):,} parameters on {args.device}")
    for step in range(1, args.steps + 1):
        if args.data is not None:
            x, y = (t.to(args.device) for t in text_batch(data, args.batch_size, length))
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"step {step:5d}   loss {loss.item():.4f}")

    save_model(model, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
