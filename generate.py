"""Run the uncached PyTorch baseline on a UTF-8 prompt."""
import argparse
from pathlib import Path

import torch

from checkpoint import DEMO, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEMO)
    parser.add_argument("--prompt", default="Planets: ")
    parser.add_argument("--tokens", type=int, default=63)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(args.checkpoint, args.device)
    ids = torch.tensor([list(args.prompt.encode("utf-8"))], dtype=torch.long, device=args.device)
    out = model.generate(ids, args.tokens)
    print(bytes(out[0].tolist()).decode("utf-8", errors="replace"), end="")


if __name__ == "__main__":
    main()
