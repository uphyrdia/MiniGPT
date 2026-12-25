"""One portable, pickle-free checkpoint format for the demo and custom models."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "demo.npz"


def save_model(model, path):
    weights = {k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}
    with Path(path).open("wb") as stream:
        np.savez(stream, config=json.dumps(asdict(model.cfg)), **weights)


def load_model(path=DEMO, device="cpu"):
    with np.load(path, allow_pickle=False) as data:
        model = GPT(GPTConfig(**json.loads(data["config"].item())))
        state = {k: torch.from_numpy(data[k]) for k in data.files if k != "config"}
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()
