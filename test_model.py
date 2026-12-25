"""Run with python -m unittest -v from this directory."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from checkpoint import ROOT, load_model, save_model
from check_numpy import load_demo, reference
from model import GPT, GPTConfig
from train import examples, text_batch


def setUpModule():
    torch.set_num_threads(1)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = GPT(GPTConfig(d_model=32, n_heads=4, n_layers=2,
                                   d_ff=64, max_seq_len=16)).eval()
        self.x = torch.randint(0, 256, (2, 9))

    def test_default_model(self):
        self.assertEqual(GPT()(self.x).shape, (2, 9, 256))

    def test_future_tokens_cannot_change_earlier_logits(self):
        full = self.model(self.x)
        for n in (1, 3, 8):
            torch.testing.assert_close(full[:, :n], self.model(self.x[:, :n]))

    def test_generation_and_context_limit(self):
        ids = self.model.generate(self.x, 7).clone()
        self.assertEqual(ids.shape, (2, 16))
        torch.testing.assert_close(ids[:, :9], self.x)
        for n in range(9, 16):
            expected = self.model(ids[:, :n])[:, -1].argmax(-1)
            torch.testing.assert_close(expected, ids[:, n])
        with self.assertRaises(ValueError):
            self.model.generate(self.x, 8)
        with self.assertRaises(ValueError):
            self.model(self.x[:, :0])
        with self.assertRaises(ValueError):
            GPTConfig(n_heads=3)

    def test_training_pairs(self):
        x, y = examples()
        for i, line in enumerate((ROOT / "examples.txt").read_bytes().splitlines(keepends=True)):
            self.assertEqual(x[i, :len(line)-1].tolist(), list(line[:-1]))
            self.assertEqual(y[i, y[i] != -100].tolist(), list(line[1:]))
        a, b = text_batch(torch.arange(20, dtype=torch.uint8), 4, 7)
        torch.testing.assert_close(a + 1, b)

    def test_backward_and_checkpoint(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.model.train()
        before = self.model(self.x)
        loss = F.cross_entropy(before[:, :-1].reshape(-1, 256), self.x[:, 1:].reshape(-1))
        loss.backward()
        for p in self.model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())
        opt.step()
        after = self.model.eval()(self.x)
        self.assertFalse(torch.equal(before, after))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.npz"
            save_model(self.model, path)
            torch.testing.assert_close(load_model(path)(self.x), after)

    def test_demo_matches_numpy_logits(self):
        prompt = list(b"Planets: Mercury, Venus")
        expected = torch.tensor(reference(prompt, *load_demo()), dtype=torch.float32)
        actual = load_model()(torch.tensor([prompt]))[0]
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-5)

    def test_greedy_completions(self):
        model = load_model()
        for line in (ROOT / "examples.txt").read_bytes().splitlines(keepends=True):
            n = line.index(b":") + 2
            ids = torch.tensor([list(line[:n])])
            self.assertEqual(bytes(model.generate(ids, len(line) - n)[0].tolist()), line)


if __name__ == "__main__":
    unittest.main()
