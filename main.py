import torch
import model
from model import GPT
from model import GPTConfig


def main():
    with torch.inference_mode():
        for n_kv_heads in [1, 2, 4]:
            cfg = GPTConfig(n_kv_heads=n_kv_heads)
            model = GPT(cfg).to("cuda")
            model.eval()
            B, T = 2, 16
            ids = torch.randint(0, cfg.vocab_size, (B, T)).to("cuda")

            full_logits, _ = model(ids)

            for chunks in [[1] * 16, [6, 4, 6], [15, 1]]:
                k, v = model.allocate_kv_cache(B, T)

                # Detect accidental reads of unwritten positions.
                k.fill_(float("nan"))
                v.fill_(float("nan"))

                t = 0
                outputs = []

                for length in chunks:
                    logits, t = model(
                        ids[:, t:t + length], t, k, v
                    )
                    outputs.append(logits)

                assert t == T

                cached_logits = torch.cat(outputs, dim=1)

                torch.testing.assert_close(
                    full_logits,
                    cached_logits,
                    atol=1e-5,
                    rtol=1e-4,
                )

            for n in [0, 1, 2, 8, 32]:
                assert torch.equal(
                    model.generate(ids, n),
                    model.generate_cached(ids, n),
                )

            print(f"Passed: n_kv_heads={n_kv_heads}")

if __name__ == "__main__":
    main()