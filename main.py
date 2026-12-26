import torch
import model
from model import GPT


def main():
    torch.manual_seed(42)

    model = GPT().to("cuda")
    model.eval()

    ids = torch.randint(0, model.cfg.vocab_size, (2, 16)).to("cuda")

    with torch.inference_mode():
        for n in [0, 1, 2, 8, 32]:
            output1 = model.generate(ids, n)
            output2 = model.generate_cached(ids, n)

            assert torch.equal(output1, output2), (
                f"Generation mismatch for n={n}"
            )

        print("Cached generation correctness test passed!")
        

if __name__ == "__main__":
    main()