import argparse
from pathlib import Path
import random
import sys

import torch

from train import DEFAULT_TEMPERATURE, Transformer, decode, device, encode, generate, max_iters, output_dir


# Green input lines in Figure 4(a–c) of the submitted report.
REPORT_PREFIXES = (
    "There is no truth at all",
    "The prince your son, with mere conceit and fear",
    "Apollo's angry; and the heavens",
)


def load_model(checkpoint, target_device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state.get("model", state)
    model = Transformer(width=weights["emb.weight"].shape[1])
    model.load_state_dict(weights)
    return model.to(target_device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="Reproduce the three report prompts")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default=device)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--checkpoint", type=Path, default=output_dir / f"model_{max_iters}.pth")
    args = parser.parse_args()
    random.seed(args.seed)
    model = load_model(args.checkpoint, args.device)
    if args.report:
        samples = []
        for index, prefix in enumerate(REPORT_PREFIXES, start=1):
            codes = model.generate(encode(prefix), max_new_tokens=200, temperature=args.temperature)
            continuation = decode(codes[len(prefix):])
            samples.append(f"[{index}] {prefix}\n{continuation}")
        report = "\n\n".join(samples) + "\n"
        if args.checkpoint == output_dir / f"model_{max_iters}.pth" and args.temperature == 1.0:
            path = output_dir / f"samples_{max_iters}.txt"
        else:
            path = args.checkpoint.with_name(f"samples_{args.checkpoint.stem}_t{args.temperature:g}.txt")
        path.write_text(report, encoding="utf-8")
        print(report, end="")
    else:
        for line in sys.stdin:
            prefix = line.rstrip("\n")
            if not prefix:
                break
            generate(model, prefix, args.temperature)
