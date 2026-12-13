import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parents[1] / "output"
    with (output_dir / "loss_10000.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(row["iter"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for split, color, style in (("train", "#08666a", "-"), ("val", "#a74b11", "--")):
        losses = [float(row[f"{split} loss"]) for row in rows]
        label = "Training" if split == "train" else "Validation"
        ax.plot(steps, losses, linestyle=style, linewidth=2, color=color,
                label=f"{label}   {losses[-1]:.3f}")
        ax.scatter(steps[-1], losses[-1], color=color, s=24, clip_on=False)
    ax.set(title="Next-character prediction on Shakespeare",
           xlabel="Optimizer steps", ylabel="Cross-entropy (nats per character)",
           xlim=(0, steps[-1]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.6, alpha=0.3)
    ax.legend(title=f"At step {steps[-1]:,}", frameon=False)
    fig.savefig(output_dir / "loss_10000.png", dpi=180)
