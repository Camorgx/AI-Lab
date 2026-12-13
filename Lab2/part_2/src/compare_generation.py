"""Evaluate checkpoints on paired validation windows and paired Shakespeare continuations."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import re

import torch

import train
from predict import REPORT_PREFIXES, load_model


RESULTS = train.output_dir / "improvement"
EVALUATIONS = RESULTS / "evaluations"
SEEDS = (2023, 2024, 2025, 2026)
VALIDATION_SEED = 20261209
VALIDATION_PREFIXES = (
    "And threw the sops all in the sexton's face;",
    "As shall with either part's agreement stand?",
    "To what tune pleased his ear; that now he was",
)
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


@torch.inference_mode()
def fixed_validation_loss(model):
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    windows = train.val_data.unfold(0, train.block_size + 1, 1)
    losses = []
    for _ in range(train.eval_iters):
        starts = torch.randint(len(windows), (train.batch_size,), generator=generator)
        batch = windows[starts]
        losses.append(model(batch[:, :-1], batch[:, 1:])[1])
    return torch.stack(losses).mean().item()


def evaluate(checkpoint, temperatures):
    model = load_model(checkpoint, "cpu")
    loss = fixed_validation_loss(model)
    step = int(checkpoint.stem.split("_")[-1])
    series = "previous_cpu" if checkpoint.resolve().parent == train.output_dir else f"width{model.width}"
    train_text = train.text[:len(train.train_data)]
    val_text = train.text[len(train.train_data):]
    assert all(p in val_text and p not in train_text for p in VALIDATION_PREFIXES)
    vocabulary = set(WORD.findall(train_text.lower()))
    EVALUATIONS.mkdir(parents=True, exist_ok=True)
    for temperature in temperatures:
        samples = []
        seen_words = total_words = repeated_grams = total_grams = 0
        for index, prefix in enumerate((*REPORT_PREFIXES, *VALIDATION_PREFIXES)):
            held_out = index >= len(REPORT_PREFIXES)
            rngs = [random.Random(seed) for seed in SEEDS]
            # Keep 400 characters for the blind reading. All automatic counts use 200.
            outputs = model.sample_continuations(train.encode(prefix), 400 if held_out else 200,
                                                 temperature, rngs)
            for seed, codes in zip(SEEDS, outputs):
                continuation = train.decode(codes)
                excerpt = continuation[:200]
                combined = prefix + excerpt
                words = [m.group().lower() for m in WORD.finditer(combined)
                         if m.start() >= len(prefix) and m.end() < len(combined)]
                grams = [excerpt[i:i + 4] for i in range(len(excerpt) - 3)]
                seen_words += sum(word in vocabulary for word in words)
                total_words += len(words)
                repeated_grams += len(grams) - len(set(grams))
                total_grams += len(grams)
                samples.append(dict(prefix=prefix, held_out=held_out, seed=seed,
                                    continuation=continuation))
        summary = dict(series=series, width=model.width, step=step, temperature=temperature,
                       validation_loss=loss, perplexity=math.exp(loss),
                       seen_words=seen_words, total_words=total_words,
                       seen_word_fraction=seen_words / total_words,
                       repeated_4grams=repeated_grams, total_4grams=total_grams,
                       repeated_4gram_fraction=repeated_grams / total_grams)
        path = EVALUATIONS / f"{series}_{step}_t{temperature:g}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(summary=summary, validation_seed=VALIDATION_SEED,
                                             samples=samples), ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)
        print(f"{series} {step} T={temperature:g}  fixed val {loss:.5f}  "
              f"seen words {seen_words}/{total_words}  repeated 4-grams {repeated_grams}/{total_grams}",
              flush=True)


def prepare_blind_reading():
    records = [json.loads(p.read_text()) for p in sorted(EVALUATIONS.glob("*.json"))]
    if not records:
        raise ValueError("Evaluate the candidate checkpoints before preparing the blind reading")
    summaries = [r["summary"] for r in records]
    with (RESULTS / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    candidates = {(r["summary"]["width"], r["summary"]["step"]): r["samples"] for r in records
                  if r["summary"]["series"] != "previous_cpu" and r["summary"]["temperature"] == 0.8}
    key_file = RESULTS / "blind_key.csv"
    key = []
    if key_file.exists():
        with key_file.open() as f:
            key = list(csv.DictReader(f))
        previous = {(int(r["width"]), int(r["step"])) for r in key}
        if previous != set(candidates):
            raise ValueError("Existing blind key and candidate set differ")
    else:
        shuffler = random.SystemRandom()
        for pi in range(len(VALIDATION_PREFIXES)):
            for si, seed in enumerate(SEEDS[:2]):
                pairs = list(candidates)
                shuffler.shuffle(pairs)
                group = pi * 2 + si + 1
                for k, (width, step) in enumerate(pairs):
                    key.append(dict(item=f"{group}{chr(65 + k)}", prompt_index=pi, seed=seed,
                                    width=width, step=step))
        with key_file.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=key[0].keys())
            writer.writeheader()
            writer.writerows(key)
    with (RESULTS / "blind_samples.txt").open("w") as f:
        f.write("每组使用同一个验证集开头、采样种子和温度，每项续写 400 个字符。\n"
                "句子可读性和上下句承接各按 0、1、2 分表示很少、局部、多数达到。\n"
                "角色换人后的话题承接同样计分，缺少可辨认的换人记为 NA。"
                "末尾因固定长度截断的词不计入评分。\n")
        for entry in key:
            prefix = VALIDATION_PREFIXES[int(entry["prompt_index"])]
            samples = candidates[int(entry["width"]), int(entry["step"])]
            result = next(s for s in samples if s["seed"] == int(entry["seed"]) and s["prefix"] == prefix)
            f.write(f"\n===== {entry['item']} =====\n开头  {prefix}\n续写\n{result['continuation']}\n")
    print(f"Prepared {len(key)} blinded items. The identity key is stored separately.")


def summarize_ratings():
    with (RESULTS / "blind_ratings.csv").open() as f:
        ratings = list(csv.DictReader(f))
    with (RESULTS / "blind_key.csv").open() as f:
        key = {r["item"]: r for r in csv.DictReader(f)}
    if len(ratings) != len(key) or {r["item"] for r in ratings} != key.keys():
        raise ValueError("Every blinded continuation must have exactly one rating")
    groups = {}
    for row in ratings:
        identity = key[row["item"]]
        values = groups.setdefault((int(identity["width"]), int(identity["step"])),
                                   {"sentence": [], "connection": [], "speaker": []})
        for name, scores in values.items():
            if name == "speaker" and row[name] == "NA":
                continue
            value = int(row[name])
            if value not in (0, 1, 2):
                raise ValueError(f"Invalid rating for {row['item']}")
            scores.append(value)
    with (RESULTS / "blind_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["width", "step", "items", "sentence_mean", "connection_mean",
                         "speaker_mean", "speaker_items"])
        for (width, step), values in sorted(groups.items()):
            means = [sum(scores) / len(scores) if scores else "" for scores in values.values()]
            writer.writerow([width, step, len(values["sentence"]), *means, len(values["speaker"])])


def plot_losses():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    with (RESULTS / "metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for width, color in ((64, "#176d72"), (128, "#a24718")):
        series = f"width{width}"
        points = sorted((r for r in metrics if r["series"] == series and float(r["temperature"]) == 0.8),
                        key=lambda r: int(r["step"]))
        if not points:
            continue
        with (RESULTS / series / "loss_20000.csv").open() as f:
            curve = list(csv.DictReader(f))
        ax.plot([int(r["iter"]) for r in curve], [float(r["val loss"]) for r in curve],
                color=color, linewidth=1.8, label=f"Model width {width}")
        ax.scatter([int(r["step"]) for r in points], [float(r["validation_loss"]) for r in points],
                   color=color, edgecolor="white", linewidth=0.6, zorder=3)
    ax.scatter([], [], color="#4c5155", s=24, label="Checkpoints on fixed validation windows")
    ax.set(title="Shakespeare validation loss", xlabel="Optimizer steps",
           ylabel="Cross-entropy (nats per character)", xlim=(-200, 20400))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False)
    fig.savefig(RESULTS / "validation_comparison.png", dpi=180)
    plt.close(fig)


def export_examples(width, step):
    record = json.loads((EVALUATIONS / f"width{width}_{step}_t0.8.json").read_text())
    with (RESULTS / f"report_samples_width{width}_{step}.txt").open("w") as f:
        for sample in record["samples"]:
            if not sample["held_out"] and sample["seed"] == SEEDS[0]:
                f.write(f"开头  {sample['prefix']}\n续写\n{sample['continuation']}\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("checkpoints", nargs="+", type=Path)
    score.add_argument("--temperature", type=float, nargs="+", default=[train.DEFAULT_TEMPERATURE])
    commands.add_parser("blind")
    commands.add_parser("summarize")
    examples = commands.add_parser("examples")
    examples.add_argument("--width", type=int, required=True)
    examples.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    if args.action == "evaluate":
        for checkpoint in args.checkpoints:
            evaluate(checkpoint, args.temperature)
    elif args.action == "blind":
        prepare_blind_reading()
    elif args.action == "summarize":
        summarize_ratings()
        plot_losses()
    else:
        export_examples(args.width, args.step)
