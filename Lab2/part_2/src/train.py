#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as func
from typing import List


batch_size = 16
block_size = 256
max_iters = 10000
eval_interval = 200
learning_rate = 1e-4
device = "cpu" if not torch.cuda.is_available() else "cuda"
eval_iters = 200
n_embd = 64
n_heads = 8
n_layers = 6
DEFAULT_TEMPERATURE = 0.8


class CharTokenizer:
    """
    a very simple char-based tokenizer. the tokenizer turns a string into a list of integers.
    """

    def __init__(self, corpus: List[str]):
        self.corpus = corpus
        self.n_vocab = len(corpus)
        self.encode_dict = dict()
        self.decode_dict = dict()
        index = 0
        for word in corpus:
            self.encode_dict[word] = index
            self.decode_dict[index] = word
            index += 1
        # End of your code

    def encode(self, string: str):
        return list(map(lambda x: self.encode_dict[x], string))
        # End of your code

    def decode(self, codes: List[int]):
        return ''.join(list(map(lambda x: self.decode_dict[x], codes)))
        # End of your code


class Head(nn.Module):
    """Causal attention with independent heads evaluated in parallel."""

    def __init__(self, head_size, head_count=1, width=n_embd):
        super().__init__()
        self.head_size = head_size
        self.head_count = head_count
        self.Key = nn.Linear(width, head_count * head_size, bias=False)
        self.Query = nn.Linear(width, head_count * head_size, bias=False)
        self.Value = nn.Linear(width, head_count * head_size, bias=False)
        self.register_buffer("tril", torch.ones(block_size, block_size, dtype=torch.bool).tril(),
                             persistent=False)

    def forward(self, inputs, mask=None):
        batch, time, _ = inputs.shape
        shape = (batch, time, self.head_count, self.head_size)
        q = self.Query(inputs).view(shape).transpose(1, 2)
        k = self.Key(inputs).view(shape).transpose(1, 2)
        v = self.Value(inputs).view(shape).transpose(1, 2)
        # The caller marks blocked keys with True. SDPA marks allowed keys with True.
        allowed = None
        if mask is not None:
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            allowed = self.tril[:time, :time] & ~mask
        heads = func.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                                  is_causal=mask is None)
        # Join all heads at each time step before projecting back to the residual.
        return heads.transpose(1, 2).reshape(batch, time, self.head_count * self.head_size)


class MultiHeadAttention(nn.Module):
    def __init__(self, head_size, width=n_embd):
        super().__init__()
        self.head_size = head_size
        self.heads = Head(head_size, head_count=n_heads, width=width)
        self.linear = nn.Linear(n_heads * head_size, width)
        self.layer_norm = nn.LayerNorm(width)
        # End of your code

    def forward(self, inputs, mask=None):
        residual = inputs
        attentions = self.heads(inputs, mask)
        attentions = self.linear(attentions)
        out = self.layer_norm(residual + attentions)
        return out


class FeedForward(nn.Module):
    def __init__(self, width=n_embd):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=width, out_channels=256, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=256, out_channels=width, kernel_size=1)
        self.layer_norm = nn.LayerNorm(width)
        # End of your code

    def forward(self, inputs):
        residual = inputs
        output = nn.ReLU()(self.conv1(inputs.transpose(1, 2)))
        output = self.conv2(output).transpose(1, 2)
        out = self.layer_norm(output + residual)
        return out


class Block(nn.Module):
    def __init__(self, width=n_embd):
        super().__init__()
        self.self_attention = MultiHeadAttention(width // n_heads, width)
        self.feed_forward = FeedForward(width)
        # End of your code

    def forward(self, inputs, mask=None):
        attention = self.self_attention(inputs, mask)
        inputs = self.feed_forward(attention)
        # End of your code
        return inputs


class Transformer(nn.Module):
    def __init__(self, width=n_embd):
        super().__init__()
        if width <= 0 or width % n_heads:
            raise ValueError("Width must be a positive multiple of the head count")
        self.width = width

        def get_encoding_table(n_position):
            def cal_angle(position, hid_idx):
                return position / np.power(10000, 2 * (hid_idx // 2) / width)

            def get_angle_vec(position):
                return [cal_angle(position, hid_j) for hid_j in range(width)]

            sinusoid_table = np.array([get_angle_vec(pos_i) for pos_i in range(n_position)])
            # dim 2i
            sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
            # dim 2i+1
            sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
            return torch.FloatTensor(sinusoid_table)

        self.emb = nn.Embedding(n_vocab, width)
        self.register_buffer("pos_emb", get_encoding_table(block_size + 1), persistent=False)
        self.layers = nn.ModuleList([Block(width) for _ in range(n_layers)])
        self.linear = nn.Linear(width, n_vocab, bias=False)
        # End of your code

    def forward(self, inputs, labels=None, mask=None):
        """
        inputs: tensor(batch_size, context)
        """
        # embedding:(batch, context, embedding)
        context = inputs.shape[1]
        attention = self.emb(inputs) + self.pos_emb[:context]
        for layer in self.layers:
            attention = layer(attention, mask)
        logits = self.linear(attention)
        # End of your code

        # compute the loss
        if labels is None:
            loss = None
        else:
            batch, time, channel = logits.shape
            logits = logits.view(batch * time, channel)
            labels = labels.reshape(batch * time)
            loss = func.cross_entropy(logits, labels)
        return logits, loss

    @torch.inference_mode()
    def sample_continuations(self, prefix, max_new_tokens, temperature, rngs):
        if not prefix:
            raise ValueError("Generation requires a nonempty prefix")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        self.eval()
        tokens = torch.tensor(prefix[-block_size:], device=self.emb.weight.device).expand(len(rngs), -1)
        continuations = [[] for _ in rngs]
        for _ in range(max_new_tokens):
            logits = self(tokens)[0][:, -1]
            probabilities = (logits / temperature).softmax(-1).tolist()
            next_ids = [rng.choices(range(n_vocab), weights=p, k=1)[0]
                        for rng, p in zip(rngs, probabilities)]
            for continuation, token in zip(continuations, next_ids):
                continuation.append(token)
            tokens = torch.cat((tokens, tokens.new_tensor(next_ids)[:, None]), dim=1)[:, -block_size:]
        return continuations

    def generate(self, inputs, max_new_tokens, temperature=DEFAULT_TEMPERATURE):
        inputs.extend(self.sample_continuations(inputs, max_new_tokens, temperature, [random])[0])
        return inputs


def get_batch(split, generator=None):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    window = data.unfold(0, block_size + 1, 1)[ix].to(device)
    return window[:, :-1], window[:, 1:]


@torch.no_grad()
def estimate_loss(model, generator=None):
    out = {}
    was_training = model.training
    model.eval()
    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split, generator)
            _, loss = model(x, y)
            losses.append(loss)
        out[split] = torch.stack(losses).mean().item()
    model.train(was_training)
    return out


def generate(model, prefix, temperature=DEFAULT_TEMPERATURE):
    context = encode(prefix)
    print(decode(model.generate(context, max_new_tokens=200, temperature=temperature)))


def train(model, *, steps=max_iters, destination=None, checkpoints=(), generator=None,
          seed=2023, resume=None):
    destination = output_dir if destination is None else Path(destination)
    if steps < 1 or any(not 0 < step <= steps for step in checkpoints):
        raise ValueError("Checkpoints must lie within the requested training run")
    if generator is None:
        generator = torch.Generator().set_state(torch.get_rng_state())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    config = dict(width=model.width, batch_size=batch_size, block_size=block_size, heads=n_heads,
                  layers=n_layers, learning_rate=learning_rate, eval_interval=eval_interval,
                  eval_iters=eval_iters, seed=seed, vocabulary=chars)
    history = []
    start_step = 0
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["step"] > steps:
            raise ValueError("Checkpoint configuration or step is incompatible with this run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["batch_rng"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        if saved["cuda_rng"] is not None and model.emb.weight.is_cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"], model.emb.weight.device)
        history, start_step = saved["history"], saved["step"]
    destination.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with (destination / f"loss_{steps}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iter", "train loss", "val loss"])
        writer.writerows(history)
        for it in range(start_step, steps + 1):
            if (it % eval_interval == 0 or it == steps) and (not history or history[-1][0] != it):
                # Off-cycle final evaluations must not shift batches after a resume.
                eval_rng = generator if it % eval_interval == 0 else generator.clone_state()
                losses = estimate_loss(model, eval_rng)
                row = [it, losses["train"], losses["val"]]
                history.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"step {it:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}"
                      f"  elapsed {perf_counter() - started:.1f}s", flush=True)
            if it in checkpoints and (resume is None or it != start_step):
                checkpoint = destination / f"step_{it}.pt"
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(dict(step=it, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                config=config, history=history, batch_rng=generator.get_state(),
                                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                                cuda_rng=torch.cuda.get_rng_state(model.emb.weight.device)
                                if model.emb.weight.is_cuda else None), temporary)
                temporary.replace(checkpoint)
            if it == steps:
                break
            inputs, labels = get_batch("train", generator)
            _, loss = model(inputs, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    if steps not in checkpoints:
        torch.save(model.state_dict(), destination / f"model_{steps}.pth")

# read the dataset
part_dir = Path(__file__).resolve().parents[1]
output_dir = part_dir / "output"
with (part_dir / "data" / "input.txt").open(encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))

# initialize the vocabulary
tokenizer = CharTokenizer(chars)
encode = tokenizer.encode
decode = tokenizer.decode
n_vocab = tokenizer.n_vocab

# separate the dataset into train and validation
train_data = torch.tensor(encode(text[: -len(text) // 10]), dtype=torch.long)
val_data = torch.tensor(encode(text[-len(text) // 10:]), dtype=torch.long)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=device)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--width", type=int, default=n_embd)
    parser.add_argument("--steps", type=int, default=max_iters)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--checkpoint-at", nargs="+", type=int, default=[])
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    device = args.device
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    # Match the original 64-wide run's minibatch stream at every model width.
    transformer = Transformer()
    generator = torch.Generator().set_state(torch.get_rng_state())
    if args.width != n_embd:
        torch.manual_seed(args.seed)
        transformer = Transformer(args.width)
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    transformer = transformer.to(device)
    print(f"torch={torch.__version__} device={device} seed={args.seed} "
          f"parameters={sum(p.numel() for p in transformer.parameters())}", flush=True)
    train(transformer, steps=args.steps, destination=args.output_dir, checkpoints=args.checkpoint_at,
          generator=generator, seed=args.seed, resume=args.resume)
    generate(transformer, "What studied torments, tyrant, hast")
