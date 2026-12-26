"""Prepare data, train a model, tune AdamW, or sample text."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import torch

from model import TransformerLM
from tokenizer import Tokenizer, train_bpe
from training import (AdamW, cross_entropy, generate, get_batch,
                       get_lr_cosine_schedule, gradient_clipping,
                       load_checkpoint, save_checkpoint)

SPECIAL = "<|endoftext|>"


def load_tokenizer(directory):
    return Tokenizer.from_files(directory / "vocab.json", directory / "merges.json", [SPECIAL])


def prepare(args):
    vocab, merges = train_bpe(args.train_text, args.vocab_size, [SPECIAL])
    tokenizer = Tokenizer(vocab, merges, [SPECIAL])
    tokenizer.save(args.output)
    dtype = np.uint16 if len(vocab) <= 65536 else np.uint32

    for name, path in [("train", args.train_text), ("validation", args.validation_text)]:
        ids = tokenizer.encode(path.read_text(encoding="utf-8"))
        np.asarray(ids, dtype=dtype).tofile(args.output / f"{name}.bin")
        print(f"{name}: {len(ids)} tokens")


@torch.no_grad()
def validation_loss(model, dataset, args):
    model.eval()
    rng = np.random.default_rng(args.seed + 1)
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(dataset, args.batch_size, args.context, args.device, rng)
        losses.append(cross_entropy(model(x), y).item())
    model.train()
    return float(np.mean(losses))


def train(args):
    if min(args.steps, args.batch_size, args.eval_every, args.eval_batches, args.context) < 1:
        raise ValueError("Training and evaluation sizes must be positive")
    if not 0 <= args.warmup < args.steps:
        raise ValueError("Require 0 <= warmup < steps")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab_size = len(load_tokenizer(args.data).vocab)
    dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    data = np.memmap(args.data / "train.bin", dtype=dtype, mode="r")
    val = np.memmap(args.data / "validation.bin", dtype=dtype, mode="r")

    config = dict(vocab_size=vocab_size, context_length=args.context, d_model=args.width,
                  num_layers=args.layers, num_heads=args.heads, d_ff=args.d_ff,
                  remove_rmsnorm=args.no_norm, use_post_norm=args.post_norm,
                  remove_rope=args.no_rope, ffn_type="silu" if args.silu else None,
                  tie_embeddings=args.tied)
    model = TransformerLM(**config).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "model.pt"
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    start = 0
    if args.resume:
        state = load_checkpoint(checkpoint, model, optimizer, return_state=True)
        start = state["iteration"]
        rng.bit_generator.state = state["rng"]
    final_val = math.inf

    with (args.output / "metrics.jsonl").open("a" if args.resume else "w") as log:
        for step in range(start + 1, args.steps + 1):
            lr = get_lr_cosine_schedule(step - 1, args.lr, args.lr * 0.1, args.warmup, args.steps)
            optimizer.param_groups[0]["lr"] = lr

            x, y = get_batch(data, args.batch_size, args.context, args.device, rng)
            optimizer.zero_grad()
            loss = cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                print(f"Run diverged at step {step}")
                return math.inf
            loss.backward()
            gradient_clipping(model.parameters(), args.clip)
            optimizer.step()

            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                final_val = validation_loss(model, val, args)
                row = dict(step=step, lr=lr, train_loss=loss.item(), val_loss=final_val,
                           tokens=step * args.batch_size * args.context,
                           perplexity=math.exp(final_val) if final_val < 700 else None)
                print(row, flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                save_checkpoint(model, optimizer, step, checkpoint, rng=rng.bit_generator.state)
    return final_val


def sweep(args):
    """Compare learning rates and weight decays with the same seed and budget."""
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for lr, wd in product(args.lrs, args.weight_decays):
        run = argparse.Namespace(**vars(args))
        run.lr, run.weight_decay = lr, wd
        run.resume = False
        run.output = args.output / f"lr_{lr:g}_wd_{wd:g}"
        val = train(run)
        results.append(dict(lr=lr, weight_decay=wd, val_loss=val if math.isfinite(val) else None))
    results.sort(key=lambda row: math.inf if row["val_loss"] is None else row["val_loss"])
    (args.output / "sweep.json").write_text(json.dumps(results, indent=2))
    print("Best finite run:", next((r for r in results if r["val_loss"] is not None), None))


def sample(args):
    config = json.loads((args.run / "config.json").read_text())
    model = TransformerLM(**config).to(args.device)
    state = torch.load(args.run / "model.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    text = generate(model, load_tokenizer(args.data), args.prompt, args.max_new_tokens,
                    args.temperature, args.top_p, generator=rng)
    print(args.prompt + text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ["train_text", "validation_text", "output"]:
        prep.add_argument(name, type=Path)
    prep.add_argument("--vocab-size", type=int, default=1000)
    prep.set_defaults(func=prepare)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, func in [("train", train), ("sweep", sweep)]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(func=func)
        cmd.add_argument("data", type=Path)
        cmd.add_argument("output", type=Path)
        # Small defaults for testing; increase for full-size training.
        for key, default in dict(context=128, width=128, layers=2, heads=4, d_ff=384,
                                 batch_size=8, steps=500, warmup=50, eval_every=50,
                                 eval_batches=4, seed=0).items():
            cmd.add_argument("--" + key.replace("_", "-"), type=int, default=default)
        for key, default in dict(lr=3e-4, weight_decay=0.1, clip=1.0).items():
            cmd.add_argument("--" + key.replace("_", "-"), type=float, default=default)
        for flag in ["resume", "no-norm", "post-norm", "no-rope", "silu", "tied"]:
            cmd.add_argument("--" + flag, action="store_true")
        cmd.add_argument("--device", default=device)
        if name == "sweep":
            cmd.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
            cmd.add_argument("--weight-decays", type=float, nargs="+", default=[0.1])

    gen = commands.add_parser("sample")
    gen.set_defaults(func=sample)
    gen.add_argument("data", type=Path)
    gen.add_argument("run", type=Path)
    gen.add_argument("prompt")
    gen.add_argument("--max-new-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--device", default=device)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
