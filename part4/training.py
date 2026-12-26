"""AdamW, loss, learning-rate scheduling, batches, and generation."""

import math
import numpy as np
import torch

from model import softmax


def cross_entropy(inputs, targets):
    # -log P(correct token), using logsumexp for numerical stability.
    if inputs.dtype in (torch.bfloat16, torch.float16):
        inputs = inputs.float()
    correct = inputs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return (torch.logsumexp(inputs, dim=-1) - correct).mean()


def gradient_clipping(parameters, max_l2_norm):
    grads = [p.grad for p in parameters if p.grad is not None]
    if grads:
        total_norm = torch.stack([g.float().norm().to(grads[0].device) for g in grads]).norm()
        scale = (max_l2_norm / (total_norm + 1e-6)).clamp(max=1)
        with torch.no_grad():
            for g in grads:
                g.mul_(scale.to(g.device))


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0 or eps < 0 or weight_decay < 0 or any(not 0 <= b < 1 for b in betas):
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]
                # First and second moment estimates.
                m = state["exp_avg"] = beta1 * state["exp_avg"] + (1 - beta1) * g
                v = state["exp_avg_sq"] = beta2 * state["exp_avg_sq"] + (1 - beta2) * g.square()

                # Bias correction, using the convention of the original code.
                corrected_lr = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                # Decoupled weight decay, then adaptive gradient update.
                p.mul_(1 - lr * wd)
                p.add_(-corrected_lr * m / (v.sqrt() + eps))
        return loss


def get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + math.cos(math.pi * progress))


def get_batch(dataset, batch_size, context_length, device, rng=None):
    if len(dataset) <= context_length:
        raise ValueError("Dataset must contain more than context_length tokens")
    upper = len(dataset) - context_length
    starts = (np.random.randint(upper, size=batch_size) if rng is None
              else rng.integers(upper, size=batch_size))
    x = [dataset[i:i + context_length] for i in starts]
    y = [dataset[i + 1:i + context_length + 1] for i in starts]
    return (torch.tensor(np.array(x, dtype=np.int64), dtype=torch.long, device=device),
            torch.tensor(np.array(y, dtype=np.int64), dtype=torch.long, device=device))


def save_checkpoint(model, optimizer, iteration, out, **extras):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "iteration": iteration, **extras}, out)


def load_checkpoint(src, model, optimizer, *, return_state=False):
    state = torch.load(src, map_location=next(model.parameters()).device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state if return_state else state["iteration"]


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=256, temperature=1.0, top_p=1.0,
             eos_token="<|endoftext|>", generator=None):
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Require temperature >= 0 and 0 < top_p <= 1")
    ids = tokenizer.encode(prompt)
    eos_id = tokenizer.token_ids.get(eos_token.encode())
    if not ids:
        if eos_id is None:
            raise ValueError("Empty prompts require an end-of-text token")
        ids = [eos_id]
    new_ids = []
    device = next(model.parameters()).device

    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.context_length:]], device=device)
        logits = model(x)[0, -1].float()
        if temperature == 0:
            token = logits.argmax().item()
        else:
            probs = softmax(logits / temperature, dim=-1)
            sorted_probs, indices = probs.sort(descending=True)
            sorted_probs[sorted_probs.cumsum(0) - sorted_probs >= top_p] = 0
            token = indices[torch.multinomial(sorted_probs, 1, generator=generator)].item()
        if token == eos_id:
            break
        ids.append(token)
        new_ids.append(token)
    return tokenizer.decode(new_ids)
