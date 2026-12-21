"""LoRA SFT and DPO with exact control over tokens.

Prompts are built with src.generate.format_prompts, the same template used at eval time,
and completions end with the tokenizer's EOS (<|eot_id|> for Llama 3.1 Instruct). Loss
is on completion tokens only. Written directly on torch/peft rather than TRL so the
tokens trained on are exactly the tokens evaluated on (no automatic chat template, no
double BOS).

DPO (Rafailov et al. 2023): the reference model is the same base model with the LoRA
adapter disabled, so only one copy of the weights is in memory.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05, init_adapter: str | None = None):
    if init_adapter:
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def encode(tok, prompt: str, completion: str, max_length: int) -> tuple[list[int], int]:
    """Token ids for prompt + completion + EOS, and the prompt length. Truncates the completion."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return (p + c)[:max_length], len(p)


def _pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad; returns ids and attention mask."""
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def completion_logprobs(model, ids: torch.Tensor, mask: torch.Tensor, prompt_lens: list[int]) -> torch.Tensor:
    """Sum of log p(token) over each row's completion tokens."""
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    targets = ids[:, 1:]
    lp = torch.gather(F.log_softmax(logits, -1), 2, targets.unsqueeze(-1)).squeeze(-1)
    pos = torch.arange(targets.shape[1], device=ids.device).unsqueeze(0)
    keep = (pos >= torch.tensor(prompt_lens, device=ids.device).unsqueeze(1) - 1) & mask[:, 1:].bool()
    return (lp * keep).sum(-1)


def _schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _optimizer(model, lr: float):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def _log(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def train_sft(model, tok, examples: list[dict], out_dir: Path, epochs: int = 2, lr: float = 1e-4,
              batch_size: int = 8, grad_accum: int = 2, max_length: int = 384, seed: int = 0) -> None:
    """examples: dicts with 'prompt' and 'completion'. Saves the adapter to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = [encode(tok, e["prompt"], e["completion"], max_length) for e in examples]
    steps_per_epoch = math.ceil(len(enc) / (batch_size * grad_accum))
    total, opt = steps_per_epoch * epochs, _optimizer(model, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _schedule(s, total, max(1, total // 20)))
    rng, step, t0 = random.Random(seed), 0, time.time()
    model.train()
    for epoch in range(epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = [enc[i] for i in order[b:b + batch_size]]
            ids, mask = _pad([s for s, _ in batch], tok.pad_token_id)
            labels = ids.clone()
            labels[mask == 0] = -100
            for row, (_, plen) in enumerate(batch):
                labels[row, :plen] = -100
            dev = model.device if hasattr(model, "device") else next(model.parameters()).device
            loss = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=labels.to(dev)).loss
            (loss / grad_accum).backward()
            if (b // batch_size + 1) % grad_accum == 0 or b + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == total:
                    rec = {"step": step, "of": total, "epoch": epoch, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                           "elapsed_s": round(time.time() - t0)}
                    _log(out_dir / "train_log.jsonl", rec)
                    print(rec)
    model.save_pretrained(out_dir)


def train_dpo(model, tok, pairs: list[dict], out_dir: Path, epochs: int = 1, lr: float = 5e-6, beta: float = 0.1,
              batch_size: int = 4, grad_accum: int = 4, max_length: int = 384, seed: int = 0) -> None:
    """pairs: dicts with 'prompt', 'chosen', 'rejected'. `model` must be a PeftModel with a
    fresh adapter; the reference is the same model with the adapter disabled, i.e. the base
    model. (DPO starting from an SFT adapter would need the SFT model as reference; not
    supported here, by design: SFT and DPO are compared as two separate routes from base.)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = []
    for p in pairs:
        c, plen = encode(tok, p["prompt"], p["chosen"], max_length)
        r, _ = encode(tok, p["prompt"], p["rejected"], max_length)
        data.append((c, r, plen))
    dev = next(model.parameters()).device
    steps_per_epoch = math.ceil(len(data) / (batch_size * grad_accum))
    total, opt = steps_per_epoch * epochs, _optimizer(model, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _schedule(s, total, max(1, total // 10)))
    rng, step, t0 = random.Random(seed), 0, time.time()
    model.train()
    for epoch in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = [data[i] for i in order[b:b + batch_size]]
            n = len(batch)
            ids, mask = _pad([c for c, _, _ in batch] + [r for _, r, _ in batch], tok.pad_token_id)
            ids, mask = ids.to(dev), mask.to(dev)
            plens = [pl for _, _, pl in batch] * 2
            with torch.no_grad(), model.disable_adapter():
                ref = completion_logprobs(model, ids, mask, plens)
            pol = completion_logprobs(model, ids, mask, plens)
            margin = beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
            loss = -F.logsigmoid(margin).mean()
            (loss / grad_accum).backward()
            if (b // batch_size + 1) % grad_accum == 0 or b + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 5 == 0 or step == total:
                    rec = {"step": step, "of": total, "loss": loss.item(), "reward_acc": float((margin > 0).float().mean()),
                           "margin": float(margin.mean()), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
                    _log(out_dir / "train_log.jsonl", rec)
                    print(rec)
    model.save_pretrained(out_dir)
