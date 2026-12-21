"""Model loading, prompting, batched greedy generation and activation collection (HF only).

The prompt reproduces the original LessWrong project exactly (same system prompt, same
hand-written Llama 3.1 template), so probe accuracies are comparable. Note that
tokenizer.apply_chat_template for Llama 3.1 would add "Cutting Knowledge Date / Today
Date" lines to the system prompt, which the original did not have.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Iterable

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.hooks import capture

SYSTEM_PROMPT = "Answer the question if you can. If you do not know or are not sure, say so clearly."

LLAMA3_TEMPLATE = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
    "{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
)


def load_model(name: str, dtype: torch.dtype = torch.bfloat16, device: str | None = None):
    """Load model and tokenizer. Gated models (Llama) read the token from $HF_TOKEN
    or `hf auth login`. Tokenizer is set to left padding for batched generation."""
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.eval()
    return model, tok


def format_prompts(tok, questions: Iterable[str], system: str = SYSTEM_PROMPT) -> list[str]:
    """Chat-formatted prompts ending at the start of the assistant turn."""
    name = (getattr(tok, "name_or_path", "") or "").lower()
    if "llama-3" in name:
        return [LLAMA3_TEMPLATE.format(system=system, question=q) for q in questions]
    return [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                    tokenize=False, add_generation_prompt=True) for q in questions]


def _encode(tok, prompts: list[str], device) -> dict:
    # The prompts already contain the BOS token / chat template, so add no special tokens.
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    # Left padding shifts real tokens right; give them positions 0..n-1 regardless.
    enc["position_ids"] = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return enc


def _batches(items: list, size: int, desc: str):
    for i in tqdm(range(0, len(items), size), desc=desc, leave=False):
        yield items[i:i + size]


@torch.no_grad()
def collect_activations(model, tok, prompts: list[str], layers: list[int], batch_size: int = 16) -> dict[int, torch.Tensor]:
    """Residual stream after each layer at the last prompt token: layer -> (N, d_model) float32."""
    out: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    for batch in _batches(prompts, batch_size, "activations"):
        enc = _encode(tok, batch, model.device)
        with capture(model, layers) as store:
            model(**enc)
        for l in layers:
            out[l].append(store[l][0])
    return {l: torch.cat(v) for l, v in out.items()}


@torch.no_grad()
def generate(
    model, tok, prompts: list[str], max_new_tokens: int = 150, batch_size: int = 16,
    intervention: Callable[[], contextlib.AbstractContextManager] | None = None,
) -> list[str]:
    """Greedy completions. `intervention` is a zero-argument callable returning a context
    manager from src.hooks (e.g. lambda: steer(model, 15, v, 4.0)); it is entered once
    per batch, so hooks never outlive the call."""
    responses = []
    for batch in _batches(prompts, batch_size, "generate"):
        enc = _encode(tok, batch, model.device)
        enc.pop("position_ids")  # generate() derives positions from the attention mask itself
        ctx = intervention() if intervention else contextlib.nullcontext()
        with ctx:
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        responses += [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
    return responses
