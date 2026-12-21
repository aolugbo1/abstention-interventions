"""Forward hooks on the residual stream of HF decoder-only models (Llama, OLMo-2).

"Residual stream after layer l" means the output of decoder layer l, which is the
same quantity as TransformerLens's blocks.{l}.hook_resid_post and HF's
hidden_states[l + 1]. All hooks are context managers that remove themselves on exit,
even on error, so a crashed cell or script never leaves a model silently steered.

    with capture(model, layers=[15]) as acts:      # read
        model(**batch)
    with steer(model, layer=15, vector=v, alpha=4.0):   # add alpha * v
        model.generate(...)
    with ablate(model, direction=d):                # project d out at every layer
        model.generate(...)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The list of decoder blocks (model.model.layers for Llama and OLMo-2). PEFT-wrapped
    models are unwrapped first; LoRA lives inside the blocks, so hooks see its effect."""
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    inner = getattr(model, "model", model)
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(f"can't find decoder layers on {type(model).__name__}")


def embed_module(model: nn.Module) -> nn.Module:
    return model.get_input_embeddings()


def _hidden(output):
    """Decoder layers return a tensor in recent transformers, a tuple in older ones."""
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden(output, new: torch.Tensor):
    return (new, *output[1:]) if isinstance(output, tuple) else new


@contextmanager
def _hooks(handles: list) -> Iterator[None]:
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def capture(model: nn.Module, layers: list[int], position: int = -1) -> Iterator[dict[int, list[torch.Tensor]]]:
    """Record the residual stream after each given layer at one token position.

    Yields a dict layer -> list of (batch, d_model) float32 CPU tensors, one per forward
    pass. With left padding, position=-1 is the last prompt token for every row.
    Use only around plain forward passes (not generate), or every decoding step is recorded.
    """
    store: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    blocks = decoder_layers(model)

    def make(l):
        def hook(_mod, _inp, out):
            store[l].append(_hidden(out)[:, position, :].detach().float().cpu())
        return hook

    with _hooks([blocks[l].register_forward_hook(make(l)) for l in layers]):
        yield store


@contextmanager
def steer(model: nn.Module, layer: int, vector: torch.Tensor, alpha: float) -> Iterator[None]:
    """Add alpha * vector to the residual stream after `layer`, at every position
    (prompt and generated tokens alike). alpha = 0 is a no-op."""
    block = decoder_layers(model)[layer]
    cache: dict = {}

    def hook(_mod, _inp, out):
        h = _hidden(out)
        key = (h.device, h.dtype)
        if key not in cache:
            cache[key] = (alpha * vector).to(device=h.device, dtype=h.dtype)
        return _replace_hidden(out, h + cache[key])

    if alpha == 0:
        yield
        return
    with _hooks([block.register_forward_hook(hook)]):
        yield


@contextmanager
def ablate(
    model: nn.Module,
    direction: torch.Tensor,
    layers: list[int] | None = None,
    mean_proj: dict[int, float] | float | None = None,
    include_embeddings: bool = True,
) -> Iterator[None]:
    """Directional ablation (Arditi et al. 2024): remove the component along `direction`
    from the residual stream at every position, after each given layer (default: all)
    and after the embeddings, so no layer can write it back unnoticed.

    Zero-ablation by default: h <- h - (h.d) d. Mean-ablation: pass mean_proj (a float,
    or a dict layer -> float with key -1 for the embeddings) and h <- h - (h.d - m) d,
    which pins the projection to its mean instead of zero.
    """
    d = direction / direction.norm()
    blocks = decoder_layers(model)
    layers = list(range(len(blocks))) if layers is None else layers
    cache: dict = {}

    def m_for(l):
        if mean_proj is None:
            return 0.0
        return mean_proj if isinstance(mean_proj, (int, float)) else mean_proj.get(l, 0.0)

    def make(l):
        m = m_for(l)

        def hook(_mod, _inp, out):
            h = _hidden(out)
            key = (h.device, h.dtype)
            if key not in cache:
                cache[key] = d.to(device=h.device, dtype=h.dtype)
            dd = cache[key]
            proj = (h @ dd).unsqueeze(-1)
            return _replace_hidden(out, h - (proj - m) * dd)
        return hook

    handles = [blocks[l].register_forward_hook(make(l)) for l in layers]
    if include_embeddings:
        handles.append(embed_module(model).register_forward_hook(make(-1)))
    with _hooks(handles):
        yield
