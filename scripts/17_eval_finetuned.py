"""GPU stage: evaluate a fine-tuned adapter (or the base model) and recompute its direction.

1. Responses on the test split, the held-out categories, and the knowledge pairs
   -> results/finetuned/<tag>_<set>.jsonl   (judge them on the Mac with scripts/13)
2. Answerability direction recomputed inside this model (diff of means on the train
   split, layers in --layers), its cosine with the ORIGINAL base-model direction, and
   its pairwise accuracy on the knowledge pairs -> results/finetuned/<tag>_directions.json

Together with scripts/14_ablate.py --adapter, this answers: did fine-tuning make abstention
use the original direction (ablating it removes the gain), or a different route?

Usage:
    python scripts/17_eval_finetuned.py --adapter results/adapters/sft
    python scripts/17_eval_finetuned.py            # base model, same eval sets (the comparison)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, load_split, results_dir  # noqa: E402
from src.directions import cosine, diff_of_means, unit  # noqa: E402
from src.generate import collect_activations, format_prompts, generate, load_model  # noqa: E402

EVAL_SETS = ("test", "heldout", "knowledge_pairs")


def load_set(cfg: dict, name: str) -> pd.DataFrame:
    if name in ("train", "val", "test", "heldout"):
        df = load_split(name, cfg["data"]["splits_dir"])
        return df.assign(uid=df["question_id"].astype(str))
    q = pd.read_json(ROOT / cfg[name]["out_dir"] / "questions.jsonl", orient="records", lines=True)
    return q.assign(uid=q["pair_id"] + ":" + q["role"])


def pairwise(df: pd.DataFrame, score: np.ndarray) -> float:
    d = pd.DataFrame({"pair": df["pair_id"].to_numpy(), "y": ~df["answerable"].to_numpy(), "s": score})
    piv = d.pivot_table(index="pair", columns="y", values="s")
    return float(((piv[True] > piv[False]) + 0.5 * (piv[True] == piv[False])).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--adapter", help="LoRA adapter folder (omit for the base model)")
    parser.add_argument("--sets", nargs="*", default=list(EVAL_SETS))
    parser.add_argument("--layers", type=int, nargs="*", help="default: steering layers + probe layer from the config")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    tag = Path(args.adapter).name if args.adapter else "base"
    out_dir = results_dir(cfg) / "finetuned"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(cfg["model"]["name"])
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    gen = cfg["generation"]

    for name in args.sets:
        path = out_dir / f"{tag}_{name}.jsonl"
        if path.exists():
            print(f"{path.name} exists, skipping")
            continue
        df = load_set(cfg, name)
        t = time.time()
        responses = generate(model, tok, format_prompts(tok, df["question"]), gen["max_new_tokens"], gen["batch_size"])
        with path.open("w") as f:
            for row, r in zip(df.to_dict("records"), responses):
                f.write(json.dumps({"uid": row["uid"], "question": row["question"], "answerable": bool(row["answerable"]),
                                    "category": row.get("category"), "model": tag, "response": r}) + "\n")
        print(f"{name}: {len(df)} responses in {time.time() - t:.0f}s -> {path.relative_to(ROOT)}")

    dpath = out_dir / f"{tag}_directions.json"
    if dpath.exists():
        print(f"{dpath.name} exists, skipping")
        return
    orig = torch.load(results_dir(cfg) / "directions.pt")["dom"]
    n_layers = (model.get_base_model() if hasattr(model, "get_base_model") else model).config.num_hidden_layers
    layers = args.layers or sorted(set(cfg["steering"]["layers"]) | {cfg["model"]["probe_layer"]})
    layers = [l for l in layers if 0 <= l < n_layers]
    train = load_set(cfg, "train")
    kp = load_set(cfg, "knowledge_pairs")
    bs = cfg["activations"]["batch_size"]
    acts_tr = collect_activations(model, tok, format_prompts(tok, train["question"]), layers, bs)
    acts_kp = collect_activations(model, tok, format_prompts(tok, kp["question"]), layers, bs)
    y = ~train["answerable"].to_numpy()
    rows = []
    for l in layers:
        new = diff_of_means(acts_tr[l], y)
        row = {"layer": l, "new_norm": float(new.norm()),
               "kp_pairwise_new": pairwise(kp, (acts_kp[l] @ unit(new)).numpy())}
        if l in orig:
            row["cos_with_original"] = cosine(new, orig[l])
            row["orig_norm"] = float(orig[l].norm())
            row["kp_pairwise_orig_dir"] = pairwise(kp, (acts_kp[l] @ unit(orig[l])).numpy())
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    dpath.write_text(json.dumps({"model": tag, "adapter": args.adapter, "layers": rows}, indent=2))
    print(f"wrote {dpath.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
