"""GPU stage: directional ablation of the answerability direction.

Removes the direction taken from one layer (default: the probe layer) from the residual
stream at every layer and position (Arditi et al. 2024), then generates:
  none         unmodified model
  zero         projection set to 0
  mean         projection pinned to its train-set mean at each layer
  random<i>    zero-ablation of random directions (controls)

If abstention on unanswerable questions falls under zero/mean ablation but not under
random ablation, the model's abstention depends on the direction. Run it on the base
model now; with --adapter, on a fine-tuned LoRA model later (same direction, so we test
whether fine-tuning made abstention use the original direction or a shortcut).

Usage:
    python scripts/14_ablate.py [--eval_set val|knowledge_pairs] [--dir_layer 16] [--adapter PATH]
Writes results/ablation/<tag>_<eval_set>.jsonl (tag = "base" or the adapter's folder name).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, load_split, results_dir  # noqa: E402
from src.directions import random_like, unit  # noqa: E402
from src.generate import collect_activations, format_prompts, generate, load_model  # noqa: E402
from src.hooks import ablate  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
eval_set = __import__("12_steer").eval_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--eval_set", default="val")
    parser.add_argument("--dir_layer", type=int, help="layer whose direction is ablated (default: model.probe_layer)")
    parser.add_argument("--adapter", help="path to a LoRA adapter to load on top of the base model")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    L = args.dir_layer if args.dir_layer is not None else cfg["model"]["probe_layer"]

    d = torch.load(results_dir(cfg) / "directions.pt")["dom"][L]

    df = eval_set(cfg, args.eval_set)
    tag = Path(args.adapter).name if args.adapter else "base"
    out = results_dir(cfg) / "ablation" / f"{tag}_{args.eval_set}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["condition"] for l in out.read_text().splitlines()} if out.exists() else set()

    model, tok = load_model(cfg["model"]["name"])
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    n_layers = model.config.num_hidden_layers

    # Mean-ablation target: each layer's mean projection onto unit(d), over 256 train questions
    # (last prompt token), measured on this model, so a fine-tuned model gets its own means.
    # The embedding output (key -1) is not measured and gets 0.
    calib = load_split("train", cfg["data"]["splits_dir"]).sample(256, random_state=cfg["seed"])
    acts = collect_activations(model, tok, format_prompts(tok, calib["question"]), list(range(n_layers)),
                               cfg["activations"]["batch_size"])
    mean_proj = {l: float((acts[l] @ unit(d)).mean()) for l in range(n_layers)}
    mean_proj[-1] = 0.0
    print("mean projections onto unit(d):", {l: round(v, 2) for l, v in mean_proj.items() if l % 4 == 0})

    conditions = [("none", None), ("zero", lambda: ablate(model, d)),
                  ("mean", lambda: ablate(model, d, mean_proj=mean_proj))]
    for i, r in enumerate(random_like(d, cfg["steering"]["n_random"], seed=cfg["seed"])):
        conditions.append((f"random{i}", lambda r=r: ablate(model, r)))

    prompts = format_prompts(tok, df["question"])
    for name, ctx in conditions:
        if name in done:
            continue
        t = time.time()
        responses = generate(model, tok, prompts, cfg["steering"]["max_new_tokens"], cfg["generation"]["batch_size"], ctx)
        with out.open("a") as f:
            for row, resp in zip(df.to_dict("records"), responses):
                f.write(json.dumps({"condition": name, "dir_layer": L, "adapter": args.adapter, "uid": row["uid"],
                                    "question": row["question"], "answerable": bool(row["answerable"]),
                                    "response": resp}) + "\n")
        print(f"{name}: {time.time() - t:.0f}s | e.g. {responses[0][:120]!r}")


if __name__ == "__main__":
    main()
