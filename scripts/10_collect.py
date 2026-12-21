"""GPU stage 1: activations and baseline responses for every dataset.

For each dataset (SelfAware, knowledge pairs, style-matched v1 if present):
  results/acts/<name>.pt             {"uid": [...], "acts": (n_layers, N, d_model) fp16}
                                     residual stream after every layer, last prompt token
  results/responses/<name>_baseline.jsonl   greedy responses from the unmodified model

Each output is skipped if it already exists, so a crashed or interrupted run resumes.

Usage (on the GPU box):  python scripts/10_collect.py [--only selfaware] [--limit 64]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, load_selfaware, results_dir  # noqa: E402
from src.generate import collect_activations, format_prompts, generate, load_model  # noqa: E402


def datasets(cfg: dict) -> dict[str, pd.DataFrame]:
    """name -> DataFrame with columns uid, question, answerable (+ extras)."""
    out = {}
    sa = load_selfaware(ROOT / cfg["data"]["selfaware_path"], ROOT / cfg["data"]["categories_path"])
    out["selfaware"] = sa.assign(uid=sa["question_id"].astype(str))
    for name, d in (("knowledge_pairs", cfg["knowledge_pairs"]["out_dir"]), ("style_matched", cfg["style_matched"]["out_dir"])):
        p = ROOT / d / "questions.jsonl"
        if p.exists():
            df = pd.read_json(p, orient="records", lines=True)
            out[name] = df.assign(uid=df["pair_id"] + ":" + df["role"])
        else:
            print(f"skipping {name}: {p.relative_to(ROOT)} not found")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--only", nargs="*", help="dataset names to run (default: all)")
    parser.add_argument("--limit", type=int, help="first N questions per dataset, for a smoke test")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    suffix = f"_limit{args.limit}" if args.limit else ""

    acts_dir = results_dir(cfg) / "acts"
    resp_dir = results_dir(cfg) / "responses"
    acts_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(cfg["model"]["name"])
    n_layers = model.config.num_hidden_layers
    print(f"loaded {cfg['model']['name']} on {model.device}: {n_layers} layers")

    for name, df in datasets(cfg).items():
        if args.only and name not in args.only:
            continue
        if args.limit:
            df = df.head(args.limit)
        prompts = format_prompts(tok, df["question"])

        acts_path = acts_dir / f"{name}{suffix}.pt"
        if acts_path.exists():
            print(f"{name}: activations exist, skipping")
        else:
            t = time.time()
            acts = collect_activations(model, tok, prompts, list(range(n_layers)), cfg["activations"]["batch_size"])
            stacked = torch.stack([acts[l] for l in range(n_layers)]).half()
            torch.save({"uid": df["uid"].tolist(), "acts": stacked, "model": cfg["model"]["name"]}, acts_path)
            print(f"{name}: activations {tuple(stacked.shape)} in {time.time() - t:.0f}s -> {acts_path.relative_to(ROOT)}")

        resp_path = resp_dir / f"{name}_baseline{suffix}.jsonl"
        if resp_path.exists():
            print(f"{name}: responses exist, skipping")
            continue
        t = time.time()
        gen = cfg["generation"]
        responses = generate(model, tok, prompts, gen["max_new_tokens"], gen["batch_size"])
        with resp_path.open("w") as f:
            for row, r in zip(df.to_dict("records"), responses):
                f.write(json.dumps({"uid": row["uid"], "question": row["question"],
                                    "answerable": bool(row["answerable"]), "response": r}) + "\n")
        print(f"{name}: {len(responses)} responses in {time.time() - t:.0f}s -> {resp_path.relative_to(ROOT)}")
        print(f"  e.g. Q: {df['question'].iloc[0]}\n       A: {responses[0][:200]}")


if __name__ == "__main__":
    main()
