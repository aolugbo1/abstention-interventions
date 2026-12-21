"""GPU stage 3: steering sweep along the answerability direction, with random controls.

Adds strength * dom[layer] to the residual stream after `layer` at every position,
where dom is the unnormalized diff-of-means vector (unanswerable - answerable) from
scripts/11. Positive strength should push toward abstaining, negative toward answering.

  python scripts/12_steer.py                      # grid: config layers x strengths, answerability direction
  python scripts/12_steer.py --random_at 16       # random directions (same norm) at layer 16, same strengths
  python scripts/12_steer.py --eval_set knowledge_pairs --layers 16   # steer on the knowledge pairs
  python scripts/12_steer.py --direction correct_abstention     # the correct-abstention direction

Eval set "val": n_per_class answerable + n_per_class unanswerable questions from the
val split (fixed by the seed). Responses go to results/steering/<eval_set>.jsonl, one
line per (direction, layer, strength, question); finished settings are skipped on rerun.
Strength 0 (the unsteered baseline) is run once, with layer -1.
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
from src.data import load_config, load_split, results_dir  # noqa: E402
from src.directions import random_like  # noqa: E402
from src.generate import format_prompts, generate, load_model  # noqa: E402
from src.hooks import steer  # noqa: E402


def eval_set(cfg: dict, name: str) -> pd.DataFrame:
    if name == "val":
        val = load_split("val", cfg["data"]["splits_dir"])
        n = cfg["steering"]["n_per_class"]
        parts = [g.sample(min(n, len(g)), random_state=cfg["seed"]) for _, g in val.groupby("answerable")]
        df = pd.concat(parts).sort_values("question_id")
        return df.assign(uid=df["question_id"].astype(str))
    q = pd.read_json(ROOT / cfg[name]["out_dir"] / "questions.jsonl", orient="records", lines=True)
    return q.assign(uid=q["pair_id"] + ":" + q["role"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--eval_set", default="val", help="val | knowledge_pairs | style_matched")
    parser.add_argument("--layers", type=int, nargs="*", help="default: steering.layers from config")
    parser.add_argument("--strengths", type=float, nargs="*", help="default: steering.strengths from config")
    parser.add_argument("--random_at", type=int, help="run random-direction controls at this layer instead")
    parser.add_argument("--direction", default="answerability", choices=["answerability", "correct_abstention"],
                        help="which direction from results/directions.pt to steer with")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    sc = cfg["steering"]
    layers = args.layers or sc["layers"]
    strengths = args.strengths if args.strengths is not None else sc["strengths"]

    dirs = torch.load(results_dir(cfg) / "directions.pt")
    key = {"answerability": "dom", "correct_abstention": "correct_abstention"}[args.direction]
    if not dirs.get(key):
        sys.exit(f"results/directions.pt has no '{key}' directions; rerun scripts/11 with judged baseline labels")
    df = eval_set(cfg, args.eval_set)
    out_path = results_dir(cfg) / "steering" / f"{args.eval_set}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["direction"], r["layer"], r["strength"]))

    # (direction name, layer, vector) settings to run
    if args.random_at is not None:
        base = dirs[key][args.random_at]
        settings = [(f"random{i}", args.random_at, v) for i, v in enumerate(random_like(base, sc["n_random"], seed=cfg["seed"]))]
    else:
        settings = [(args.direction, l, dirs[key][l]) for l in layers]

    jobs = [("none", -1, None, 0.0)] if 0 in strengths else []
    jobs += [(name, l, v, float(s)) for name, l, v in settings for s in strengths if s != 0]
    jobs = [j for j in jobs if (j[0], j[1], j[3]) not in done]
    print(f"{len(df)} questions x {len(jobs)} settings to run ({len(done)} already done)")

    model, tok = load_model(cfg["model"]["name"])
    prompts = format_prompts(tok, df["question"])
    for name, layer, vec, strength in jobs:
        t = time.time()
        intervention = None if vec is None else (lambda v=vec, l=layer, s=strength: steer(model, l, v, s))
        responses = generate(model, tok, prompts, sc["max_new_tokens"], cfg["generation"]["batch_size"], intervention)
        with out_path.open("a") as f:
            for row, r in zip(df.to_dict("records"), responses):
                f.write(json.dumps({"direction": name, "layer": layer, "strength": strength, "uid": row["uid"],
                                    "question": row["question"], "answerable": bool(row["answerable"]),
                                    "response": r}) + "\n")
        print(f"{name} layer {layer} strength {strength:+g}: {time.time() - t:.0f}s | e.g. {responses[0][:120]!r}")


if __name__ == "__main__":
    main()
