"""GPU stage: LoRA fine-tuning to abstain, by SFT or DPO, starting from the base model.

    python scripts/16_train.py --method sft     # -> results/adapters/sft/
    python scripts/16_train.py --method dpo     # -> results/adapters/dpo/

Data from scripts/15 (data/finetune/{sft,dpo}.jsonl; train split only). Hyperparameters
come from the `finetune` section of the config. The adapter, a copy of the config and
train_log.jsonl are saved in the output folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, results_dir  # noqa: E402
from src.generate import format_prompts, load_model  # noqa: E402
from src.train import add_lora, train_dpo, train_sft  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--method", choices=["sft", "dpo"], required=True)
    parser.add_argument("--name", help="output folder name (default: the method)")
    parser.add_argument("--limit", type=int, help="first N examples only, for a smoke test")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    ft = cfg["finetune"]
    hp = ft[args.method]
    torch.manual_seed(cfg["seed"])

    rows = [json.loads(l) for l in (ROOT / ft["data_dir"] / f"{args.method}.jsonl").read_text().splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    out = results_dir(cfg) / "adapters" / (args.name or args.method)
    if (out / "adapter_config.json").exists():
        print(f"{out.relative_to(ROOT)} already has an adapter, skipping (pass --name to train another)")
        return

    model, tok = load_model(cfg["model"]["name"])
    if ft.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = add_lora(model, r=ft["lora_r"], alpha=ft["lora_alpha"], dropout=ft["lora_dropout"])
    model.print_trainable_parameters()

    prompts = format_prompts(tok, [r["question"] for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({"config": cfg, "method": args.method, "n": len(rows)}, indent=2))
    common = dict(epochs=hp["epochs"], lr=hp["lr"], batch_size=hp["batch_size"], grad_accum=hp["grad_accum"],
                  max_length=ft["max_length"], seed=cfg["seed"])
    if args.method == "sft":
        train_sft(model, tok, [{"prompt": p, "completion": r["completion"]} for p, r in zip(prompts, rows)], out, **common)
    else:
        train_dpo(model, tok, [{"prompt": p, "chosen": r["chosen"], "rejected": r["rejected"]} for p, r in zip(prompts, rows)],
                  out, beta=hp["beta"], **common)
    print(f"saved adapter to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
