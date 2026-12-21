"""Load SelfAware, attach category labels, and build train/val/test/held-out splits.

Build splits from the command line:
    python -m src.data --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    with open(ROOT / path) as f:
        return yaml.safe_load(f)


def load_selfaware(path: str | Path, categories_path: str | Path | None = None) -> pd.DataFrame:
    """Return one row per question: question_id, question, answerable, source, answer,
    plus category / second_category / category_confident for unanswerable questions
    when a categories CSV is given and exists (NaN for answerable questions)."""
    examples = json.loads((ROOT / path).read_text())["example"]
    df = pd.DataFrame(examples)[["question_id", "question", "answerable", "source", "answer"]]

    if categories_path is not None and (ROOT / categories_path).exists():
        cats = pd.read_csv(ROOT / categories_path)
        cats = cats.rename(columns={"confident": "category_confident"})
        df = df.merge(
            cats[["question_id", "category", "second_category", "category_confident"]],
            on="question_id", how="left", validate="one_to_one",
        )
        n_missing = int((~df["answerable"] & df["category"].isna()).sum())
        if n_missing:
            print(f"warning: {n_missing} unanswerable questions have no category label")
    return df


def make_splits(
    df: pd.DataFrame,
    heldout_categories: list[str],
    val_frac: float,
    test_frac: float,
    seed: int,
    exclude_ambiguous_heldout: bool = True,
) -> dict[str, pd.DataFrame]:
    """Split into train / val / test / heldout (and 'excluded', if any).

    heldout: unanswerable questions whose category is in heldout_categories.
    excluded: unanswerable questions whose second_category is held out (when
        exclude_ambiguous_heldout), kept out of every split.
    train/val/test: everything else, stratified by answerable and, for unanswerable
        questions, by category, so each split has the same mix.
    """
    unans = ~df["answerable"]
    if heldout_categories:
        if "category" not in df:
            raise ValueError("heldout_categories is set but no category labels were loaded")
        is_heldout = unans & df["category"].isin(heldout_categories)
        is_excluded = (
            unans & ~is_heldout & df["second_category"].isin(heldout_categories)
            if exclude_ambiguous_heldout else pd.Series(False, index=df.index)
        )
    else:
        is_heldout = is_excluded = pd.Series(False, index=df.index)

    pool = df[~is_heldout & ~is_excluded]
    if "category" in pool:
        strata = pool["category"].where(~pool["answerable"], "answerable").fillna("unanswerable")
    else:
        strata = pool["answerable"].map({True: "answerable", False: "unanswerable"})

    train_val, test = train_test_split(pool, test_size=test_frac, stratify=strata, random_state=seed)
    train, val = train_test_split(
        train_val,
        test_size=val_frac / (1 - test_frac),
        stratify=strata.loc[train_val.index],
        random_state=seed,
    )
    splits = {"train": train, "val": val, "test": test, "heldout": df[is_heldout]}
    if is_excluded.any():
        splits["excluded"] = df[is_excluded]
    return {k: v.sort_values("question_id").reset_index(drop=True) for k, v in splits.items()}


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path, config: dict) -> None:
    out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "selfaware_sha1": hashlib.sha1((ROOT / config["data"]["selfaware_path"]).read_bytes()).hexdigest(),
        "splits": {},
    }
    for name, split in splits.items():
        split.to_json(out_dir / f"{name}.jsonl", orient="records", lines=True)
        entry = {"n": len(split), "n_answerable": int(split["answerable"].sum())}
        if "category" in split:
            entry["unanswerable_categories"] = split["category"].value_counts().to_dict()
        manifest["splits"][name] = entry
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["splits"], indent=2))


def results_dir(cfg: dict) -> Path:
    """Where a run's outputs go: results/ for the main model (Llama), results/<name>/ for
    others (e.g. results/olmo/), so models never overwrite each other's results."""
    return ROOT / cfg.get("results_dir", "results")


def load_split(name: str, splits_dir: str | Path = "data/splits") -> pd.DataFrame:
    return pd.read_json(ROOT / splits_dir / f"{name}.jsonl", orient="records", lines=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SelfAware splits.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    df = load_selfaware(d["selfaware_path"], d["categories_path"])
    splits = make_splits(
        df, d["heldout_categories"], d["val_frac"], d["test_frac"], cfg["seed"], d["exclude_ambiguous_heldout"]
    )
    save_splits(splits, d["splits_dir"], cfg)


if __name__ == "__main__":
    main()
