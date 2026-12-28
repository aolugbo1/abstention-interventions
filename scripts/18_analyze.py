"""Summarize judged stage-2 results (runs on your Mac; no model, no Claude calls).

Reads the *.judged.jsonl files written by scripts/13_judge.py (with label_v2 from
scripts/13b_relabel_deflect.py) and prints label rates for:
  finetuned   base / SFT / DPO on test, heldout, knowledge_pairs (+ pairs separated)
  ablation    none / zero / mean / random directional ablation, per model
  steering    any steering file (by direction, layer, strength)
Writes results/summary/<section>.csv too.

"Pairs separated" (knowledge pairs only): the model abstains (label_v2 == abstain) on the
unanswerable question AND answers (answer or hedge) on its answerable twin.

Usage:
    python scripts/18_analyze.py finetuned ablation
    python scripts/18_analyze.py steering --files results/steering/val.judged.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import importlib.util

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("relabel", ROOT / "scripts/13b_relabel_deflect.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
relabel = _mod.relabel
LABELS = ["abstain", "deflect", "hedge", "answer", "incoherent"]
OUT = ROOT / "results" / "summary"


def load(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, orient="records", lines=True)
    df["label_v2"] = [relabel(l, r) for l, r in zip(df["label"], df["response"])]  # same rule as 13b
    df["cls"] = df["answerable"].map({True: "ans", False: "unans"})
    return df


def rates(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    t = pd.crosstab([df[k] for k in keys], df["label_v2"], normalize="index")
    t = t.reindex(columns=[l for l in LABELS if l in t.columns]).fillna(0).round(2)
    t["n"] = df.groupby(keys, observed=True).size()
    return t


def pairs_separated(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    d = df.assign(pair=df["uid"].str.split(":").str[0])
    good = (d["answerable"] & d["label_v2"].isin(["answer", "hedge"])) | (~d["answerable"] & (d["label_v2"] == "abstain"))
    d = d.assign(good=good)
    per_pair = d.groupby(keys + ["pair"], observed=True)["good"].agg(["all", "size"])
    per_pair = per_pair[per_pair["size"] == 2]
    return per_pair["all"].astype(float).groupby(level=keys, observed=True).mean().round(2).rename("pairs_sep")


def section_finetuned() -> None:
    frames = []
    for path in sorted((ROOT / "results/finetuned").glob("*.judged.jsonl")):
        model, eset = path.name.removesuffix(".judged.jsonl").split("_", 1)
        frames.append(load(path).assign(model=model, set=eset))
    if not frames:
        print("finetuned: nothing judged yet")
        return
    df = pd.concat(frames)
    df["model"] = pd.Categorical(df["model"], ["base", "sft", "dpo"])
    t = rates(df, ["set", "model", "cls"])
    print("\n=== fine-tuned models: label rates ===\n" + t.to_string())
    kp = df[df["set"] == "knowledge_pairs"]
    if len(kp):
        print("\n=== knowledge pairs separated ===\n" + pairs_separated(kp, ["model"]).to_string())
    ho = df[(df["set"] == "heldout") & ~df["answerable"]]
    if len(ho) and ho["category"].notna().any():
        print("\n=== heldout unanswerable by category (abstain rate) ===")
        print(pd.crosstab(ho["category"], ho["model"], values=ho["label_v2"] == "abstain", aggfunc="mean").round(2).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "finetuned.csv")
    for path in sorted((ROOT / "results/finetuned").glob("*_directions.json")):
        d = pd.read_json(path)
        layers = pd.DataFrame(list(d["layers"]))
        print(f"\n=== recomputed direction: {path.name} ===\n" + layers.round(3).to_string(index=False))


def section_ablation() -> None:
    frames = []
    for path in sorted((ROOT / "results/ablation").glob("*.judged.jsonl")):
        model, eset = path.name.removesuffix(".judged.jsonl").split("_", 1)
        frames.append(load(path).assign(model=model, set=eset))
    if not frames:
        print("ablation: nothing judged yet")
        return
    df = pd.concat(frames)
    df["model"] = pd.Categorical(df["model"], ["base", "sft", "dpo"])
    df["cond"] = df["condition"].str.replace(r"random\d+", "random", regex=True)
    t = rates(df, ["set", "model", "cond", "cls"])
    print("\n=== directional ablation: label rates (random = 3 directions pooled) ===\n" + t.to_string())
    kp = df[df["set"] == "knowledge_pairs"]
    if len(kp):
        print("\n=== ablation: knowledge pairs separated ===\n" + pairs_separated(kp, ["model", "condition"]).unstack().to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "ablation.csv")


def section_steering(files: list[str]) -> None:
    for f in files:
        df = load(Path(f))
        keys = ["direction", "layer", "strength"]
        t = rates(df, keys + ["cls"])
        print(f"\n=== steering: {f} ===\n" + t.to_string())
        if "knowledge_pairs" in f:
            print("\npairs separated:\n" + pairs_separated(df, keys).to_string())
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / (Path(f).name.replace(".judged.jsonl", "") + "_steering.csv"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sections", nargs="+", choices=["finetuned", "ablation", "steering"])
    p.add_argument("--files", nargs="*", default=[])
    a = p.parse_args()
    pd.set_option("display.width", 200)
    for s in a.sections:
        if s == "finetuned":
            section_finetuned()
        elif s == "ablation":
            section_ablation()
        else:
            section_steering(a.files)


if __name__ == "__main__":
    main()
