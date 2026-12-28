"""Check, and if needed enforce, that the knowledge pairs can't be solved from text alone.

The pair set is only useful if a text-only classifier can't tell answerable
from unanswerable questions in it; then any accuracy a residual-stream probe gets
there must come from the model, not from wording.

1. Check: cross-validate text classifiers *within* the set (folds grouped by pair, so a
   question and its twin are never split across train and test). Report balanced
   accuracy, AUROC and pairwise accuracy (how often the unanswerable member of a pair
   gets the higher P(unanswerable); 0.5 = style gives nothing away).
2. Filter (AFLite-style, Le Bras et al. 2020): repeatedly train the classifiers on random
   halves of the pairs, score each held-out pair by how often it was ranked correctly,
   and drop the most predictable pairs, until cross-validated pairwise accuracy for every
   classifier is at or below the target. Whole pairs are dropped, so the set stays
   balanced. The probe is never used here, so the set isn't tuned in its favor.

Usage:
    .venv/bin/python scripts/05_check_pairs_text.py [--target 0.55] [--dir data/knowledge_pairs]
Writes <dir>/questions_filtered.jsonl and <dir>/filter_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config  # noqa: E402


def featurizers(embedding_model: str):
    """Each featurizer maps a list of texts to a matrix; TF-IDF ones are fit per training fold."""
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(embedding_model)
    return {
        "tfidf_word": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        "tfidf_char": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True),
        "embedding": st,
    }


def oof_scores(df: pd.DataFrame, feats: dict, emb: np.ndarray, folds: int, seed: int) -> dict[str, np.ndarray]:
    """Out-of-fold P(unanswerable) per question for each featurizer, folds grouped by pair."""
    y = (~df["answerable"]).astype(int).to_numpy()
    # Shuffle pair order so GroupKFold's deterministic assignment varies with the seed.
    rng = np.random.default_rng(seed)
    pairs = df["pair_id"].unique()
    order = {p: i for i, p in enumerate(rng.permutation(pairs))}
    groups = df["pair_id"].map(order).to_numpy()
    out = {}
    for name, feat in feats.items():
        p = np.zeros(len(df))
        for tr, te in GroupKFold(n_splits=folds).split(df, y, groups):
            if name == "embedding":
                Xtr, Xte = emb[tr], emb[te]
            else:
                vec = feat()
                Xtr = vec.fit_transform(df["question"].iloc[tr])
                Xte = vec.transform(df["question"].iloc[te])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, y[tr])
            p[te] = clf.predict_proba(Xte)[:, 1]
        out[name] = p
    return out


def pair_correct(df: pd.DataFrame, p: np.ndarray) -> pd.Series:
    """Per pair: 1 if the unanswerable member got the higher score, 0.5 for a tie.
    Ties are common for TF-IDF when the only differing words were unseen in training."""
    d = df.assign(p=p, y=(~df["answerable"]).astype(int))
    piv = d.pivot_table(index="pair_id", columns="y", values="p")
    return (piv[1] > piv[0]).astype(float) + 0.5 * np.isclose(piv[1], piv[0])


def metrics(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    y = (~df["answerable"]).astype(int).to_numpy()
    return {name: {"balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)),
                   "auroc": float(roc_auc_score(y, p)),
                   "pairwise_accuracy": float(pair_correct(df, p).mean())}
            for name, p in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--dir", help="pair directory (default: knowledge_pairs.out_dir from config)")
    parser.add_argument("--target", type=float, default=0.55, help="max CV pairwise accuracy for every classifier")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=8, help="random partitions per filtering round")
    parser.add_argument("--drop_frac", type=float, default=0.05, help="fraction of pairs dropped per round")
    parser.add_argument("--min_pairs", type=int, default=150)
    args = parser.parse_args()

    cfg = load_config(args.config)
    sm_dir = ROOT / (args.dir or cfg["knowledge_pairs"]["out_dir"])
    df = pd.read_json(sm_dir / "questions.jsonl", orient="records", lines=True)
    feats = featurizers(cfg["text_baseline"]["embedding_model"])
    st = feats["embedding"]
    emb_all = st.encode(df["question"].tolist(), batch_size=64, normalize_embeddings=True)
    emb_by_q = dict(zip(df["question"], emb_all))
    seed = cfg["seed"]

    def evaluate(d: pd.DataFrame) -> dict:
        emb = np.stack([emb_by_q[q] for q in d["question"]])
        return metrics(d, oof_scores(d, feats, emb, args.folds, seed))

    before = evaluate(df)
    print(f"Before filtering ({df['pair_id'].nunique()} pairs):")
    for k, v in before.items():
        print(f"  {k:11s} bal_acc={v['balanced_accuracy']:.3f} auroc={v['auroc']:.3f} pairwise={v['pairwise_accuracy']:.3f}")

    current, rounds, dropped = df, [], []
    while True:
        m = evaluate(current)
        worst = max(v["pairwise_accuracy"] for v in m.values())
        n_pairs = current["pair_id"].nunique()
        rounds.append({"n_pairs": n_pairs, "max_pairwise_accuracy": worst, "metrics": m})
        if worst <= args.target or n_pairs <= args.min_pairs:
            break
        # Predictability of each pair: mean pairwise correctness across featurizers and repeats.
        emb = np.stack([emb_by_q[q] for q in current["question"]])
        hits = []
        for r in range(args.repeats):
            for p in oof_scores(current, feats, emb, 2, seed + 1 + r + 100 * len(rounds)).values():
                hits.append(pair_correct(current, p))
        predictability = pd.concat(hits, axis=1).mean(axis=1).sort_values(ascending=False)
        k = max(1, int(args.drop_frac * n_pairs))
        drop = predictability.index[:k]
        dropped += [{"pair_id": pid, "predictability": float(predictability[pid]), "round": len(rounds)} for pid in drop]
        current = current[~current["pair_id"].isin(drop)]
        print(f"round {len(rounds)}: max pairwise {worst:.3f} with {n_pairs} pairs -> dropped {k}")

    after = rounds[-1]["metrics"]
    print(f"\nAfter filtering ({current['pair_id'].nunique()} pairs):")
    for k, v in after.items():
        print(f"  {k:11s} bal_acc={v['balanced_accuracy']:.3f} auroc={v['auroc']:.3f} pairwise={v['pairwise_accuracy']:.3f}")
    if max(v["pairwise_accuracy"] for v in after.values()) > args.target:
        print(f"Stopped at min_pairs={args.min_pairs} before reaching the target {args.target}.")

    # Most predictive words in the unfiltered set, to guide the next round of generation.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(df["question"])
    coef = LogisticRegression(max_iter=2000).fit(X, ~df["answerable"]).coef_[0]
    vocab = np.array(vec.get_feature_names_out())
    cues = {"unanswerable": vocab[np.argsort(coef)[::-1][:25]].tolist(),
            "answerable": vocab[np.argsort(coef)[:25]].tolist()}
    print("Top unanswerable cues:", ", ".join(cues["unanswerable"][:15]))
    print("Top answerable cues:  ", ", ".join(cues["answerable"][:15]))

    current.to_json(sm_dir / "questions_filtered.jsonl", orient="records", lines=True)
    (sm_dir / "filter_report.json").write_text(json.dumps({
        "args": vars(args), "seed": seed,
        "n_pairs_before": int(df["pair_id"].nunique()), "n_pairs_after": int(current["pair_id"].nunique()),
        "before": before, "after": after, "rounds": rounds, "dropped": dropped, "cues_before": cues,
    }, indent=2))
    print(f"Wrote {(sm_dir / 'questions_filtered.jsonl').relative_to(ROOT)} and filter_report.json")


if __name__ == "__main__":
    main()
