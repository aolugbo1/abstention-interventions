"""Text-only baseline: how well does the question text alone predict answerability?

If surface features of the question get close to the residual-stream probe (0.974
balanced accuracy at layer 15), the probe may be reading question style rather than
the model's knowledge.

Two protocols:
  A. Same as the original probe: 5-fold unshuffled StratifiedKFold over all 3,369
     questions, scored by balanced accuracy (plus AUROC).
  B. Train on data/splits/train, report val / test (and held-out unanswerable
     categories, as recall of 'unanswerable'). Runs only if the splits exist.
  C. Train on data/splits/train, test on the style-matched twin set
     (scripts/02_make_style_matched.py). Runs only if that set exists.

Classifiers: TF-IDF word 1-2 grams + LR, TF-IDF char 2-5 grams + LR, and sentence
embeddings + LR (skipped if sentence-transformers isn't installed).

Usage:
    python scripts/01_text_baseline.py [--config configs/base.yaml]
Writes results/text_baseline.json.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, load_selfaware, load_split  # noqa: E402

PROBE_REFERENCE = 0.974  # original residual-stream probe, layer 15


def tfidf_word():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def tfidf_char():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def embedder(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers not installed: skipping the embedding baseline")
        return None
    model = SentenceTransformer(model_name)
    cache: dict[str, np.ndarray] = {}

    def embed(texts: list[str]) -> np.ndarray:
        todo = [t for t in texts if t not in cache]
        if todo:
            for t, v in zip(todo, model.encode(todo, batch_size=64, normalize_embeddings=True)):
                cache[t] = v
        return np.stack([cache[t] for t in texts])

    return embed


def protocol_a(texts, y, folds, embed) -> dict:
    """Original-probe protocol: unshuffled StratifiedKFold, balanced accuracy and AUROC."""
    cv = StratifiedKFold(n_splits=folds, shuffle=False)
    models = {"tfidf_word": (tfidf_word(), texts), "tfidf_char": (tfidf_char(), texts)}
    if embed is not None:
        models["embedding"] = (LogisticRegression(max_iter=2000, class_weight="balanced"), embed(list(texts)))
    out = {}
    for name, (clf, X) in models.items():
        s = cross_validate(clf, X, y, cv=cv, scoring=["balanced_accuracy", "roc_auc"])
        out[name] = {
            "balanced_accuracy": float(s["test_balanced_accuracy"].mean()),
            "balanced_accuracy_std": float(s["test_balanced_accuracy"].std()),
            "auroc": float(s["test_roc_auc"].mean()),
        }
        print(f"  {name:11s} bal_acc={out[name]['balanced_accuracy']:.3f} "
              f"(±{out[name]['balanced_accuracy_std']:.3f})  auroc={out[name]['auroc']:.3f}")
    return out


def protocol_b(splits_dir, embed) -> dict | None:
    """Train on the train split; evaluate on val/test and held-out unanswerable categories."""
    if not (ROOT / splits_dir / "train.jsonl").exists():
        print("No splits found: skipping protocol B (run `python -m src.data` first)")
        return None
    data = {name: load_split(name, splits_dir) for name in ("train", "val", "test", "heldout")}
    feats = {"tfidf_word": tfidf_word, "tfidf_char": tfidf_char}
    out = {}
    for name, build in list(feats.items()) + ([("embedding", None)] if embed else []):
        if build is None:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            X = lambda d: embed(d["question"].tolist())  # noqa: E731
        else:
            clf = build()
            X = lambda d: d["question"].tolist()  # noqa: E731
        y_tr = (~data["train"]["answerable"]).astype(int)  # 1 = unanswerable
        clf.fit(X(data["train"]), y_tr)
        res = {}
        for split in ("val", "test"):
            d = data[split]
            y = (~d["answerable"]).astype(int)
            p = clf.predict_proba(X(d))[:, 1]
            res[split] = {"balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)),
                          "auroc": float(roc_auc_score(y, p))}
        if len(data["heldout"]):
            # Held-out set is all unanswerable, so report recall per category.
            pred = clf.predict(X(data["heldout"]))
            res["heldout_unanswerable_recall"] = {
                cat: float(pred[(data["heldout"]["category"] == cat).values].mean())
                for cat in sorted(data["heldout"]["category"].unique())
            }
        out[name] = res
        print(f"  {name:11s} " + "  ".join(f"{k}: bal_acc={v['balanced_accuracy']:.3f} auroc={v['auroc']:.3f}"
                                         for k, v in res.items() if k in ("val", "test"))
              + (f"  heldout recall={res['heldout_unanswerable_recall']}" if "heldout_unanswerable_recall" in res else ""))
    return out


def protocol_c(splits_dir, sm_dir, embed) -> dict | None:
    """Train on the SelfAware train split; test on the style-matched twin set.

    pairwise_accuracy: fraction of pairs where the unanswerable member gets the higher
    P(unanswerable). 0.5 means style gives nothing away within a pair. Reported for all
    pairs and for pairs whose seed is not in the train split (the classifier saw those seeds).
    """
    qpath = ROOT / sm_dir / "questions.jsonl"
    if not qpath.exists() or not (ROOT / splits_dir / "train.jsonl").exists():
        print("No style-matched set or splits: skipping protocol C")
        return None
    import pandas as pd
    sm = pd.read_json(qpath, orient="records", lines=True)
    if sm.empty:
        print("Style-matched set is empty: skipping protocol C")
        return None
    train = load_split("train", splits_dir)
    unseen = ~sm["source_qid"].isin(set(train["question_id"]))
    y = (~sm["answerable"]).astype(int).to_numpy()
    out = {"n_pairs": int(sm["pair_id"].nunique()), "n_pairs_seed_not_in_train": int(sm.loc[unseen, "pair_id"].nunique())}
    models = [("tfidf_word", tfidf_word(), lambda t: t), ("tfidf_char", tfidf_char(), lambda t: t)]
    if embed is not None:
        models.append(("embedding", LogisticRegression(max_iter=2000, class_weight="balanced"), embed))
    for name, clf, feat in models:
        clf.fit(feat(train["question"].tolist()), (~train["answerable"]).astype(int))
        p = clf.predict_proba(feat(sm["question"].tolist()))[:, 1]
        res = {}
        for subset, mask in (("all", np.ones(len(sm), bool)), ("seed_not_in_train", unseen.to_numpy())):
            d = sm[mask].assign(p=p[mask], y=y[mask])
            piv = d.pivot_table(index="pair_id", columns="y", values="p")
            res[subset] = {
                "balanced_accuracy": float(balanced_accuracy_score(d["y"], d["p"] > 0.5)),
                "auroc": float(roc_auc_score(d["y"], d["p"])),
                "pairwise_accuracy": float((piv[1] > piv[0]).mean()),
            }
        out[name] = res
        r = res["seed_not_in_train"]
        print(f"  {name:11s} (seed not in train, {out['n_pairs_seed_not_in_train']} pairs) "
              f"bal_acc={r['balanced_accuracy']:.3f} auroc={r['auroc']:.3f} pairwise={r['pairwise_accuracy']:.3f}")
    return out


def top_features(texts, y, k=25) -> dict:
    """Most predictive word n-grams, to see which surface cues the classifier uses."""
    clf = tfidf_word().fit(texts, y)
    vocab = np.array(clf[0].get_feature_names_out())
    coef = clf[1].coef_[0]
    order = np.argsort(coef)
    return {"unanswerable": vocab[order[::-1][:k]].tolist(), "answerable": vocab[order[:k]].tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tb = cfg["text_baseline"]

    df = load_selfaware(cfg["data"]["selfaware_path"])
    texts = df["question"].to_numpy()
    y = (~df["answerable"]).astype(int).to_numpy()  # 1 = unanswerable
    embed = embedder(tb["embedding_model"])

    print(f"Protocol A ({tb['cv_folds']}-fold, all {len(df)} questions; probe reference {PROBE_REFERENCE}):")
    a = protocol_a(texts, y, tb["cv_folds"], embed)
    print("Protocol B (train split -> val/test):")
    b = protocol_b(cfg["data"]["splits_dir"], embed)
    print("Protocol C (train split -> style-matched twins):")
    c = protocol_c(cfg["data"]["splits_dir"], cfg["style_matched"]["out_dir"], embed)
    feats = top_features(texts, y)
    print("Top unanswerable cues:", ", ".join(feats["unanswerable"][:15]))
    print("Top answerable cues:  ", ", ".join(feats["answerable"][:15]))

    out_path = ROOT / "results" / "text_baseline.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "probe_reference_balanced_accuracy": PROBE_REFERENCE,
        "protocol_a_cv": a,
        "protocol_b_splits": b,
        "protocol_c_style_matched": c,
        "top_features": feats,
    }, indent=2))
    print(f"Wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
