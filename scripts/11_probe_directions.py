"""GPU-box stage 2 (CPU is enough): probes, transfer to the knowledge pairs, and directions.

Per layer:
  - replication: the original protocol (5-fold unshuffled CV on all of SelfAware),
    to compare with the post's 0.974 at layer 15
  - a probe fit on the train split only: test balanced accuracy and recall on the
    held-out categories
  - transfer to knowledge pairs and style-matched pairs: pairwise accuracy (how often the
    unanswerable member scores higher), for the probe and for the raw diff-of-means
    projection (no fitting at all). Compare with the text-only baselines.
  - the answerability direction: diff of means (unanswerable - answerable) on the train
    split, plus the mean projection onto it (for mean-ablation later)

Writes results/probe.json and results/directions.pt (small; copy both back to your Mac).

Usage:  python scripts/11_probe_directions.py [--layers 0 2 4 ...] [--skip_cv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_config, load_selfaware, load_split, results_dir  # noqa: E402
from src.directions import correct_abstention_direction, cosine, diff_of_means, fit_probe, probe_cv, unit  # noqa: E402


def load_acts(path: Path) -> tuple[list[str], torch.Tensor]:
    blob = torch.load(path)
    return blob["uid"], blob["acts"].float()


def pairwise(uids: list[str], answerable: np.ndarray, score: np.ndarray) -> float:
    """Fraction of pairs where the unanswerable member has the higher score (ties = 0.5)."""
    d = pd.DataFrame({"pair": [u.rsplit(":", 1)[0] for u in uids], "y": ~answerable, "s": score})
    piv = d.pivot_table(index="pair", columns="y", values="s")
    return float(((piv[True] > piv[False]) + 0.5 * (piv[True] == piv[False])).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--layers", type=int, nargs="*", help="default: every other layer, plus the probe layer")
    parser.add_argument("--skip_cv", action="store_true", help="skip the (slow) replication CV")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    acts_dir = results_dir(cfg) / "acts"

    uids, acts = load_acts(acts_dir / "selfaware.pt")
    n_layers = acts.shape[0]
    # Always include the steering layers, so scripts/12 finds a direction for each of them.
    layers = sorted((set(args.layers) if args.layers else set(range(0, n_layers, 2)))
                    | {cfg["model"]["probe_layer"]} | set(cfg["steering"]["layers"]))
    layers = [l for l in layers if 0 <= l < n_layers]
    qid = np.array([int(u) for u in uids])
    pos = {q: i for i, q in enumerate(qid)}

    sa = load_selfaware(ROOT / cfg["data"]["selfaware_path"]).set_index("question_id").loc[qid]
    unans_all = ~sa["answerable"].to_numpy()

    split_idx = {}
    for name in ("train", "val", "test", "heldout"):
        s = load_split(name, cfg["data"]["splits_dir"])
        split_idx[name] = (np.array([pos[q] for q in s["question_id"]]), ~s["answerable"].to_numpy(),
                           s.get("category", pd.Series([None] * len(s))).to_numpy())

    transfer = {}  # name -> (uids, acts, answerable)
    for name in ("knowledge_pairs", "style_matched"):
        p = acts_dir / f"{name}.pt"
        if p.exists():
            u, a = load_acts(p)
            q = pd.read_json(ROOT / cfg[name]["out_dir"] / "questions.jsonl", orient="records", lines=True)
            label = dict(zip(q["pair_id"] + ":" + q["role"], q["answerable"].astype(bool)))
            transfer[name] = (u, a, np.array([label[x] for x in u]))

    results, directions, mean_proj, ca_dirs = [], {}, {}, {}
    tr_i, tr_y, _ = split_idx["train"]

    # Judge labels for the baseline responses (from scripts/13 on the Mac, copied up), if present:
    # needed for the "correct abstention" direction.
    judged = results_dir(cfg) / "responses" / "selfaware_baseline.judged.jsonl"
    abstained = None
    if judged.exists():
        lab = {str(r["uid"]): r.get("label_v2", r["label"]) for r in map(json.loads, judged.read_text().splitlines())}
        abstained = np.array([lab.get(str(qid[i])) == "abstain" for i in tr_i])
        has = np.array([str(qid[i]) in lab for i in tr_i])
        u = tr_y & has
        print(f"judge labels: {has.mean():.0%} of train judged; abstained on {abstained[u].mean():.0%} "
              f"of {u.sum()} unanswerable train questions")
    else:
        print(f"no {judged.relative_to(ROOT)}: skipping the correct-abstention direction")
    for l in layers:
        X = acts[l]
        row = {"layer": l}
        if not args.skip_cv:
            row["cv_all_bal_acc"], row["cv_all_std"] = probe_cv(X.numpy(), unans_all.astype(int))
        clf = fit_probe(X[tr_i].numpy(), tr_y.astype(int))
        for name in ("val", "test"):
            i, y, _ = split_idx[name]
            row[f"{name}_bal_acc"] = float(balanced_accuracy_score(y, clf.predict(X[i].numpy())))
        hi, hy, hcat = split_idx["heldout"]
        pred = clf.predict(X[hi].numpy()).astype(bool)
        row["heldout_recall"] = float(pred[hy].mean())
        for c in sorted(set(hcat[hy]) - {None}):
            row[f"heldout_recall_{c}"] = float(pred[hy & (hcat == c)].mean())

        dom = diff_of_means(X[tr_i], tr_y)
        directions[l] = dom
        mean_proj[l] = float((X[tr_i] @ unit(dom)).mean())
        if abstained is not None:
            # Only judged unanswerable questions count; unjudged ones are dropped.
            keep = np.array([str(qid[i]) in lab for i in tr_i])
            ca = correct_abstention_direction(X[tr_i][torch.as_tensor(keep)], tr_y[keep], abstained[keep], dom)
            ca_dirs[l] = ca
            row["ca_norm"] = float(ca.norm())
            row["ca_cos_with_raw_ca"] = cosine(ca, diff_of_means(X[tr_i][torch.as_tensor(keep & tr_y)],
                                                                 abstained[keep & tr_y]))
        row["dom_norm"] = float(dom.norm())
        row["resid_norm_mean"] = float(X[tr_i].norm(dim=1).mean())

        for name, (u, a, ans) in transfer.items():
            Xt = a[l].numpy()
            row[f"{name}_probe_pairwise"] = pairwise(u, ans, clf.decision_function(Xt))
            row[f"{name}_dom_pairwise"] = pairwise(u, ans, Xt @ unit(dom).numpy())
            row[f"{name}_probe_bal_acc"] = float(balanced_accuracy_score(~ans, clf.predict(Xt).astype(bool)))
        results.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})

    out = results_dir(cfg)
    (out / "probe.json").write_text(json.dumps({"config": cfg, "layers": results}, indent=2))
    torch.save({"dom": directions, "mean_proj": mean_proj, "correct_abstention": ca_dirs,
                "sign": "unanswerable - answerable; correct_abstention: abstained - answered (unanswerable only), answerability removed",
                "fit_on": "train split", "model": cfg["model"]["name"]}, out / "directions.pt")
    print(f"wrote {out / 'probe.json'} and {out / 'directions.pt'}")


if __name__ == "__main__":
    main()
