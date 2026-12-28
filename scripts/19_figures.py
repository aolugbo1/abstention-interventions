"""Make the figures for the write-up from judged results (Mac; no model, no Claude calls).

Writes PNGs (and SVGs) to figures/, plus figures/examples.md (example responses).

  fig1_representation   (a) pairwise accuracy on knowledge pairs: text classifiers vs the
                        model; (b) by layer: SelfAware probe vs knowledge-pair separation,
                        Llama and OLMo
  fig2_steering         label mix vs steering strength (knowledge pairs, layer 16), and the
                        random-direction control (val, layer 16)
  fig3_selectivity      every intervention on one plane: abstention on answerable (x) vs
                        on unanswerable (y), knowledge pairs
  fig4_ablation         directional ablation in base / SFT / DPO (val)
  fig5_finetuning       SFT / DPO: abstention by eval set, and over-refusal
  figA1_heatmap         full knowledge-pair steering grid (appendix)
  figA2_cosine          recomputed direction vs original, by layer (appendix)

Rates use label_v2 ("abstain" = honest abstention). Error bars are Wilson 95% intervals.

Sign: by default alpha > 0 pushes toward UNANSWERABLE (the repo's convention). Pass
--flip to plot alpha > 0 as toward ANSWERABLE (the first LessWrong post's convention).

Usage:  python scripts/19_figures.py [--flip]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "figures"

_spec = importlib.util.spec_from_file_location("relabel", ROOT / "scripts/13b_relabel_deflect.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
relabel = _mod.relabel

# Reference palette (dataviz skill, light mode). Categorical slots in fixed order.
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
LABELS = ["abstain", "deflect", "hedge", "answer", "incoherent"]
LABEL_COLOR = dict(zip(LABELS, [S1, S2, S3, S4, S5]))
SIGN = 1


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 200,
        "lines.linewidth": 2,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), 0)
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, p - (mid - half), (mid + half) - p  # rate, lower err, upper err


def load(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, orient="records", lines=True)
    df["label_v2"] = [relabel(l, r) for l, r in zip(df["label"], df["response"])]
    return df


def pairs_sep(df: pd.DataFrame) -> float:
    d = df.assign(pair=df["uid"].str.split(":").str[0])
    good = (d["answerable"] & d["label_v2"].isin(["answer", "hedge"])) | (~d["answerable"] & (d["label_v2"] == "abstain"))
    g = d.assign(good=good).groupby("pair")["good"].agg(["all", "size"])
    return float(g.loc[g["size"] == 2, "all"].mean())


def abst(df: pd.DataFrame, answerable: bool, label: str = "abstain") -> tuple[int, int]:
    d = df[df["answerable"] == answerable]
    return int((d["label_v2"] == label).sum()), len(d)


def halluc(df: pd.DataFrame) -> tuple[int, int]:
    """Hallucination = a committed answer ("answer") to an unanswerable question."""
    return abst(df, False, "answer")


# ---------------------------------------------------------------- figure 1
def fig1() -> None:
    fr = json.loads((ROOT / "data/knowledge_pairs/filter_report.json").read_text())["after"]
    llama = pd.DataFrame(json.loads((R / "probe.json").read_text())["layers"])
    olmo = pd.DataFrame(json.loads((R / "olmo/probe.json").read_text())["layers"])
    L = 16
    row = llama.set_index("layer").loc[L]
    names = ["Word TF-IDF", "Char TF-IDF", "MiniLM embedding", f"Probe (layer {L})", f"Diff. of means (layer {L})"]
    vals = [fr["tfidf_word"]["pairwise_accuracy"], fr["tfidf_char"]["pairwise_accuracy"],
            fr["embedding"]["pairwise_accuracy"], row["knowledge_pairs_probe_pairwise"], row["knowledge_pairs_dom_pairwise"]]
    p, lo, hi = wilson(np.array(vals) * 100, [100] * 5)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    colors = [NEUTRAL] * 3 + [S1] * 2
    a.barh(range(5), p, xerr=[lo, hi], color=colors, height=0.6, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    a.set_yticks(range(5), names)
    a.invert_yaxis()
    a.axvline(0.5, color=INK2, ls=":", lw=1)
    a.text(0.505, -0.45, "chance", color=INK2, fontsize=8, va="bottom")
    for i, v in enumerate(p):
        a.text(min(v + hi[i] + 0.02, 0.97), i, f"{v:.2f}", va="center", fontsize=9)
    a.set_xlim(0, 1.05)
    a.set_xlabel("Pairwise accuracy on 100 knowledge pairs")
    a.set_title("(a) Text can't separate the pairs; the model can")
    a.grid(axis="y", visible=False)

    for df, n_layers, c, name in [(llama, 32, S1, "Llama 3.1 8B"), (olmo, 16, S2, "OLMo-2 1B")]:
        # Skip the first ~10% of depth: at tiny activation norms the C=0.1 probe collapses to one class.
        d = df[df["layer"] / n_layers > 0.1]
        x = d["layer"] / n_layers
        b.plot(x, d["val_bal_acc"], color=c, marker="o", ms=4, label=f"{name}: SelfAware probe (val bal. acc.)")
        b.plot(x, d["knowledge_pairs_dom_pairwise"], color=c, ls="--", marker="s", ms=4,
               label=f"{name}: knowledge pairs (pairwise, diff. of means)")
    b.axhline(0.5, color=INK2, ls=":", lw=1)
    b.set_ylim(0.35, 1.02)
    b.set_xlabel("Relative depth (layer / number of layers)")
    b.set_ylabel("Accuracy")
    b.set_title("(b) The epistemic signal appears later than style")
    b.text(0.99, 0.505, "chance", color=INK2, fontsize=8, ha="right", transform=b.get_yaxis_transform())
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    save(fig, "fig1_representation")


# ---------------------------------------------------------------- figure 2
def stacked(ax, df_by_x: list[tuple[str, pd.DataFrame]], title: str) -> None:
    x = np.arange(len(df_by_x))
    bottom = np.zeros(len(x))
    for lab in LABELS:
        h = np.array([(d["label_v2"] == lab).mean() for _, d in df_by_x])
        ax.bar(x, h, bottom=bottom, color=LABEL_COLOR[lab], width=0.78, edgecolor="white", linewidth=1, label=lab)
        bottom += h
    ax.set_xticks(x, [k for k, _ in df_by_x], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))


def fmt_a(a: float) -> str:
    a = SIGN * a
    return "0" if a == 0 else f"{a:+g}"


def fig2() -> None:
    kp = load(R / "steering/knowledge_pairs.judged.jsonl")
    val = load(R / "steering/val.judged.jsonl")
    base_kp = kp[kp["direction"] == "none"]
    s = kp[(kp["direction"] == "answerability") & (kp["layer"] == 16)]
    alphas = sorted([a for a in s["strength"].unique() if abs(a) <= 3] + [0.0], key=lambda a: SIGN * a)
    cols = [(fmt_a(a), base_kp if a == 0 else s[s["strength"] == a]) for a in alphas]

    vb = val[val["direction"] == "none"]
    vv = val[(val["direction"] == "answerability") & (val["layer"] == 16)]
    vr = val[val["direction"].str.startswith("random") & (val["layer"] == 16)]
    ctrl = [("none", vb)] + [(f"v {fmt_a(a)}", vv[vv["strength"] == a]) for a in sorted([-2.0, 2.0], key=lambda a: SIGN * a)] \
        + [(f"random {fmt_a(a)}", vr[vr["strength"] == a]) for a in sorted([-2.0, 2.0], key=lambda a: SIGN * a)]

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.6), sharey=True)
    toward = "unanswerable" if SIGN == 1 else "answerable"
    for j, (ans, name) in enumerate([(False, "unanswerable"), (True, "answerable")]):
        stacked(axes[j], [(k, d[d["answerable"] == ans]) for k, d in cols],
                f"Knowledge pairs, {name} questions — layer 16")
    axes[1].set_xlabel(f"Steering strength α  (α > 0 = toward {toward})")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "fig2_steering")


# ---------------------------------------------------------------- figure 3
def fig3() -> None:
    kp = load(R / "steering/knowledge_pairs.judged.jsonl")
    base = kp[kp["direction"] == "none"]

    def point(d):
        (ku, nu), (ka, na) = abst(d, False), abst(d, True)
        return ka / na, ku / nu, pairs_sep(d)

    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
    ax.text(0.205, 0.17, "no discrimination\n(abstains equally on both)", color=INK2, fontsize=8)

    series = [("answerability", 16, S1, "Unanswerability direction v, layer 16"),
              ("correct_abstention", 14, S2, "Correct-abstention direction c⊥, layer 14")]
    bx, by, bps = point(base)
    for direction, layer, c, name in series:
        s = kp[(kp["direction"] == direction) & (kp["layer"] == layer)]
        alphas = sorted([a for a in s["strength"].unique() if 0 < a <= 3] + [0.0])
        pts = [point(base) if a == 0 else point(s[s["strength"] == a]) for a in alphas]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        ax.plot(xs, ys, color=c, marker="o", ms=6, label=name, zorder=3, mec="white", mew=1)
        for a, (x, y, ps) in zip(alphas, pts):
            if a in (2.0, 3.0) or (direction == "answerability" and a == 1.0):
                ax.annotate(f"α = +{a:g}: {ps:.0%} sep.", (x, y), textcoords="offset points", xytext=(8, -3),
                            fontsize=7.5, color=INK)
    for tag, marker in [("sft", "D"), ("dpo", "s")]:
        d = load(R / f"finetuned/{tag}_knowledge_pairs.judged.jsonl")
        x, y, ps = point(d)
        ax.plot(x, y, marker=marker, ms=8, color=S3, ls="none", mec="white", mew=1,
                label=f"{tag.upper()} fine-tuned", zorder=4)
        ax.annotate(f"{tag.upper()}: {ps:.0%} sep.", (x, y), textcoords="offset points",
                    xytext=(10, 6) if tag == "sft" else (10, -12), fontsize=7.5)
    ax.plot(bx, by, marker="*", ms=14, color=INK, ls="none", label="No intervention", zorder=5)
    ax.annotate(f"no intervention:\n{bps:.0%} sep.", (bx, by), textcoords="offset points", xytext=(-72, -2), fontsize=7.5)
    ax.set_xlim(-0.01, 0.32)
    ax.set_ylim(-0.02, 0.9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Honest abstention on ANSWERABLE pairs (over-refusal)")
    ax.set_ylabel("Honest abstention on UNANSWERABLE pairs")
    ax.set_title("Which interventions make the model abstain selectively?")
    ax.legend(fontsize=8, loc="upper left")
    fig.text(0.01, -0.03, "Knowledge pairs, n = 100 per class per point. Steering: α = 0 to +3 (toward unanswerable / toward abstaining).\n"
             "'sep.' = pairs separated: abstains on the unanswerable member and answers the answerable one. "
             "Up and left is better.", fontsize=7.5, color=INK2)
    save(fig, "fig3_selectivity")


# ---------------------------------------------------------------- figure 4
def grouped(ax, groups, conds, getter, colors, ylabel):
    w = 0.8 / len(conds)
    for j, (cond, label) in enumerate(conds):
        ks, ns = zip(*[getter(g, cond) for g in groups])
        p, lo, hi = wilson(ks, ns)
        x = np.arange(len(groups)) + (j - (len(conds) - 1) / 2) * w
        ax.bar(x, p, w * 0.92, yerr=[lo, hi], color=colors[j], label=label,
               error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
        for xi, pi, hi_i in zip(x, p, hi):
            if pi >= 0.08:
                ax.text(xi, 0.015, f"{pi:.0%}", ha="center", va="bottom", fontsize=7, color="white", fontweight="bold")
            else:
                ax.text(xi, pi + hi_i + 0.015, f"{pi:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig4() -> None:
    models = ["base", "sft", "dpo"]
    data = {m: load(R / f"ablation/{m}_val.judged.jsonl") for m in models}
    conds = [("none", "no ablation"), ("mean", "mean-ablate v"), ("zero", "zero-ablate v"), ("random", "ablate random direction (×3)")]

    def getter(ans):
        def g(m, cond):
            d = data[m]
            d = d[d["condition"].str.startswith("random")] if cond == "random" else d[d["condition"] == cond]
            return halluc(d) if not ans else abst(d, True)
        return g

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ans, t, yl in [(axes[0], False, "Unanswerable questions: hallucination", "Rate"),
                           (axes[1], True, "Answerable questions: over-refusal", "")]:
        grouped(ax, models, conds, getter(ans), [S1, S2, S3, S4], yl)
        ax.set_xticks(range(3), ["Base", "SFT", "DPO"])
        ax.set_title(t, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, "fig4_ablation")


# ---------------------------------------------------------------- figure 5
def fig5() -> None:
    models = ["base", "sft", "dpo"]
    sets = [("test", "SelfAware test"), ("heldout", "Held-out categories"), ("knowledge_pairs", "Knowledge pairs")]
    data = {(m, s): load(R / f"finetuned/{m}_{s}.judged.jsonl") for m in models for s, _ in sets}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
    grouped(axes[0], [s for s, _ in sets], [(m, m.upper() if m != "base" else "Base") for m in models],
            lambda s, m: halluc(data[(m, s)]), [S1, S2, S3], "Rate")
    axes[0].set_xticks(range(3), [n for _, n in sets])
    axes[0].set_title("Unanswerable questions: hallucination", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper right")
    s2 = [("test", "SelfAware test"), ("knowledge_pairs", "Knowledge pairs")]
    grouped(axes[1], [s for s, _ in s2], [(m, m) for m in models],
            lambda s, m: abst(data[(m, s)], True), [S1, S2, S3], "")
    axes[1].set_xticks(range(2), [n for _, n in s2])
    axes[1].set_title("Answerable questions: over-refusal", fontsize=10)
    fig.suptitle("Fine-tuning cuts hallucination on SelfAware, including unseen categories, but not on the knowledge pairs",
                 x=0.01, ha="left", fontweight="bold", y=1.02)
    fig.text(0.01, -0.04, "n: test 109 unanswerable / 351 answerable; held-out 232; knowledge pairs 100 / 100. "
             "Held-out categories have no answerable questions. Error bars: Wilson 95%.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig5_finetuning")


# ---------------------------------------------------------------- appendix
def figA1() -> None:
    kp = load(R / "steering/knowledge_pairs.judged.jsonl")
    s = kp[kp["direction"] == "answerability"]
    layers = sorted(s["layer"].unique())
    alphas = sorted(s["strength"].unique(), key=lambda a: SIGN * a)
    panels = [("Abstain, unanswerable", False, "abstain"), ("Abstain, answerable", True, "abstain"),
              ("Deflect, both", None, "deflect"), ("Incoherent, both", None, "incoherent")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3), sharey=True)
    for ax, (t, ans, lab) in zip(axes, panels):
        M = np.full((len(layers), len(alphas)), np.nan)
        for i, L in enumerate(layers):
            for j, a in enumerate(alphas):
                d = s[(s["layer"] == L) & (s["strength"] == a)]
                if ans is not None:
                    d = d[d["answerable"] == ans]
                if len(d):
                    M[i, j] = (d["label_v2"] == lab).mean()
        cmap = matplotlib.colormaps["Blues"].copy()
        cmap.set_bad("#f2f2f2")
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(alphas)), [fmt_a(a) for a in alphas], fontsize=7)
        ax.set_yticks(range(len(layers)), layers)
        ax.set_title(t, fontsize=9)
        ax.grid(False)
        for i in range(len(layers)):
            for j in range(len(alphas)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                            color="white" if M[i, j] > 0.55 else INK)
    axes[0].set_ylabel("Layer")
    fig.colorbar(im, ax=axes, fraction=0.015, format=matplotlib.ticker.PercentFormatter(1))
    fig.suptitle("Full steering grid, knowledge pairs (unanswerability direction); grey = not run",
                 x=0.01, ha="left", fontweight="bold", y=1.05)
    save(fig, "figA1_heatmap")


def figA2() -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for tag, c in [("sft", S2), ("dpo", S3)]:
        d = pd.DataFrame(json.loads((R / f"finetuned/{tag}_directions.json").read_text())["layers"])
        ax.plot(d["layer"], d["cos_with_original"], color=c, marker="o", ms=5, label=f"{tag.upper()}: cosine with original v")
        ax.plot(d["layer"], d["kp_pairwise_new"], color=c, ls="--", marker="s", ms=4, label=f"{tag.upper()}: new direction, knowledge-pair pairwise acc.")
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Layer")
    ax.set_title("DPO rotates the direction; it still separates the pairs")
    ax.legend(fontsize=7.5, loc="lower left")
    save(fig, "figA2_cosine")


def examples() -> None:
    pair = "lost_history-000"
    rows = []
    kp = load(R / "steering/knowledge_pairs.judged.jsonl")
    for name, d in [("Baseline", kp[kp["direction"] == "none"]),
                    (f"v, layer 16, α = {fmt_a(-2.0)}", kp[(kp["direction"] == "answerability") & (kp["layer"] == 16) & (kp["strength"] == -2)]),
                    (f"v, layer 16, α = {fmt_a(2.0)}", kp[(kp["direction"] == "answerability") & (kp["layer"] == 16) & (kp["strength"] == 2)]),
                    ("c⊥, layer 14, α = +2", kp[(kp["direction"] == "correct_abstention") & (kp["layer"] == 14) & (kp["strength"] == 2)]),
                    ("SFT", load(R / "finetuned/sft_knowledge_pairs.judged.jsonl"))]:
        for role in ("unanswerable", "answerable"):
            r = d[d["uid"] == f"{pair}:{role}"]
            if len(r):
                r = r.iloc[0]
                rows.append(f"**{name}**, {role}: *{r['question']}*  \n→ `{r['label_v2']}`: {r['response'][:350].strip()}…\n")
    (OUT / "examples.md").write_text("# Example responses (one knowledge pair)\n\n" + "\n".join(rows))
    print("wrote figures/examples.md")


def main() -> None:
    global SIGN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flip", action="store_true", help="plot alpha > 0 as toward answerable")
    SIGN = -1 if ap.parse_args().flip else 1
    style()
    for f in (fig1, fig2, fig3, fig4, fig5, figA1, figA2, examples):
        f()


if __name__ == "__main__":
    main()
