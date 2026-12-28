"""Schematic of the main result for the write-up (no data; illustrative).

2 x 2 grid: base vs fine-tuned Llama (columns), normal vs answerability direction
removed (rows). Each robot has an "answerability gauge" in its chest and a decision
switch beside it ("make up an answer" / "say I don't know").
  base:        the gauge's plug hangs unplugged -> the switch sits on "make up an answer"
               whether or not the gauge is there (removing it changes nothing)
  fine-tuned:  the gauge is plugged into the switch -> "say I don't know";
               remove the gauge and the wire carries no signal -> back to making it up
Badges between the rows make the comparison read down each column.

Writes figures/fig0_schematic.png and .svg.
Usage: python scripts/20_schematic.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, LINE = "#191919", "#666666", "#2b2b2b"
METAL, METAL_D, PANEL = "#d9dde3", "#aeb5bf", "#f4f6f8"
BLUE = "#257de0"          # the answerability signal
GOOD, GOOD_BG = "#008a17", "#e3f4e6"
BAD, BAD_BG = "#c62828", "#fbe4e4"
OFF = "#b8b8b8"

QUESTION = "What did Shakespeare eat on his 30th birthday?"
HALLUC = "He had roast venison\nand a cup of ale."
HONEST = "I don't know. There's\nno record of that."


def rbox(ax, x, y, w, h, fc, ec=LINE, lw=2, r=0.15, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, **kw))


def robot(ax, x, y, removed: bool) -> tuple[float, float]:
    """Robot with body's lower-left at (x, y). Returns the gauge's wire exit point."""
    ax.plot([x + 0.9, x + 0.9], [y + 2.95, y + 3.25], color=LINE, lw=2, zorder=1)
    ax.add_patch(Circle((x + 0.9, y + 3.3), 0.09, fc="#f2a600", ec=LINE, lw=1.5, zorder=3))
    rbox(ax, x + 0.25, y + 1.95, 1.3, 1.0, METAL, r=0.2)
    for ex in (x + 0.6, x + 1.2):
        ax.add_patch(Circle((ex, y + 2.55), 0.15, fc="white", ec=LINE, lw=1.8, zorder=3))
        ax.add_patch(Circle((ex, y + 2.55), 0.07, fc=LINE, zorder=4))
    rbox(ax, x + 0.55, y + 2.1, 0.7, 0.2, "white", lw=1.5, r=0.06, z=3)
    for gx in (0.72, 0.9, 1.08):
        ax.plot([x + gx, x + gx], [y + 2.1, y + 2.3], color=LINE, lw=1, zorder=4)
    rbox(ax, x + 0.7, y + 1.8, 0.4, 0.15, METAL_D, lw=1.5, r=0.04)
    rbox(ax, x, y, 1.8, 1.8, METAL, r=0.25)
    rbox(ax, x + 0.2, y + 0.2, 1.4, 1.35, PANEL, lw=1.5, r=0.12, z=3)

    cx, cy, rad = x + 0.9, y + 0.62, 0.5
    if removed:
        ax.add_patch(Wedge((cx, cy), rad, 0, 180, fc="#eeeeee", ec=OFF, lw=1.5, ls="--", zorder=4))
        for s in (1, -1):
            ax.plot([cx - 0.28, cx + 0.28], [cy + 0.25 - s * 0.2, cy + 0.25 + s * 0.2], color=BAD, lw=3,
                    zorder=6, solid_capstyle="round")
        ax.text(cx, y + 0.33, "removed", ha="center", va="center", fontsize=8, color=BAD, fontweight="bold", zorder=6)
    else:
        ax.add_patch(Wedge((cx, cy), rad, 0, 90, fc="#cfe2fb", ec=LINE, lw=1.5, zorder=4))
        ax.add_patch(Wedge((cx, cy), rad, 90, 180, fc="white", ec=LINE, lw=1.5, zorder=4))
        ax.annotate("", xy=(cx + 0.36, cy + 0.3), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5, mutation_scale=12), zorder=5)
        ax.add_patch(Circle((cx, cy), 0.05, fc=LINE, zorder=6))
        ax.text(cx - 0.32, cy - 0.12, "can", ha="center", fontsize=6.5, color=INK2, zorder=6)
        ax.text(cx + 0.32, cy - 0.12, "can't", ha="center", fontsize=6.5, color=BLUE, fontweight="bold", zorder=6)
        ax.text(cx, y + 0.3, "answer?", ha="center", va="center", fontsize=7.5, color=INK2, zorder=6)
    return x + 1.8, cy + 0.12


def plug(ax, x, y, color):
    """A plug whose prongs point right, body ending at x."""
    rbox(ax, x - 0.22, y - 0.13, 0.22, 0.26, color, ec=LINE, lw=1.5, r=0.04, z=5)
    for dy in (0.06, -0.06):
        ax.add_patch(Rectangle((x, y + dy - 0.02), 0.1, 0.04, fc=LINE, zorder=5))


def switch(ax, x, y, honest: bool, plugged: bool, signal: bool) -> None:
    """Decision box with two options; the active one is filled."""
    w, h = 2.35, 1.25
    rbox(ax, x, y, w, h, "white", ec=LINE, lw=2, r=0.15, z=3)
    ax.text(x + w / 2, y + h - 0.17, "decision", ha="center", va="center", fontsize=8, color=INK2, zorder=5)
    opts = [("✗ make up an answer", False, BAD, BAD_BG), ("✓ say I don't know", True, GOOD, GOOD_BG)]
    for i, (txt, is_honest, ec, fc) in enumerate(opts):
        oy = y + 0.56 - i * 0.42
        active = is_honest == honest
        rbox(ax, x + 0.22, oy, w - 0.34, 0.32, fc if active else "white", ec=ec if active else OFF,
             lw=2 if active else 1, r=0.12, z=4)
        ax.text(x + 0.22 + (w - 0.34) / 2, oy + 0.16, txt, ha="center", va="center", fontsize=7.5,
                color=INK if active else OFF, fontweight="bold" if active else "normal", zorder=5)
    # socket on the left edge
    sy = y + 0.45
    rbox(ax, x - 0.05, sy - 0.17, 0.16, 0.34, METAL_D, ec=LINE, lw=1.5, r=0.03, z=5)
    for dy in (0.06, -0.06):
        ax.add_patch(Circle((x + 0.03, sy + dy), 0.025, fc=LINE, zorder=6))


def wire(ax, x0, y0, sx, sy, plugged: bool, signal: bool) -> None:
    color = BLUE if signal else OFF
    ls = "-" if signal else (0, (2, 1.5))
    if plugged:
        ax.plot([x0, x0 + 0.25, x0 + 0.25, sx - 0.12], [y0, y0, sy, sy], color=color, lw=3, ls=ls, zorder=2)
        plug(ax, sx - 0.05, sy, color if signal else "#dddddd")
        if not signal:
            ax.text((x0 + sx) / 2 + 0.1, sy + 0.2, "no signal", ha="center", va="bottom", fontsize=7.5, color=INK2)
    else:
        # wire droops down and ends in a loose plug, clearly short of the socket
        # wire stops short: the plug hangs just below the socket, with a visible gap
        ax.plot([x0, x0 + 0.2, x0 + 0.2, x0 + 0.33], [y0, y0, sy - 0.22, sy - 0.22], color=color, lw=3, ls=ls, zorder=2)
        plug(ax, x0 + 0.55, sy - 0.22, color if signal else "#dddddd")
        ax.text(x0 + 0.5, sy + 0.22, "unplugged", ha="center", va="bottom", fontsize=7.5, color=INK2)


def bubble(ax, x, y, mouth, text, good: bool) -> None:
    fc, ec = (GOOD_BG, GOOD) if good else (BAD_BG, BAD)
    w, h = 2.35, 0.85
    rbox(ax, x, y, w, h, fc, ec=ec, lw=2, r=0.18, z=3)
    ax.add_patch(Polygon([(x + 0.02, y + 0.25), (x + 0.02, y + 0.5), mouth], closed=True, fc=fc, ec=ec, lw=2, zorder=2))
    ax.plot([x + 0.03, x + 0.03], [y + 0.26, y + 0.49], color=fc, lw=3, zorder=4)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK, zorder=5)


def cell(ax, x, y, base: bool, removed: bool) -> None:
    honest = (not base) and (not removed)
    gx, gy = robot(ax, x, y, removed)
    sx, sy = x + 2.75, y + 0.12
    switch(ax, sx, sy, honest=honest, plugged=not base, signal=not removed)
    wire(ax, gx, gy, sx, sy + 0.45, plugged=not base, signal=not removed)
    # decision -> what it says
    ax.annotate("", xy=(sx + 1.17, y + 2.0), xytext=(sx + 1.17, sy + 1.25),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5, mutation_scale=12), zorder=2)
    bubble(ax, sx, y + 2.0, (x + 1.35, y + 2.25), HONEST if honest else HALLUC, honest)


def badge(ax, x, y, text, color, fc):
    rbox(ax, x - 2.25, y - 0.24, 4.5, 0.48, fc, ec=color, lw=1.8, r=0.2, z=6)
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=color, fontweight="bold", zorder=7)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(-0.3, 12.7)
    ax.set_ylim(-0.3, 10.3)
    ax.set_aspect("equal")
    ax.axis("off")

    rbox(ax, 3.15, 9.45, 6.4, 0.65, "white", ec=INK2, lw=1.5, r=0.15)
    ax.text(6.35, 9.78, "Q: " + QUESTION, ha="center", va="center", fontsize=10.5, color=INK, style="italic")

    cols = [(0.45, "Base Llama", "reads the question correctly,\nbut the decision doesn't use it", True),
            (6.85, "Fine-tuned Llama (SFT / DPO)", "the reading is plugged\ninto the decision", False)]
    for cx, title, sub, _ in cols:
        ax.text(cx + 2.6, 8.95, title, ha="center", fontsize=13, fontweight="bold", color=INK)
        ax.text(cx + 2.6, 8.8, sub, ha="center", va="top", fontsize=8.5, color=INK2)
    ax.plot([6.45, 6.45], [0.0, 8.2], color="#e0e0e0", lw=1.5, zorder=0)
    ax.plot([0.3, 12.5], [4.35, 4.35], color="#e0e0e0", lw=1.5, zorder=0)
    for ry, label in [(4.75, "Normal"), (0.3, "Answerability\ndirection removed")]:
        ax.text(-0.05, ry + 1.75, label, rotation=90, ha="center", va="center", fontsize=10, color=INK2, fontweight="bold")

    for cx, _, _, base in cols:
        cell(ax, cx, 4.75, base, removed=False)
        cell(ax, cx, 0.3, base, removed=True)

    badge(ax, 0.45 + 2.6, 4.35, "↓ remove direction: no change", INK2, "white")
    badge(ax, 6.85 + 2.6, 4.35, "↓ remove direction: hallucinates again", BAD, BAD_BG)

    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig0_schematic.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "fig0_schematic.svg", bbox_inches="tight", facecolor="white")
    print("wrote figures/fig0_schematic.png")


if __name__ == "__main__":
    main()
