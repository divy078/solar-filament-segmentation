"""Draws Figure 1 (pipeline) and Figure 3 (effect sizes with 95% paired bootstrap intervals) of the paper,
sized for the Journal of Astrophysics and Astronomy: full page width (17.5 cm), Helvetica-type font, no text
smaller than 8 pt and no line thinner than 0.5 pt when printed at 100%.
The numbers in Figure 3 are copied from the experiment logs (Results Log / paper Table 3 and Section 6).
Output: a folder "paper_figures" next to this script (Figure_1.pdf, Figure_3.pdf + PNG previews).
CPU only, a few seconds.   Run:  python C:\\solar\\src\\figs.py"""
from pathlib import Path
import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8.5, "axes.linewidth": 0.6})
OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(exist_ok=True)
MIN_PT = 8          # smallest text size allowed by the journal


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------- Figure 1: pipeline (printed 6.7 in wide) ----------
fig, ax = plt.subplots(figsize=(6.7, 2.35))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 102); ax.set_ylim(0, 35); ax.axis("off")
INK, LINE = "#1f2328", "#57606a"


def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=LINE, lw=0.8))
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=9, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=MIN_PT, color=INK, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=LINE))


W, H, Y, GAP = 16.9, 22, 6, 4.2
xs = [0.6 + i * (W + GAP) for i in range(5)]
box(xs[0], Y, W, H, "Input", "GONG H\u03b1 image\n2048 \u00d7 2048 px\ngreyscale", "#eef2f6")
box(xs[1], Y, W, H, "Pre-processing", "resize to 1024 px\ndivide by median\ndisk brightness\nclip to 0\u20132.5,\nminus 1", "#eef2f6")
ax.add_patch(FancyBboxPatch((xs[2], Y - 3.4), W, H + 6.4, boxstyle="round,pad=0.3,rounding_size=1.0",
                            fc="#f4f6f8", ec=LINE, lw=0.8, ls="--"))
ax.text(xs[2] + W / 2, Y + H + 3.6, "Ensemble: 10 U-Nets", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
for yy, t in ((Y + 11.0, "ResNet-34"), (Y - 1.6, "EffNetV2-S")):
    ax.add_patch(FancyBboxPatch((xs[2] + 0.9, yy), W - 1.8, 9.4, boxstyle="round,pad=0.25,rounding_size=0.7",
                                fc="#dbe7f3", ec=LINE, lw=0.6))
    ax.text(xs[2] + W / 2, yy + 6.6, t + " U-Net", ha="center", va="center", fontsize=MIN_PT, fontweight="bold", color=INK)
    ax.text(xs[2] + W / 2, yy + 2.5, "5 folds, mirror avg.", ha="center", va="center", fontsize=MIN_PT, color=INK)
box(xs[3], Y, W, H, "Probability map", "mean of the\n2 groups\n(equal weight),\nenlarged to\n2048 px", "#eef2f6")
box(xs[4], Y, W, H, "Post-processing", "cut at 0.40\n8-connected blobs\nkeep: area \u2265 300 px\nmean prob. \u2265 0.80", "#e6f2e8")
for p, q in zip(xs[:-1], xs[1:]):
    arrow(p + W + 0.3, Y + H / 2, q - 0.3, Y + H / 2)
ax.text(xs[4] + W / 2, Y - 1.6, "one mask per filament", ha="center", va="top", fontsize=MIN_PT, color=INK, style="italic")
save(fig, "Figure_1")

# ---------- Figure 3: effect sizes with 95% intervals (printed about 6.8 in wide including labels) ----------
rows = [  # label, delta, lo, hi, group
    ("Longer training, ResNet-34 group alone", 0.0174, 0.0121, 0.0223, "a"),
    ("Longer training, ResNet-34 group in ensemble", 0.0088, 0.0049, 0.0125, "a"),
    ("Longer training, EffNetV2-S group alone", 0.0041, -0.0013, 0.0097, "a"),
    ("Ensemble (3 groups) vs ResNet-34 group alone", 0.0062, 0.0028, 0.0096, "a"),
    ("Final 10 models vs 15 models", 0.0008, -0.0031, 0.0047, "a"),
    ("Rule: cut-off 0.40 / area 300 vs 0.35 / 400", 0.0023, -0.0002, 0.0050, "a"),
    ("Rule: cut-off 0.30 vs 0.35", -0.0050, -0.0075, -0.0022, "a"),
    ("Rule: mean probability 0.75 vs 0.80", -0.0030, -0.0049, -0.0008, "a"),
    ("Joining blobs closer than 10 px", 0.0018, -0.0023, 0.0060, "a"),
    ("Add UNet++ member (fold 0)", 0.0008, -0.003, 0.005, "b"),
    ("Add Linknet member (fold 0)", -0.0044, -0.009, -0.0002, "b"),
    ("Add SegFormer member (fold 0)", -0.0081, -0.014, -0.002, "b"),
    ("Add FPN member (fold 0)", -0.0085, -0.015, -0.003, "b"),
]
fig, ax = plt.subplots(figsize=(5.35, 3.6))
n = len(rows)
for i, (lab, d, lo, hi, g) in enumerate(rows):
    y = n - 1 - i
    sig = lo > 0 or hi < 0
    col = ("#1a7f37" if d > 0 else "#cf222e") if sig else "#6e7781"
    ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="butt")
    ax.plot(d, y, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
ax.axvline(0, color="#57606a", lw=0.7)
ax.axhline(n - 1 - 8.5, color="#bfc5cc", lw=0.7, ls="--")
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
ax.set_xlabel("Change in PQ (95% paired bootstrap interval)", fontsize=9)
ax.tick_params(axis="both", labelsize=8.5, width=0.6)
ax.set_ylim(-0.7, n - 0.3)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.text(0.99, 0.02, "Rows above the dashed line: all 707 images\nRows below: fold 0, 144 images", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=MIN_PT, color="#57606a")
save(fig, "Figure_3")
print(f"figures saved in {OUT}")