#!/usr/bin/env python3
"""
Step 33: the drawn figures of docs/REPORT.md.

    python scripts/33_report_figures.py

Writes docs/figures/report_fig1_splice_site.png (what a splice site is), report_fig2_model.png
(letters -> tokens -> DNA model -> head -> probabilities, with the shapes),
report_fig3_jumps.png (the four jumps, as bars) and report_fig6_learning_curve.png (chr2 top-k
against the share of the train genes). Nothing is trained or scored (seconds, no GPU).

Every number in figure 3 is read from the results files when the script runs:
results/<run>_genes/genes.json (step 22) and results/v3_seeds/seeds.json (step 28). Figure 6 reads
results/<run>_valgenes/genes.json, results/lc_gene_shares/shares.json and the two step comparisons
in results/compare/. The shapes in
figure 2 are read from results/<run>/runs.json (step 21). Figure 1 shows the letters around
intron 1 of MAP1LC3A (chr20, + strand, GRCh38): the donor is letter 2,376 and the acceptor letter
2,676 of the 6,000-letter window of docs/DEBUG_WALKTHROUGH.md.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

PIPE = Path(__file__).resolve().parent.parent
RESULTS = PIPE / "results"
OUT = PIPE / "docs" / "figures"

# The colours of the other figures (scripts/30_training_curves.py): donors blue, acceptors orange.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, EXON = "#257de0", "#f47230", "#6b6a66"
DPI = 200

# Intron 1 of MAP1LC3A, in the gene's direction (see the docstring).
EXON1_END, INTRON_START = "GAGCTTCG", "GTGAGGCC"
INTRON_END, EXON2_START = "CTGTCCGCAG", "CCGACCGCTG"
INTRON_LETTERS = 2676 - 2376 - 1


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID})


def blank(figsize):
    fig = plt.figure(figsize=figsize, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(PIPE))


# ---------------------------------------------------------------- figure 1: what a splice site is
def fig_splice_site():
    fig, ax = blank((7.4, 3.8))
    exons = [(0.17, 0.31), (0.48, 0.60), (0.77, 0.93)]
    y, h = 0.765, 0.075

    ax.text(0.02, 0.955, "A gene in the DNA: exons (kept) with introns (cut out) between them",
            fontsize=9.5, fontweight="bold", va="center")
    ax.plot([0.10, 0.97], [y, y], color=EXON, lw=1.6, solid_capstyle="butt", zorder=1)
    for i, (a, b) in enumerate(exons):
        ax.add_patch(Rectangle((a, y - h / 2), b - a, h, color=EXON, zorder=2, lw=0))
        ax.text((a + b) / 2, y, f"exon {i + 1}", color="white", fontsize=8.5, ha="center",
                va="center", zorder=3)
    for i in range(2):
        ax.text((exons[i][1] + exons[i + 1][0]) / 2, y + 0.045, f"intron {i + 1}", fontsize=8.5,
                color=INK_2, ha="center", va="center")
    for i in range(2):                                   # donor: end of an exon; acceptor: start of the next
        ax.plot(exons[i][1], y - h / 2 - 0.03, marker="^", color=BLUE, ms=8, zorder=4)
        ax.plot(exons[i + 1][0], y - h / 2 - 0.03, marker="^", color=ORANGE, ms=8, zorder=4)
    ax.plot(0.032, 0.885, marker="^", color=BLUE, ms=8)
    ax.text(0.05, 0.885, "donor: the last letter of an exon", fontsize=8.5, va="center")
    ax.plot(0.432, 0.885, marker="^", color=ORANGE, ms=8)
    ax.text(0.45, 0.885, "acceptor: the first letter of the next exon", fontsize=8.5, va="center")

    # the letters around intron 1
    y2, dx, fs = 0.455, 0.0208, 10.5
    x0 = 0.5 - dx * (len(EXON1_END) + len(INTRON_START) + 4 + len(INTRON_END) + len(EXON2_START)) / 2
    pos, x = {}, x0

    def letters(text, key, exon):
        nonlocal x
        start = x
        if exon:
            ax.add_patch(Rectangle((x - dx * 0.5, y2 - 0.045), dx * len(text), 0.09, color="#e3e2de",
                                   lw=0, zorder=1))
        for ch in text:
            ax.text(x, y2, ch, fontsize=fs, family="DejaVu Sans Mono", ha="center", va="center",
                    zorder=3)
            x += dx
        pos[key] = (start, x - dx)

    letters(EXON1_END, "e1", True)
    letters(INTRON_START, "i1", False)
    ax.text(x + dx * 1.5, y2, "· · ·", fontsize=fs, ha="center", va="center", color=INK_2)
    x += dx * 4
    letters(INTRON_END, "i2", False)
    letters(EXON2_START, "e2", True)

    don, acc = pos["e1"][1], pos["e2"][0]
    for cx, col in ((don, BLUE), (acc, ORANGE)):         # the two labelled letters
        ax.add_patch(Rectangle((cx - dx * 0.5, y2 - 0.045), dx, 0.09, fill=False, ec=col, lw=2.2,
                               zorder=4))
    for (a, b), word in (((pos["i1"][0], pos["i1"][0] + dx), "GT"),
                         ((pos["i2"][1] - dx, pos["i2"][1]), "AG")):
        ax.plot([a - dx * 0.4, b + dx * 0.4], [y2 - 0.058, y2 - 0.058], color=INK, lw=1.4)
        ax.text((a + b) / 2, y2 - 0.095, word, fontsize=8.5, ha="center", va="center",
                fontweight="bold")
    ax.text((pos["e1"][0] + pos["e1"][1]) / 2, y2 + 0.082, "end of exon 1", fontsize=8.5,
            ha="center", color=INK_2)
    ax.text((pos["e2"][0] + pos["e2"][1]) / 2, y2 + 0.082, "start of exon 2", fontsize=8.5,
            ha="center", color=INK_2)
    ax.text((pos["i1"][0] + pos["i2"][1]) / 2, y2 + 0.082,
            f"intron 1 ({INTRON_LETTERS} letters): starts with GT, ends with AG", fontsize=8.5,
            ha="center", color=INK_2)
    ax.annotate("donor (label 2)", xy=(don, y2 - 0.05), xytext=(don - 0.02, y2 - 0.175),
                fontsize=8.5, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.4, shrinkA=2, shrinkB=1))
    ax.annotate("acceptor (label 1)", xy=(acc, y2 - 0.05), xytext=(acc + 0.02, y2 - 0.175),
                fontsize=8.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.4, shrinkA=2, shrinkB=1))
    for gx, lx in ((exons[0][1], don), (exons[1][0], acc)):      # zoom lines from the gene to the letters
        ax.plot([gx, lx], [y - h / 2 - 0.06, y2 + 0.125], color="#c9c8c3", lw=1.0, zorder=0)

    # after splicing
    y3, w = 0.095, 0.12
    ax.text(0.02, 0.19, "After splicing: the introns are gone, the exons are joined",
            fontsize=9.5, fontweight="bold", va="center")
    for i in range(3):
        ax.add_patch(Rectangle((0.17 + i * (w + 0.004), y3 - h / 2), w, h, color=EXON, lw=0))
        ax.text(0.17 + i * (w + 0.004) + w / 2, y3, f"exon {i + 1}", color="white", fontsize=8.5,
                ha="center", va="center")
    ax.add_patch(FancyArrowPatch((0.565, y3), (0.625, y3), arrowstyle="-|>", mutation_scale=11,
                                 color=INK_2, lw=1.2))
    ax.text(0.64, y3, "mRNA: the message the cell\nturns into a protein", fontsize=8.5,
            va="center", linespacing=1.35)
    save(fig, "report_fig1_splice_site.png")


# ---------------------------------------------------------------- figure 2: the model and its shapes
def fig_model():
    s50 = json.loads((RESULTS / "e3_lora6000" / "runs.json").read_text())["shapes"]
    s500 = json.loads((RESULTS / "v2_500m_lora6000" / "runs.json").read_text())["shapes"]
    hid50 = s50["backbone_out"].strip("()").split(",")[1].strip()       # numbers per token
    hid500 = s500["backbone_out"].strip("()").split(",")[1].strip()
    n_ids = s500["backbone_out"].strip("()").split(",")[0].strip()       # <cls> + the tokens
    n_let = s500["Y"].strip("(),")
    n_tok = int(n_ids) - 1

    fig, ax = blank((7.4, 2.85))
    boxes = [
        ("X: DNA letters", "GTCTTATGTCTC…", f"{int(n_let):,} letters", "#efeeea"),
        ("Tokens", "<cls> GTCTTA\nTGTCTC CCTATG …", f"{int(n_ids):,} token ids:\n<cls> + {n_tok:,}\ntokens of 6 letters", "#efeeea"),
        ("DNA model", "NT-v2 (a transformer\ntrained on genomes)", f"numbers per window:\n{int(n_ids):,} × {hid50} (50M)\n{int(n_ids):,} × {int(hid500):,} (500M)", "#d6e6fa"),
        ("Head", "MLP or U-Net", f"{int(n_let):,} × 3 scores", "#fde3d3"),
        ("Probabilities", "softmax per letter", f"{int(n_let):,} × 3\nP(none), P(acceptor),\nP(donor)", "#efeeea"),
    ]
    n, w, gap, y, h = len(boxes), 0.168, 0.030, 0.49, 0.26
    x0 = (1 - n * w - (n - 1) * gap) / 2
    for i, (title, sub, shape, fill) in enumerate(boxes):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc=fill, ec="none"))
        ax.text(x + w / 2, y + h * 0.70, title, fontsize=9.5, fontweight="bold", ha="center",
                va="center")
        ax.text(x + w / 2, y + h * 0.30, sub, fontsize=7.6, color=INK_2, ha="center", va="center",
                family="DejaVu Sans Mono" if i < 2 else "DejaVu Sans")
        ax.text(x + w / 2, y - 0.04, shape, fontsize=7.8, ha="center", va="top", linespacing=1.35)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.004, y + h / 2), (x + w + gap - 0.004, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=10, color=INK_2, lw=1.2))
    xb, xh = x0 + 2 * (w + gap), x0 + 3 * (w + gap)
    for x, text in ((xb, "frozen, or trained:\nLoRA or full fine-tuning"), (xh, "always trained")):
        ax.plot([x + 0.01, x + w - 0.01], [y + h + 0.035, y + h + 0.035], color=INK_2, lw=1.2)
        ax.text(x + w / 2, y + h + 0.06, text, fontsize=8, ha="center", va="bottom",
                linespacing=1.3)
    ax.text(0.5, 0.06,
            f"Training compares the {int(n_let):,} × 3 scores with Y, the {int(n_let):,} true labels "
            "(0 none, 1 acceptor, 2 donor): cross-entropy at every letter.",
            fontsize=8, color=INK_2, ha="center", va="center")
    save(fig, "report_fig2_model.png")


# ---------------------------------------------------------------- figure 3: the four jumps
def fig_jumps():
    def genes(run):
        s = json.loads((RESULTS / f"{run}_genes" / "genes.json").read_text())["summary"]["all test genes"]
        return s["donor"]["top_k"], s["acceptor"]["top_k"]

    seeds = json.loads((RESULTS / "v3_seeds" / "seeds.json").read_text())["recipes"]["lora"]["top_k"]
    steps = [
        ("600 letters\nMLP head\nNT-v2-50M frozen", genes("e1_ctx600")),
        ("6,000 letters", genes("e1_ctx6000")),
        ("U-Net head", genes("e2_unet6000")),
        ("LoRA", genes("e3_lora6000")),
        ("NT-v2-500M\n(mean of 3 seeds)", (seeds["donor"]["mean"], seeds["acceptor"]["mean"])),
    ]
    fig = plt.figure(figsize=(7.4, 3.5), facecolor=SURFACE)
    ax = fig.add_axes([0.075, 0.25, 0.905, 0.58])
    ax.set_facecolor(SURFACE)
    bw, sep = 0.24, 0.02
    for i, (_, (d, a)) in enumerate(steps):
        for v, col, off in ((d, BLUE, -(bw + sep) / 2), (a, ORANGE, (bw + sep) / 2)):
            ax.bar(i + off, v, width=bw, color=col, lw=0, zorder=2)
            ax.text(i + off, v + 0.018, f"{v:.3f}", fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([("" if i == 0 else "+ ") + s[0] for i, s in enumerate(steps)], fontsize=8.5,
                       color=INK, linespacing=1.3)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=8.5)
    ax.set_ylabel("Top-k on the 3,546 test genes", fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    fig.text(0.012, 0.955, "Each step keeps the one before and changes one thing", fontsize=10.5,
             fontweight="bold", va="center")
    for x, col, name in ((0.014, BLUE, "donors"), (0.105, ORANGE, "acceptors")):
        fig.patches.append(Rectangle((x, 0.862), 0.014, 0.03, color=col, lw=0, transform=fig.transFigure))
        fig.text(x + 0.02, 0.877, name, fontsize=8.5, va="center")
    save(fig, "report_fig3_jumps.png")


# ---------------------------------------------------------------- figure 6: the learning-curve test
def fig_learning_curve():
    shares = json.loads((RESULTS / "lc_gene_shares" / "shares.json").read_text())
    genes_of = {row["fraction"]: row["genes"] for row in shares["shares"].values()}
    genes_of[1.0] = shares["all"]["genes"]
    points = [(0.25, "lc25_500m_lora6000"), (0.5, "lc50_500m_lora6000"), (1.0, "i4_500m_lora6000")]
    summ = {f: json.loads((RESULTS / f"{run}_valgenes" / "genes.json").read_text())["summary"]["all validation genes"]
            for f, run in points}
    steps = [json.loads((RESULTS / "compare" / f"{b}_vs_{a}_val.json").read_text())
             for a, b in (("lc25_500m_lora6000", "lc50_500m_lora6000"), ("lc50_500m_lora6000", "i4_500m_lora6000"))]

    fig = plt.figure(figsize=(7.4, 2.9), facecolor=SURFACE)
    xs = [0, 1, 2]
    for j, (cls, col, name) in enumerate((("donor", BLUE, "Donors"), ("acceptor", ORANGE, "Acceptors"))):
        ax = fig.add_axes([0.085 + j * 0.465, 0.27, 0.40, 0.50])
        ax.set_facecolor(SURFACE)
        ys = [summ[f][cls]["top_k"] for f, _ in points]
        lo = [summ[f][cls]["ci95"][0] for f, _ in points]
        hi = [summ[f][cls]["ci95"][1] for f, _ in points]
        ax.vlines(xs, lo, hi, color=col, lw=1.4, alpha=0.55, zorder=2)
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, zorder=3,
                solid_capstyle="round")
        for x, y in zip(xs, ys):
            ax.text(x - 0.09, y + 0.0009, f"{y:.4f}", fontsize=8.5, ha="right", va="bottom")
        for i, st in enumerate(steps):                    # the paired gain of each doubling
            ax.text(i + 0.55, (ys[i] + ys[i + 1]) / 2 - 0.0042, f"{st[cls]['difference']:+.4f}",
                    fontsize=8, color=INK_2, ha="center", va="center")
        ax.set_xlim(-0.55, 2.35)
        ax.set_ylim(0.950, 0.978)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(f * 100)}%\n{genes_of[f]:,} genes" for f, _ in points], fontsize=8.5,
                           color=INK, linespacing=1.3)
        ax.set_yticks([0.95, 0.96, 0.97])
        ax.set_yticklabels(["0.95", "0.96", "0.97"] if j == 0 else ["", "", ""], fontsize=8.5)
        if j == 0:
            ax.set_ylabel("Top-k on the chr2 genes", fontsize=8.5)
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(INK_2)
        ax.set_title(name, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=6)
    fig.text(0.012, 0.945, "More train genes still help, and each doubling gives less", fontsize=10.5,
             fontweight="bold", va="center")
    fig.text(0.012, 0.055, "Final recipe, one seed for each point. Each step doubles the train genes.\n"
             "Bars: 95% interval over the 1,175 chr2 genes. Grey numbers: the paired gain of each step.",
             fontsize=7.8, color=INK_2, va="center", linespacing=1.4)
    save(fig, "report_fig6_learning_curve.png")


def main():
    style()
    fig_splice_site()
    fig_model()
    fig_jumps()
    fig_learning_curve()


if __name__ == "__main__":
    main()
