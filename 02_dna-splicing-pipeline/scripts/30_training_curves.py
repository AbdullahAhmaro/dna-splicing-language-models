#!/usr/bin/env python3
"""
Step 30: the training curves of every per-position run (step 21), from the numbers the runs
saved. Nothing is trained and no model runs (seconds, no GPU, works on the laptop).

    python scripts/30_training_curves.py                        # every run in results/
    python scripts/30_training_curves.py --runs i4_500m_lora6000 v2_500m_lora6000
    python scripts/30_training_curves.py --verify-checkpoints   # also compare with every head.pt

Where the numbers come from. Step 21 keeps one row per epoch (its list `hist`) and saves the
same list twice: in results/<run>/runs.json ("history", in git) and in the run's checkpoint
data/emb/<model>/<data>/<run>/head.pt ("history", on the cluster only). This script reads
runs.json, so it needs no checkpoint. --verify-checkpoints loads every head.pt it finds and
checks that the two lists are equal.

One row per epoch holds:
  epoch                 1, 2, ...
  train_loss            mean loss over the letters trained on in this epoch, measured WHILE the
                        weights change (dropout on)
  val_loss              loss on the validation windows after the epoch (dropout off)
  val_top_k_donor       top-k on the validation windows after the epoch (step 21's
  val_top_k_acceptor    topk_windows: k = the true sites of the class in all validation windows;
                        the k letters with the highest probability; the share that are true)
  seconds               time the epoch took
Losses are saved with 5 decimals in runs before 22 Dec 2026 (7 after), so low losses move in
visible steps. Runs from 22 Dec 2026 on also hold (step 21 --train-sample-bases):
  train_sample_loss, train_sample_top_k_donor, train_sample_top_k_acceptor
                        the same loss and top-k on a fixed sample of training windows, after the
                        epoch (dropout off): they compare straight with the validation numbers
Older runs have no train top-k: it was never measured. This script does not measure it (that
would need the model of every epoch, and only the kept epoch's weights were saved).

Validation = the validation windows of chr2 that step 21 used for early stopping. No test window
and no test gene is read. The top-k here is over windows; the reports' top-k is per gene (step 22).

Outputs: results/figures/curves/<run>.png (left: loss per epoch; right: top-k per epoch; dashed
line = the epoch whose weights were kept) and README.md (one row per run, the same numbers).
"""

import argparse
import json
import math

import numpy as np

from phase1_common import EMB_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "figures" / "curves"
NEEDED = ("epoch", "train_loss", "val_loss", "val_top_k_donor", "val_top_k_acceptor")
TRAINING = {"none": "frozen", "lora": "LoRA", "full": "all weights fine-tuned"}
HEADS = {"mlp": "MLP head", "mlp_big": "big MLP head", "unet": "U-Net head",
         "unet_letters": "letter-level U-Net head"}
# chart colours: the pair of phase1_common.save_loss_curve (colour = train or validation in both
# panels; donor / acceptor = line and marker shape)
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
TRAIN_C, VAL_C = "#2a78d6", "#eb6834"


def load_runs(names=None, smoke=False):
    """Every results/<run>/runs.json of step 21 that has per-epoch rows, as a list of dicts."""
    runs, skipped = [], []
    for path in sorted(RESULTS_DIR.glob("*/runs.json")):
        name = path.parent.name
        if names and name not in names:
            continue
        r = json.loads(path.read_text())
        hist = r.get("history")
        if not isinstance(hist, list) or "best_epoch" not in r:
            continue                                   # another script's runs.json
        if r.get("smoke") and not smoke:
            skipped.append((name, "smoke run"))
            continue
        if not hist or any(k not in hist[0] for k in NEEDED):
            skipped.append((name, "no epochs (the head was only scored, not trained)"))
            continue
        runs.append({"run": name, "history": hist, "best_epoch": r["best_epoch"], "info": r})
    return runs, skipped


def describe(r):
    """Title and subtitle of a run's figure, from its runs.json (older runs lack some fields:
    every run before E4 used NT-v2-50M, every run before E3 a frozen DNA model)."""
    model = r.get("dna_model") or "NT-v2-50M"
    training = TRAINING[r.get("finetune") or "none"]
    head = HEADS.get(r.get("head_kind") or "mlp", r.get("head_kind"))
    val = r.get("counts", {}).get("val", {})
    loss = "cross-entropy per letter"
    if r.get("focal_gamma"):
        loss = f"focal loss per letter (gamma {r['focal_gamma']:g})"
    if r.get("class_weight") and len(set(r["class_weight"])) > 1:
        loss += ", class weights " + ", ".join(f"{w:g}" for w in r["class_weight"])
    parts = [f"{r['window']:,}-letter windows" if r.get("window") else "600-letter windows"]
    if r.get("windows_per_epoch"):
        parts.append(f"{r['windows_per_epoch']:,} train windows per epoch")
    if val.get("windows"):
        parts.append("validation = " + ", ".join(val.get("chromosomes", ["chr2"]))
                     + f", {val['windows']:,} windows")
    parts.append(loss)
    start = (f"starts from the trained head of {r['init_head'].split('/')[-1]}"
             if r.get("init_head") else "starts from a new head")
    return f"{model}, {training} + {head}", " · ".join(parts), start


def draw(run, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, MultipleLocator

    h, kept, r = run["history"], run["best_epoch"], run["info"]
    ep = np.array([e["epoch"] for e in h])
    col = {k: np.array([e.get(k, np.nan) for e in h], float) for k in (
        "train_loss", "val_loss", "train_sample_loss", "val_top_k_donor", "val_top_k_acceptor",
        "train_sample_top_k_donor", "train_sample_top_k_acceptor")}
    has_sample = bool(np.isfinite(col["train_sample_top_k_donor"]).any())
    title, subtitle, start = describe(r)
    ms = 4.5 if len(ep) <= 30 else 0                   # many epochs: lines without dots
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), facecolor=SURFACE)

    def style(ax, ylabel, name, legend_rows):
        ax.set_facecolor(SURFACE)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlim(0.5, max(ep.max(), 2) + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(name, loc="left", fontsize=10.5, color=INK, fontweight="bold",
                     pad=9 + 15 * legend_rows)            # the legend sits under the title
        if kept in ep:                                  # the kept epoch: a reference line
            ax.axvline(kept, color=INK_2, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
            right = kept <= (1 + max(ep.max(), 2)) / 2  # label on the side with more room
            ax.annotate(f"kept: epoch {kept}", (kept, 1), xycoords=("data", "axes fraction"),
                        textcoords="offset points", xytext=(5 if right else -5, -2),
                        ha="left" if right else "right", va="top", fontsize=8.5, color=INK,
                        bbox={"boxstyle": "round,pad=0.25", "fc": SURFACE, "ec": "none",
                              "alpha": 0.9}, zorder=6)

    def line(ax, y, color, label, dash=None, marker="o"):
        ok = np.isfinite(y)
        ax.plot(ep[ok], y[ok], color=color, lw=2, ls=dash or "-", marker=marker if ms else None,
                ms=ms, markeredgecolor=SURFACE, markeredgewidth=1, solid_capstyle="round",
                solid_joinstyle="round", zorder=3, label=label)
        if kept in ep and ok[ep == kept][0]:            # a bigger dot at the kept epoch
            ax.plot([kept], y[ep == kept], marker=marker, ms=8.5, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)

    def legend(ax):
        leg = ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2,
                        fontsize=8.5, borderaxespad=0.2, handlelength=2.6, columnspacing=1.4)
        leg.set_in_layout(False)                        # the panel's size does not depend on it

    def headroom(ax):
        """Room above the curves for the 'kept' label, so it never covers a point."""
        lo, hi = ax.get_ylim()
        if ax.get_yscale() == "log":
            ax.set_ylim(lo, hi * (hi / lo) ** 0.14)
        else:
            ax.set_ylim(lo, hi + 0.14 * (hi - lo))

    ax = axes[0]
    style(ax, "Loss per letter", "Loss per epoch", 2 if has_sample else 1)
    line(ax, col["train_loss"], TRAIN_C, "train (during the epoch)")
    if has_sample:
        line(ax, col["train_sample_loss"], TRAIN_C, "train sample (after the epoch)",
             (0, (2, 1.6)), "s")
    line(ax, col["val_loss"], VAL_C, "validation (after the epoch)")
    losses = np.concatenate([col[k][np.isfinite(col[k])] for k in ("train_loss", "val_loss")])
    if losses.min() > 0 and losses.max() / losses.min() > 5:
        # one epoch far above the others (the first one, or a breakdown): a log axis keeps
        # the other epochs readable
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(), numticks=1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.5f}".rstrip("0")))
        ax.set_ylabel("Loss per letter (log scale)")
    else:
        # ticks at steps of 1, 2 or 5 units of a decimal place, never finer than the 5th
        # decimal, so two ticks never print the same 5-decimal label
        lo, hi = ax.get_ylim()
        step = max((hi - lo) / 7, 1e-5)
        mag = 10 ** math.floor(math.log10(step))
        step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= step * (1 - 1e-9))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.5f}"))
    headroom(ax)
    legend(ax)

    ax = axes[1]
    style(ax, "Top-k on the windows", "Top-k per epoch", 2 if has_sample else 1)
    if has_sample:
        line(ax, col["train_sample_top_k_donor"], TRAIN_C, "train sample, donors")
        line(ax, col["train_sample_top_k_acceptor"], TRAIN_C, "train sample, acceptors",
             (0, (2, 1.6)), "s")
    line(ax, col["val_top_k_donor"], VAL_C, "validation, donors")
    line(ax, col["val_top_k_acceptor"], VAL_C, "validation, acceptors", (0, (2, 1.6)), "s")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    step = np.diff(ax.get_yticks()).min() if len(ax.get_yticks()) > 1 else 0.01
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _, d=3 if step < 0.0095 else 2: f"{v:.{d}f}"))
    headroom(ax)
    legend(ax)
    if not has_sample:                                  # said next to the panel's title
        ax.annotate("train top-k: not measured in this run", (1, 1), xycoords="axes fraction",
                    textcoords="offset points", xytext=(0, 25), ha="right", va="bottom",
                    fontsize=8.5, color=INK_2)

    fig.text(0.012, 0.978, f"{run['run']}: {title}", ha="left", va="top", fontsize=12.5,
             fontweight="bold", color=INK)
    fig.text(0.012, 0.922, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2)
    fig.text(0.012, 0.886, f"{start} · dashed line = the epoch whose weights were kept (lowest "
             "validation loss) · validation windows only, no test data", ha="left", va="top",
             fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def table_row(run):
    """The run's numbers at the kept epoch and at the last epoch, for README.md."""
    h, kept = run["history"], run["best_epoch"]
    at = next((e for e in h if e["epoch"] == kept), None)
    last = h[-1]
    title = describe(run["info"])[0]

    def f(e, k, d=5):
        return "-" if e is None or e.get(k) is None else f"{e[k]:.{d}f}"
    return (f"| [{run['run']}]({run['run']}.png) | {title} | {len(h)} | {kept} | "
            f"{f(at, 'train_loss')} | {f(at, 'val_loss')} | {f(at, 'val_top_k_donor', 4)} | "
            f"{f(at, 'val_top_k_acceptor', 4)} | {f(last, 'train_loss')} | {f(last, 'val_loss')} | "
            f"{'yes' if 'train_sample_top_k_donor' in last else 'no'} |")


def verify_checkpoints(runs):
    """Is each run's history in head.pt the same list as in runs.json?"""
    import torch

    print("history in head.pt against runs.json:")
    for run in runs:
        files = sorted(EMB_DIR.glob(f"*/*/{run['run']}/head.pt"))
        if not files:
            print(f"  {run['run']:<26} no head.pt on this machine")
            continue
        ck = torch.load(files[0], map_location="cpu", weights_only=False)
        same = ck.get("history") == run["history"] and ck.get("best", {}).get("epoch") == run["best_epoch"]
        print(f"  {run['run']:<26} " + ("the same" if same else "DIFFERENT")
              + f" ({len(ck.get('history') or [])} epochs, kept {ck.get('best', {}).get('epoch')})")


def main():
    ap = argparse.ArgumentParser(description="Training curves of every per-position run.")
    ap.add_argument("--runs", nargs="+", help="only these runs (default: every run in results/)")
    ap.add_argument("--smoke", action="store_true", help="smoke runs too")
    ap.add_argument("--verify-checkpoints", action="store_true",
                    help="compare each run's history in head.pt with runs.json (needs torch)")
    args = ap.parse_args()
    runs, skipped = load_runs(args.runs, args.smoke)
    if not runs:
        raise SystemExit(f"no run with per-epoch rows in {RESULTS_DIR}")
    for run in runs:
        draw(run, OUT / f"{run['run']}.png")
        h = run["history"]
        print(f"  {run['run']:<26} {len(h):>3} epochs, kept {run['best_epoch']:>2}  ->  "
              f"figures/curves/{run['run']}.png")
    if not args.runs:                                   # the index covers every run
        md = ["# Training curves of the per-position runs", "",
              "_Made by `python scripts/30_training_curves.py` from the `history` list of every "
              "`results/<run>/runs.json` (the same list is in each run's checkpoint `head.pt`). "
              "Nothing was trained again._", "",
              "Each figure: loss per epoch (left) and top-k per epoch (right); the dashed line is "
              "the epoch whose weights were kept. Validation = the chr2 validation windows of "
              "step 21. No test data is used.", "",
              "- **train loss** is the mean over the epoch while the weights change (dropout on); "
              "**validation loss** is measured after the epoch (dropout off). So early on the "
              "validation loss can be below the train loss.",
              "- **Top-k** here is over all letters of the validation windows (step 21). The "
              "reports' top-k is per gene (step 22), so the two numbers differ a little.",
              "- **Train top-k** was not measured in runs before 22 Dec 2026 (last column).",
              "- Losses were saved with 5 decimals, so low losses move in steps.", "",
              "| run | model | epochs run | kept epoch | train loss (kept) | val loss (kept) | "
              "val top-k donors (kept) | val top-k acceptors (kept) | train loss (last) | "
              "val loss (last) | train top-k measured |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|"]
        md += [table_row(run) for run in runs]
        if skipped:
            md += ["", "No figure: " + "; ".join(f"`{n}` ({why})" for n, why in skipped) + "."]
        with open(OUT / "README.md", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(md) + "\n")
        print(f"wrote {len(runs)} figures and README.md in {OUT}")
    if args.verify_checkpoints:
        verify_checkpoints(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
