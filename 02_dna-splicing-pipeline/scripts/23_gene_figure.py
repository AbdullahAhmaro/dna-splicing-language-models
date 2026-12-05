#!/usr/bin/env python3
"""
Step 23: one gene, scored by several trained per-position models, as one figure (for reports).

    python scripts/23_gene_figure.py --gene ZNF512B \
        --runs per_position_80_20/per_position=E0 per_position_tiled6000_80_20/e2_unet6000=E2
On the cluster: hpc/submit.sh hpc/gene_figure.sbatch [the same arguments]

The gene is one of the 15 genes of results/position_scan.json, built exactly as step 21 builds
it (GENCODE exons of its canonical transcript, 1,000 letters of flank). Each run's head (any DNA
model; data/emb/<model>/<data>/<run>/head.pt) scans the gene exactly as step 21 does
(21_per_position.scan_gene), and its top-k picks are found exactly as step 21 counts them, so
the "found" numbers in the figure equal that run's report. Nothing is trained.

Outputs: results/figures/gene_<GENE>.png and gene_<GENE>.json (hits and picks per run).
"""

import argparse
import importlib
import json
from datetime import datetime, timezone

import numpy as np

from phase1_common import EMB_DIR, RESULTS_DIR, write_json_atomic

pp = importlib.import_module("21_per_position")
sg, rep = pp.sg, pp.rep
GRID, MUTED = "#e6e5e1", "#d9d8d3"


def find_head(spec):
    found = sorted(EMB_DIR.glob(f"*/{spec}/head.pt"))
    if len(found) != 1:
        raise SystemExit(f"{spec}: expected one head.pt under data/emb/*/, found {len(found)}")
    return found[0]


def scan_run(spec, seq, torch, nn, dev):
    """(L, 3) probabilities along the gene from the head of data/run `spec`, and a short name."""
    from transformers import AutoTokenizer
    ck = torch.load(find_head(spec), map_location=dev)
    pp.use_model(pp.model_key(ck.get("model", pp.MODEL)))
    tok = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
    lora = ck.get("lora") or {}
    bb = pp.Backbone(torch, dev, ck.get("finetune", "none"), lora.get("rank", 8),
                     lora.get("alpha", 16), ck.get("amp", "fp32") == "bf16")
    bb.load_state(ck.get("backbone"))
    head = pp.build_head(torch, nn, ck.get("head", "mlp"), bb.dim).to(dev)
    head.load_state_dict(ck["state_dict"])
    W = ck.get("window", pp.WINDOW)
    sc, n_win = pp.scan_gene(seq, head, bb, tok, torch, W)
    desc = (f"{pp.MODEL_NAME}, {W:,}-letter windows, "
            + pp.HEAD_NAMES[ck.get("head", "mlp")]
            + ("" if ck.get("finetune", "none") == "none" else f", {ck['finetune']} fine-tuned"))
    del bb, head
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return sc, n_win, desc


def picks_of(sc, fr):
    b0, b1 = fr["transcript_span"]
    units = np.arange(len(sc))
    out = {}
    for c in pp.COL:
        sites = fr[f"{c}s"]
        s_u, lo, hi = rep.unit_table(sc[:, pp.COL[c]], units, b0, b1)
        hits, picks, _ = rep.top_k(s_u, lo, hi, sites, len(sites))
        free, flags = set(sites), []
        for pl, ph in picks:                    # which picks found a site (as 22's matched)
            near = [s for s in free if pl - rep.TOL <= s <= ph + rep.TOL]
            if near:
                free.discard(min(near, key=lambda s: min(abs(s - pl), abs(s - ph))))
            flags.append(bool(near))
        out[c] = {"k": len(sites), "hits": int(hits),
                  "picks": [{"base": int(pl), "found": f} for (pl, _), f in zip(picks, flags)]}
    return out


def draw(gene, fr, runs, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b0, b1 = fr["transcript_span"]
    kb = lambda b: (np.asarray(b) - b0) / 1000          # noqa: E731
    n = len(runs)
    fig, axes = plt.subplots(n + 1, 1, figsize=(11, 1.6 + 2.1 * n), facecolor=pp.SURFACE,
                             sharex=True, gridspec_kw={"height_ratios": [0.35] + [1] * n})
    gax = axes[0]                                       # the gene: exons as boxes on a line
    gax.plot(kb([b0, b1 - 1]), [0, 0], color=pp.INK2, lw=1)
    for a, b in fr["exon_spans"]:
        a, b = max(a, b0), min(b, b1 - 1)
        if b >= a:
            gax.add_patch(plt.Rectangle((kb(a), -0.5), max(kb(b) - kb(a), 0.02), 1.0,
                                        color=pp.INK2, lw=0))
    gax.set_ylim(-0.8, 0.8)
    gax.set_yticks([])
    gax.set_title(f"{gene}: exons (boxes) of the MANE transcript, {len(fr['donors'])} donors, "
                  f"{len(fr['acceptors'])} acceptors", loc="left", fontsize=9.5, color=pp.INK, pad=4)
    # inside each panel: true sites (triangles) along the top, wrong top-k picks (x) along the
    # bottom, so nothing is drawn outside the panel
    for ax, r in zip(axes[1:], runs):
        sc = r["scores"]
        x = kb(np.arange(b0, b1))
        for c, col in (("donor", pp.DONOR_C), ("acceptor", pp.ACC_C)):
            ax.plot(x, sc[b0:b1, pp.COL[c]], color=col, lw=1.1,
                    label=f"P({c})" if ax is axes[1] else None, zorder=3)
            sites = fr[f"{c}s"]
            ax.plot(kb(sites), np.full(len(sites), 1.17), "v", ms=5, color=col, zorder=4,
                    label=f"true {c}" if ax is axes[1] else None)
            wrong = [p["base"] for p in r["picks"][c]["picks"] if not p["found"]]
            ax.plot(kb(wrong), np.full(len(wrong), -0.13), "x", ms=6, mew=1.6, color=col, zorder=4,
                    label=f"wrong {c} pick" if ax is axes[1] else None)
        h = r["picks"]
        ax.set_title(f"{r['label']}  ({r['desc']}):  found {h['donor']['hits']} of {h['donor']['k']} "
                     f"donors, {h['acceptor']['hits']} of {h['acceptor']['k']} acceptors",
                     loc="left", fontsize=9.5, color=pp.INK, pad=4)
        ax.set_ylim(-0.25, 1.27)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("probability", fontsize=8.5, color=pp.INK2)
    for ax in axes:
        ax.set_facecolor(pp.SURFACE)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, colors=pp.INK2, labelsize=8.5)
    for ax in axes[1:]:
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    axes[-1].set_xlim(kb(b0) - 0.05, kb(b1 - 1) + 0.05)
    axes[-1].set_xlabel("position along the transcript, in thousands of letters (gene direction)",
                        fontsize=9, color=pp.INK2)
    hs, ls = axes[1].get_legend_handles_labels()       # one legend for all panels, at the bottom
    fig.legend(hs, ls, frameon=False, loc="lower center", ncol=6, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{gene}: where each model puts donors and acceptors (top-k picks, k = true sites)",
                 x=0.01, ha="left", fontsize=11, color=pp.INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.8)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=150, facecolor=pp.SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="One gene, several per-position models, one figure.")
    ap.add_argument("--gene", default="ZNF512B", help="one of the 15 genes of position_scan.json")
    ap.add_argument("--runs", nargs="+", required=True, metavar="DATA/RUN=LABEL")
    args = ap.parse_args()

    import torch
    from torch import nn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ps = json.loads((pp.ROOT / "results" / "position_scan.json").read_text())["genes"]
    if args.gene not in ps:
        raise SystemExit(f"{args.gene}: not one of {', '.join(ps)}")
    fr = sg.gene_frame(pp.gene_records({args.gene: ps[args.gene]})[args.gene])
    runs = []
    for spec in args.runs:
        path, _, label = spec.partition("=")
        sc, n_win, desc = scan_run(path, fr["seq"], torch, nn, dev)
        pk = picks_of(sc, fr)
        runs.append({"run": path, "label": label or path, "desc": desc, "windows": n_win,
                     "scores": sc, "picks": pk})
        print(f"{label or path}: {desc}; donors {pk['donor']['hits']}/{pk['donor']['k']}, "
              f"acceptors {pk['acceptor']['hits']}/{pk['acceptor']['k']}", flush=True)
    out = RESULTS_DIR / "figures"
    png = out / f"gene_{args.gene}.png"
    draw(args.gene, fr, runs, png)
    write_json_atomic(out / f"gene_{args.gene}.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gene": args.gene, "transcript": ps[args.gene]["transcript_id"],
        "scored_bases": int(fr["transcript_span"][1] - fr["transcript_span"][0]),
        "figure": pp.rel(png),
        "runs": [{k: v for k, v in r.items() if k != "scores"} for r in runs]})
    print(f"wrote {pp.rel(png)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
