#!/usr/bin/env python3
"""
Step 32: the gene shares of the learning-curve test (docs/EXPERIMENTS.md, "Learning-curve
test"), counted on the train data. Nothing is trained and no model runs (CPU, about a minute).

    python scripts/32_gene_shares.py                 # shares 0.25 and 0.5 of the train genes, seed 0
    python scripts/32_gene_shares.py --seed 1        # the draw of seed 1, into results/lc_gene_shares_s1/
On the cluster, where the data is: hpc/submit.sh hpc/gene_shares.sbatch

The draw is made by step 21's own code (gene_share, what --train-gene-fraction runs), so these
are exactly the windows the runs train on: a seeded share of the train genes, each gene with
all its windows, and genes that share a window or letters drawn together.

Per share: genes, gene groups, windows, letters, donor and acceptor labels, the share of "none"
letters, and how many epochs one pass over the share takes.
Checks, each must be 0 or true:
  genes cut           genes with some windows in the share and some left out
  shared letters      letters of a kept window that are also in a window that is left out
  nested              the genes and the windows of a smaller share are inside every larger one

Outputs: results/lc_gene_shares/shares.json and report.md.
"""

import argparse
import importlib
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from phase1_common import GENOME_DIR, RESULTS_DIR, write_json_atomic

pp = importlib.import_module("21_per_position")          # gene_share: the runs' own draw
sizes = importlib.import_module("31_dataset_sizes")      # read_labels, count
OUT = "lc_gene_shares"                            # seed 0; another seed: lc_gene_shares_s<seed>


def checks_of(d, w, keep):
    """Is the share made of whole genes, and does it share no letter with what is left out?"""
    kept = np.zeros(len(d["chrom"]), bool)
    kept[keep] = True
    total, inside = Counter(), Counter()
    for i, ids in enumerate(d["transcript_id"]):
        for t in ids.split(","):
            if t:
                total[t] += 1
                inside[t] += bool(kept[i])
    chrom, strand = np.array(d["chrom"]), np.array(d["strand"])
    start = np.array(d["start"], np.int64)
    order = np.lexsort((start, strand, chrom))
    a, b = order[:-1], order[1:]
    over = np.clip(start[a] + w - start[b], 0, None) * ((chrom[a] == chrom[b]) & (strand[a] == strand[b]))
    return {"genes_cut": sum(0 < inside[t] < total[t] for t in total),
            "letters_shared_with_left_out_windows": int(over[kept[a] != kept[b]].sum())}, \
        {t for t in total if inside[t]}


def main():
    ap = argparse.ArgumentParser(description="The gene shares of the learning-curve test.")
    ap.add_argument("--data", default="per_position_tiled6000_80_20")
    ap.add_argument("--shares", nargs="+", type=float, default=[0.25, 0.5])
    ap.add_argument("--seed", type=int, default=0, help="the runs' seed (configs: training.seed)")
    ap.add_argument("--epoch-bases", type=int, default=178_279_200,
                    help="training letters per epoch of the runs (configs: training.epoch_bases)")
    ap.add_argument("--out", help="folder in results/ (default: lc_gene_shares for seed 0, "
                                  "lc_gene_shares_s<seed> for another seed)")
    args = ap.parse_args()
    out = RESULTS_DIR / (args.out or (OUT if args.seed == 0 else f"{OUT}_s{args.seed}"))
    if (out / "shares.json").exists() and json.loads((out / "shares.json").read_text()).get("seed") != args.seed:
        raise SystemExit(f"{out} holds the count of another seed: give another --out")
    y, d = sizes.read_labels(GENOME_DIR / args.data / "train.parquet")
    w = y.shape[1]
    per_epoch = max(1, round(args.epoch_bases / w))
    shares, genes, windows = {}, {}, {}
    for f in sorted(args.shares):
        keep, info = pp.gene_share(d, w, f, args.seed)
        c = sizes.count(y[keep], {k: [v[i] for i in keep] for k, v in d.items()})
        chk, genes[f] = checks_of(d, w, keep)
        if c["genes"] != info["genes"] or c["windows"] != info["data_windows"]:
            raise SystemExit(f"share {f}: the draw's numbers and the count differ")
        windows[f] = set(keep.tolist())
        shares[str(f)] = {**info, **{k: c[k] for k in (
            "letters", "donors", "acceptors", "ignored", "none", "none_share", "windows_without_a_site",
            "different_donor_places", "different_acceptor_places")},
            "epochs_per_pass": c["windows"] / per_epoch, **chk}
        print(f"share {f}: {info['genes']:,} genes, {info['data_windows']:,} windows", flush=True)
    c = sizes.count(y, d)
    group, group_genes = pp.gene_groups(d, w)
    fs = sorted(args.shares)
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "command": "python scripts/32_gene_shares.py" + (f" --seed {args.seed}" if args.seed else ""),
           "out": f"results/{out.name}", "data": args.data, "seed": args.seed,
           "windows_per_epoch": per_epoch,
           "all": {"genes": c["genes"], "groups": len(group_genes), "data_windows": c["windows"],
                   "letters": c["letters"], "donors": c["donors"], "acceptors": c["acceptors"],
                   "none_share": c["none_share"], "epochs_per_pass": c["windows"] / per_epoch,
                   "groups_by_genes": dict(sorted(Counter(len(g) for g in group_genes).items()))},
           "shares": shares,
           "nested": all(genes[a] <= genes[b] and windows[a] <= windows[b]
                         for a, b in zip(fs[:-1], fs[1:]))}
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "shares.json", res)
    write_report(res, out)
    print(f"nested: {res['nested']}; wrote {out}")
    return 0


def write_report(res, out):
    a = res["all"]
    md = ["# Gene shares of the learning-curve test, counted on the train data", "",
          f"_Made by `{res['command']}` on {res['generated_utc'][:16].replace('T', ' ')} UTC; every "
          f"number is in `{res.get('out', 'results/' + OUT)}/shares.json`. No model ran._", "",
          f"A share is a seeded draw (seed {res['seed']}) of whole train genes of `{res['data']}`, "
          "each with all its windows, made by step 21's `gene_share` "
          "(`--train-gene-fraction`). Genes that share a window or letters are one group and are "
          "drawn together.", "",
          "| share of the train genes | genes | gene groups | windows | share of the windows | "
          "letters | donor labels | acceptor labels | share \"none\" | one pass over it |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r, groups in [(f"{100 * float(f):g}%", r, r["groups"]) for f, r in res["shares"].items()] \
            + [("100% (I4)", {**a, "genes": a["genes"]}, a["groups"])]:
        md.append(f"| {name} | {r['genes']:,} | {groups:,} | {r['data_windows']:,} | "
                  f"{100 * r['data_windows'] / a['data_windows']:.1f}% | {r['letters']:,} | "
                  f"{r['donors']:,} | {r['acceptors']:,} | {100 * r['none_share']:.3f}% | "
                  f"{r['epochs_per_pass']:.2f} epochs |")
    md += ["", f"An epoch is {res['windows_per_epoch']:,} windows in every run.", "",
           "Groups by the number of genes in them (all train genes): "
           + ", ".join(f"{n:,} with {k}" for k, n in a["groups_by_genes"].items()) + ".", "",
           "## Checks", ""]
    for f, r in res["shares"].items():
        md.append(f"- share {100 * float(f):g}%: genes cut (some windows in, some out): "
                  f"{r['genes_cut']}; letters of a kept window that are also in a left-out window: "
                  f"{r['letters_shared_with_left_out_windows']:,}.")
    md.append("- every smaller share is inside every larger one (genes and windows): "
              + ("yes" if res["nested"] else "NO") + ".")
    with open(out / "report.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
