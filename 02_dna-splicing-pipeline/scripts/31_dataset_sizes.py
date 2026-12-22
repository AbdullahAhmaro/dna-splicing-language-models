#!/usr/bin/env python3
"""
Step 31: the exact size of the data, counted from the data files and the genome
(docs/DATASET.md). Nothing is trained and no model runs (CPU, about one minute on the
cluster).

    python scripts/31_dataset_sizes.py
    python scripts/31_dataset_sizes.py --report-only     # rebuild report.md from sizes.json
On the cluster, where the data is: hpc/submit.sh hpc/dataset_sizes.sbatch

Table 1: the genes cut into back-to-back 6,000-letter windows (what the model trains on).
  train, validation   data/genome/<data>/train.parquet and val.parquet are read and counted.
  validation, early stopping
                      the windows step 21 draws from val.parquet (--val-bases, seed 0): the
                      3,200 windows that give the validation loss of every epoch.
  test                the dataset has no test windows: step 22 scores the test genes whole. So
                      the genes of the test chromosomes are cut here by the dataset's own code
                      (16_genome_dataset.build_per_position_tiled), counted, and NOT saved.
                      chr2 is cut again the same way: it must give val.parquet's numbers.
  Per split: genes, windows, letters, donor sites, acceptor sites, ignored letters, "none"
  letters and their share. donors + acceptors + ignored + none = letters.
  The windows of two neighbouring genes of one strand can overlap (each gene's windows start
  a little before it and end a little after it). So the script also counts the letters that
  are in two windows, and the donors and acceptors as different places in the genome.
Table 2: the genes as step 22 scores them (validation chr2; test chr1, chr3, chr20, chr21).
  Genes with an intron, genes scored (a gene with a letter other than A/C/G/T is skipped), scan
  windows (6,000 letters, one every 3,000), letters read (transcript + flank), letters scored
  (the transcript), donors, acceptors. These must equal the gene reports in results/.

Counting the test genes is not choosing on them: no model runs and nothing is scored.

Outputs: results/dataset_sizes/sizes.json and report.md.
"""

import argparse
import importlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from phase1_common import GENOME_DIR, RESULTS_DIR, write_json_atomic

gdata = importlib.import_module("16_genome_dataset")     # read the data, cut the genes
g22 = importlib.import_module("22_per_position_genes")   # rec_of, TEST_CHROMS, VAL_CHROMS
sg = g22.sg                                               # gene_frame
IGNORE = gdata.PP_IGNORE
OUT = RESULTS_DIR / "dataset_sizes"


COLUMNS = ("transcript_id", "chrom", "start", "strand")   # of each window, next to its labels


def read_labels(path):
    """A split's labels (windows, letters) int8 and, per window, its transcripts, chromosome,
    first genome position and strand."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["labels", *COLUMNS])
    lab = t.column("labels").combine_chunks()
    y = lab.flatten().to_numpy(zero_copy_only=False).astype(np.int8).reshape(-1, lab.type.list_size)
    return y, {k: t.column(k).to_pylist() for k in COLUMNS}


def count(y, d):
    """The numbers of table 1 for one set of windows (d: the windows' COLUMNS)."""
    n, w = y.shape
    c = {name: int((y == v).sum()) for name, v in (("none", 0), ("acceptors", 1), ("donors", 2),
                                                    ("ignored", IGNORE))}
    if sum(c.values()) != n * w:
        raise SystemExit("a label other than 0, 1, 2 or -100")
    chrom, strand = np.array(d["chrom"]), np.array(d["strand"])
    start = np.array(d["start"], np.int64)
    twice = 0                    # letters of one strand that two windows cover
    for ch in set(d["chrom"]):
        for s in "+-":
            st = np.sort(start[(chrom == ch) & (strand == s)])
            twice += int(np.clip(st[:-1] + w - st[1:], 0, None).sum())
    places = {}                  # a site's place in the genome: a - strand window is read backwards
    for name, v in (("donors", 2), ("acceptors", 1)):
        wi, bi = np.nonzero(y == v)
        pos = np.where(strand[wi] == "+", start[wi] + bi, start[wi] + w - 1 - bi)
        places[name] = len(set(zip(chrom[wi].tolist(), strand[wi].tolist(), pos.tolist())))
    return {"chromosomes": sorted(set(d["chrom"]), key=gdata.CHROMS.index),
            "genes": len({t for ts in d["transcript_id"] for t in ts.split(",") if t}),
            "windows": int(n), "letters_per_window": int(w), "letters": int(n * w),
            "donors": c["donors"], "acceptors": c["acceptors"], "ignored": c["ignored"],
            "none": c["none"], "none_share": c["none"] / (n * w),
            "windows_without_a_site": int((((y == 1) | (y == 2)).sum(1) == 0).sum()),
            "letters_in_two_windows": twice, "different_donor_places": places["donors"],
            "different_acceptor_places": places["acceptors"]}


def scored_genes(chroms, w):
    """The numbers of table 2: the genes of these chromosomes as step 22 reads and scores them
    (its rec_of and 21_per_position.scan_gene's windows), without the model."""
    mane = [t for t in gdata.parse_mane() if t["chrom"] in chroms and len(t["exons"]) >= 2]
    r = {"chromosomes": chroms, "genes_with_an_intron": len(mane), "genes_scored": 0,
         "skipped_off_chromosome": 0, "skipped_not_ACGT": 0, "scan_windows": 0,
         "letters_read": 0, "letters_scored": 0, "donors": 0, "acceptors": 0}
    for c in chroms:
        seq = gdata.load_chrom(c)
        for t in (t for t in mane if t["chrom"] == c):
            rec = g22.rec_of(t, seq, w)
            if rec is None:
                r["skipped_off_chromosome"] += 1
                continue
            if not set(rec["seq_plus"]) <= set("ACGT"):
                r["skipped_not_ACGT"] += 1
                continue
            fr = sg.gene_frame(rec)
            n, (b0, b1) = len(fr["seq"]), fr["transcript_span"]
            starts = list(range(0, n - w + 1, w // 2))     # as scan_gene
            r["scan_windows"] += len(starts) + (starts[-1] != n - w)
            r["genes_scored"] += 1
            r["letters_read"] += n
            r["letters_scored"] += b1 - b0
            r["donors"] += len(fr["donors"])
            r["acceptors"] += len(fr["acceptors"])
        del seq
    r["none_share_of_scored_letters"] = 1 - (r["donors"] + r["acceptors"]) / r["letters_scored"]
    return r


def same_as_report(mine, folder):
    """Table 2 against a gene report of step 22 in results/ (None if it is not there)."""
    path = RESULTS_DIR / folder / "genes.json"
    if not path.exists():
        return None
    g = json.loads(path.read_text())
    theirs = {"genes_scored": g["genes_scored"], "scan_windows": g["windows"],
              "letters_scored": sum(r["scored_bases"] for r in g["genes"]),
              "donors": sum(r["donor"]["k"] for r in g["genes"]),
              "acceptors": sum(r["acceptor"]["k"] for r in g["genes"]),
              "skipped_not_ACGT": len(g["skipped"]["not_ACGT"])}
    return {"report": f"results/{folder}/genes.json", "report_window": g["window"],
            "same": all(mine[k] == v for k, v in theirs.items()),
            "differences": {k: [mine[k], v] for k, v in theirs.items() if mine[k] != v}}


def main():
    ap = argparse.ArgumentParser(description="Exact sizes of the per-position data.")
    ap.add_argument("--data", default="per_position_tiled6000_80_20")
    ap.add_argument("--val-bases", type=int, default=19_197_600,
                    help="validation letters of the runs (configs: training.val_bases)")
    ap.add_argument("--seed", type=int, default=0, help="the runs' seed (configs: training.seed)")
    ap.add_argument("--val-report", default="i4_500m_lora6000_valgenes")
    ap.add_argument("--test-report", default="v2_500m_lora6000_genes")
    ap.add_argument("--run", default="v2_500m_lora6000", help="a run to compare the counts with")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild report.md from sizes.json (no data needed)")
    args = ap.parse_args()
    if args.report_only:
        write_report(json.loads((OUT / "sizes.json").read_text()))
        print(f"wrote {OUT / 'report.md'}")
        return 0
    t0 = time.time()
    folder = GENOME_DIR / args.data
    test, val = g22.TEST_CHROMS, g22.VAL_CHROMS

    tiled, w = {}, None
    for sp in ("train", "val"):
        y, d = read_labels(folder / f"{sp}.parquet")
        w = y.shape[1]
        tiled[sp] = count(y, d)
        print(f"{sp}: {tiled[sp]['windows']:,} windows read ({time.time() - t0:.0f}s)", flush=True)
        if sp == "val":   # the windows step 21 keeps for the validation loss of every epoch
            keep = np.sort(np.random.default_rng([args.seed, 7]).choice(
                len(y), max(1, round(args.val_bases / w)), replace=False))
            tiled["val_early_stopping"] = count(y[keep], {k: [v[i] for i in keep] for k, v in d.items()})
        del y
    print("cutting the test chromosomes and chr2 as the dataset was cut (nothing is saved) ...",
          flush=True)
    rows, _ = gdata.build_per_position_tiled({"test": test, "val": val}, w, only=test + val)
    again = {}
    for sp in ("test", "val"):
        again[sp] = count(np.stack([r["labels"] for r in rows[sp]]),
                          {k: [r[k] for r in rows[sp]] for k in COLUMNS})
    del rows
    tiled["test"] = again["test"]

    genes = {"val": scored_genes(val, w), "test": scored_genes(test, w)}
    checks = {"chr2_cut_again_equals_val_parquet": again["val"] == tiled["val"],
              "validation_genes_vs_report": same_as_report(genes["val"], args.val_report),
              "test_genes_vs_report": same_as_report(genes["test"], args.test_report)}
    run = RESULTS_DIR / args.run / "runs.json"
    if run.exists():    # step 21 counted its own windows when it loaded them
        c = json.loads(run.read_text())["counts"]
        mine = {"train": tiled["train"], "val": tiled["val_early_stopping"]}
        checks[f"counts_in_results/{args.run}/runs.json"] = all(
            c[sp][theirs] == mine[sp][ours] for sp in mine for theirs, ours in (
                ("windows", "windows"), ("none", "none"), ("acceptor", "acceptors"),
                ("donor", "donors"), ("ignore", "ignored")))
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "command": "python scripts/31_dataset_sizes.py", "data": args.data,
           "val_bases": args.val_bases, "seed": args.seed, "tiled_windows": tiled,
           "scored_genes": genes, "checks": checks, "seconds": round(time.time() - t0, 1)}
    write_json_atomic(OUT / "sizes.json", res)
    write_report(res)
    print(f"checks: {json.dumps(checks)}")
    print(f"wrote {OUT} ({res['seconds']:.0f}s)")
    return 0


def write_report(res):
    t, g = res["tiled_windows"], res["scored_genes"]
    w = t["train"]["letters_per_window"]
    names = {"train": "train", "val": "validation (chr2), all windows",
             "val_early_stopping": "validation (chr2), the windows of early stopping",
             "test": "test (chr1, chr3, chr20, chr21), cut the same way, not saved"}
    md = [f"# Dataset sizes of `{res['data']}`, counted from the data", "",
          f"_Made by `{res['command']}` on {res['generated_utc'][:16].replace('T', ' ')} UTC; "
          "every number is in `results/dataset_sizes/sizes.json`. No model ran._", "",
          f"## Table 1: the genes cut into back-to-back {w:,}-letter windows", "",
          f"| split | genes | {w:,}-letter windows | letters | donor sites | acceptor sites | "
          "ignored letters | \"none\" letters | share \"none\" |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sp in ("train", "val", "val_early_stopping", "test"):
        r = t[sp]
        md.append(f"| {names[sp]} | {r['genes']:,} | {r['windows']:,} | {r['letters']:,} | "
                  f"{r['donors']:,} | {r['acceptors']:,} | {r['ignored']:,} | {r['none']:,} | "
                  f"{100 * r['none_share']:.3f}% |")
    md += ["", "donors + acceptors + ignored + none = letters. Ignored = a splice site of another "
           "GENCODE transcript (or of the other strand) and the letters within 2 of it: they are "
           "left out of the loss and of the scores.", "",
           "The windows of two neighbouring genes of one strand can overlap, so some letters and "
           "sites are in two windows:", "",
           "| split | letters in two windows | share of the letters | donor sites as different "
           "places in the genome | acceptor sites as different places |", "|---|---:|---:|---:|---:|"]
    for sp in ("train", "val", "val_early_stopping", "test"):
        r = t[sp]
        if "letters_in_two_windows" in r:
            md.append(f"| {names[sp]} | {r['letters_in_two_windows']:,} | "
                      f"{100 * r['letters_in_two_windows'] / r['letters']:.2f}% | "
                      f"{r['different_donor_places']:,} | {r['different_acceptor_places']:,} |")
    md += ["",
           "## Table 2: the genes as step 22 scores them", "",
           f"| split | genes with an intron | genes scored | skipped (a letter other than A/C/G/T) | "
           f"scan windows ({w:,} letters, one every {w // 2:,}) | letters read | letters scored | "
           "donor sites | acceptor sites | share \"none\" of the scored letters |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sp, name in (("val", "validation (chr2)"), ("test", "test (chr1, chr3, chr20, chr21)")):
        r = g[sp]
        md.append(f"| {name} | {r['genes_with_an_intron']:,} | {r['genes_scored']:,} | "
                  f"{r['skipped_not_ACGT'] + r['skipped_off_chromosome']:,} | {r['scan_windows']:,} | "
                  f"{r['letters_read']:,} | {r['letters_scored']:,} | {r['donors']:,} | "
                  f"{r['acceptors']:,} | {100 * r['none_share_of_scored_letters']:.3f}% |")
    md += ["", "Letters read = transcript plus flank (1,000 on each side, more for a gene shorter "
           "than one window). Letters scored = the transcript. Each letter is read in two scan "
           "windows and taken from the one where it is nearer the middle.", "", "## Checks", ""]
    names = {"chr2_cut_again_equals_val_parquet":
             "chr2 cut again by the dataset's code against `val.parquet` (every number of table 1)",
             "validation_genes_vs_report": "table 2, validation genes, against the gene report",
             "test_genes_vs_report": "table 2, test genes, against the gene report"}
    for k, v in res["checks"].items():
        if k.startswith("counts_in_"):   # step 21's own counts of the windows it loaded
            name = (f"table 1, train and early-stopping rows, against `counts` in "
                    f"`{k[len('counts_in_'):]}`")
        else:
            name = names.get(k, k)
        if isinstance(v, dict):
            md.append(f"- {name}: " + ("the same" if v["same"] else
                      f"DIFFERENT {v['differences']}") + f" (`{v['report']}`).")
        else:
            md.append(f"- {name}: " + {True: "the same", False: "DIFFERENT",
                                       None: "report not found"}[v] + ".")
    with open(OUT / "report.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
