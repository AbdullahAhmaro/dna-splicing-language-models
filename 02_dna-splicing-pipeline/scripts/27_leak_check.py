#!/usr/bin/env python3
"""
Verification V4: are some test genes near-copies of genes the model trained on? If so, part of
the test score could be memory, not skill. On the cluster (no GPU needed):

    hpc/submit.sh hpc/leak_check.sbatch          # prepare, minimap2, score (env "tools" for minimap2)
By hand:
    python scripts/27_leak_check.py prepare      # FASTA files in data/v4_leak/
    minimap2 -x map-ont -c -t 16 data/v4_leak/train_mrna.fa data/v4_leak/test_mrna.fa > data/v4_leak/mrna.paf
    minimap2 -x map-ont -c -t 16 data/v4_leak/train_region.fa data/v4_leak/test_region.fa > data/v4_leak/region.paf
    python scripts/27_leak_check.py score        # results/v4_leak/

Test genes: the 3,546 MANE genes of the test chromosomes (chr1, 3, 20, 21) that step 22 scores.
Training genes: every MANE Select transcript with an intron on the training chromosomes (chr4-19,
22, X, Y), the genes the training windows were cut from (plus 1,000 letters on each side, as the
windows). Validation (chr2) is not training and is left out.

Two comparisons, both with minimap2 -x map-ont -c (the preset OpenSpliceAI uses to find paralogs
between its training and test genes):
  mRNA     the spliced MANE transcript (exons joined, in the gene's direction): close paralogs
  region   the transcript's genome region, introns included: near-duplicate genes
A third search, MMseqs2 (nucleotide, more sensitive than minimap2) on the mRNAs, checks that
minimap2 misses no paralog near the 80% line.
A test gene is FLAGGED when one alignment to a training gene covers at least 80% of it with at
least 80% identity (OpenSpliceAI's thresholds; identity = matching letters / alignment length,
gaps included), in any of the three. The report also counts a looser rule (80% identity over 50%).

Then, for each run whose step-22 genes.json exists: top-k on all genes, on the genes NOT flagged,
and on the flagged genes alone, with step 22's pooled() (95% interval, 2,000 bootstrap samples of
genes). If the flagged genes score much higher than the rest, that would point to memory.

Outputs: results/v4_leak/leak.json, report.md, flagged_genes.tsv.
"""

import argparse
import importlib
import json
from datetime import datetime, timezone

import numpy as np

from phase1_common import DATA_DIR, RESULTS_DIR, write_json_atomic

pp = importlib.import_module("21_per_position")
g22 = importlib.import_module("22_per_position_genes")
gdata = pp.gdata

WORK = DATA_DIR / "v4_leak"
OUT = RESULTS_DIR / "v4_leak"
TRAIN_CHROMS = [f"chr{c}" for c in [*range(4, 20), 22, "X", "Y"]]
FLANK = 1000                                     # the training windows' flank around each gene
RULES = {"strict": (0.8, 0.8), "loose": (0.8, 0.5)}   # (identity, coverage of the test sequence)
RUNS = ["e4_500m_full6000", "e4_500m_unet6000", "e3_full6000", "e3_lora6000", "e2_unet6000",
        "per_position", "v2_500m_lora6000", "v1_spliceai"]
COMP = str.maketrans("ACGTN", "TGCAN")


def oriented(s, strand):
    return s if strand == 1 else s.translate(COMP)[::-1]


def mrna(t, seq):
    """The spliced transcript in its own direction: its exons joined."""
    return oriented("".join(seq[a - 1:b] for a, b in sorted(t["exons"])), t["strand"])


def region(t, seq, flank=0):
    return oriented(seq[max(t["start"] - flank, 1) - 1:t["end"] + flank], t["strand"])


def name(t):
    return f"{t['symbol']}|{t['transcript_id']}|{t['chrom']}"


def prepare():
    """FASTA files of the test and the training transcripts (mRNA and genome region)."""
    best = json.loads((RESULTS_DIR / "e4_500m_full6000_genes" / "genes.json").read_text())
    test_tx = {r["transcript"] for r in best["genes"]}
    mane = [t for t in gdata.parse_mane() if len(t["exons"]) >= 2]
    test = [t for t in mane if t["chrom"] in g22.TEST_CHROMS and t["transcript_id"] in test_tx]
    train = [t for t in mane if t["chrom"] in TRAIN_CHROMS]
    if len(test) != len(test_tx):
        raise SystemExit(f"{len(test):,} test transcripts found, step 22 scored {len(test_tx):,}")
    WORK.mkdir(parents=True, exist_ok=True)
    files = {f"{side}_{kind}": open(WORK / f"{side}_{kind}.fa", "w")
             for side in ("test", "train") for kind in ("mrna", "region")}
    sizes = {k: 0 for k in files}
    for c in gdata.CHROMS:
        side = "test" if c in g22.TEST_CHROMS else "train" if c in TRAIN_CHROMS else None
        txs = [t for t in (test if side == "test" else train) if t["chrom"] == c] if side else []
        if not txs:
            continue
        seq = gdata.load_chrom(c)
        for t in txs:
            for kind, s in (("mrna", mrna(t, seq)),
                            ("region", region(t, seq, FLANK if side == "train" else 0))):
                files[f"{side}_{kind}"].write(f">{name(t)}\n{s}\n")
                sizes[f"{side}_{kind}"] += len(s)
        print(f"  {c:<6} {len(txs):>5} {side} transcripts", flush=True)
        del seq
    for f in files.values():
        f.close()
    info = {"test_transcripts": len(test), "train_transcripts": len(train),
            "letters": sizes, "train_chromosomes": TRAIN_CHROMS, "train_flank": FLANK}
    write_json_atomic(WORK / "prepare.json", info)
    print(json.dumps(info))


def best_hits(paf):
    """For every test sequence: its alignments as (identity, coverage, target, ...), from a PAF
    file made with minimap2 -c (column 10 = matching letters, 11 = alignment length)."""
    hits = {}
    for line in open(paf):
        f = line.rstrip("\n").split("\t")
        qlen, qs, qe, nm, al = int(f[1]), int(f[2]), int(f[3]), int(f[9]), int(f[10])
        hits.setdefault(f[0], []).append({"identity": round(nm / al, 4),
                                          "coverage": round((qe - qs) / qlen, 4),
                                          "target": f[5], "aligned": qe - qs, "query_len": qlen})
    return hits


def mmseqs_hits(m8):
    """The same as best_hits, from MMseqs2's table (query, target, fident, qcov, alnlen, qlen)."""
    hits = {}
    for line in open(m8):
        q, t, fid, qcov, aln, qlen = line.rstrip("\n").split("\t")
        hits.setdefault(q, []).append({"identity": round(float(fid), 4), "coverage": round(float(qcov), 4),
                                       "target": t, "aligned": int(aln), "query_len": int(qlen)})
    return hits


def flagged(hits, rule):
    ident, cov = RULES[rule]
    return {q for q, hs in hits.items() if any(h["identity"] >= ident and h["coverage"] >= cov
                                                for h in hs)}


def top(hs):
    """The alignment that covers the most at 80% identity or more (else the most identical)."""
    good = [h for h in hs if h["identity"] >= 0.8]
    return max(good, key=lambda h: h["coverage"]) if good else max(hs, key=lambda h: h["identity"])


def score(minimap2_version, mmseqs_version):
    info = json.loads((WORK / "prepare.json").read_text())
    hits = {kind: best_hits(WORK / f"{kind}.paf") for kind in ("mrna", "region")}
    if (WORK / "mrna_mmseqs.m8").exists():
        hits["mrna_mmseqs"] = mmseqs_hits(WORK / "mrna_mmseqs.m8")
    flags = {rule: {kind: flagged(hits[kind], rule) for kind in hits} for rule in RULES}
    strict = set().union(*flags["strict"].values())
    tx_of = lambda q: q.split("|")[1]                                        # noqa: E731
    flag_tx = {tx_of(q) for q in strict}

    runs = {}
    for run in RUNS:
        p = RESULTS_DIR / (("per_position_genes" if run == "per_position" else f"{run}_genes")) / "genes.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())["genes"]
        rng = np.random.default_rng(0)                                         # as step 22
        sets = {"all test genes": rows,
                "not flagged": [r for r in rows if r["transcript"] not in flag_tx],
                "flagged": [r for r in rows if r["transcript"] in flag_tx]}
        runs[run] = {name: {cls: g22.pooled(rs, cls, rng) for cls in pp.COL}
                     for name, rs in sets.items() if rs}
    table = []
    for q in sorted(strict | set().union(*flags["loose"].values())):
        row = {"gene": q.split("|")[0], "transcript": tx_of(q), "chrom": q.split("|")[2],
               "strict": q in strict}
        for kind in hits:
            if q in hits[kind]:
                h = top(hits[kind][q])
                row[kind] = {"identity": h["identity"], "coverage": h["coverage"],
                             "training_gene": h["target"].split("|")[0]}
        table.append(row)
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "minimap2": minimap2_version, "preset": "map-ont, -c (base-level alignment)",
           "mmseqs2": mmseqs_version if "mrna_mmseqs" in hits else None,
           "rules": {k: {"identity": v[0], "coverage": v[1]} for k, v in RULES.items()},
           "prepare": info,
           "counts": {rule: {**{kind: len(v) for kind, v in flags[rule].items()},
                             "any": len(set().union(*flags[rule].values()))} for rule in RULES},
           "test_genes_with_any_alignment": {k: len(v) for k, v in hits.items()},
           "top_k": runs, "flagged_genes": table}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT / "leak.json", res)
    with open(OUT / "flagged_genes.tsv", "w") as fh:
        kinds = list(hits)
        fh.write("gene\ttranscript\tchrom\tstrict\t" + "\t".join(
            f"{k}_{f}" for k in kinds for f in ("identity", "coverage", "training_gene")) + "\n")
        for r in table:
            fh.write("\t".join(str(x) for x in [r["gene"], r["transcript"], r["chrom"], r["strict"]]
                     + [r.get(k, {}).get(f, "") for k in kinds
                        for f in ("identity", "coverage", "training_gene")]) + "\n")
    write_report(res)
    print(json.dumps(res["counts"]))
    for run, s in runs.items():
        print(run, {name: (v["donor"]["top_k"], v["acceptor"]["top_k"], v["donor"]["genes"])
                    for name, v in s.items()})


def write_report(r):
    c = r["counts"]
    md = ["# V4: test genes that are near-copies of training genes", "",
          f"_Made by `scripts/27_leak_check.py` on {r['generated_utc'][:16]} UTC; every number is in "
          f"`leak.json`, the genes in `flagged_genes.tsv`._", "",
          f"minimap2 {r['minimap2']} ({r['preset']}), MMseqs2 {r['mmseqs2']} on the mRNAs. "
          f"{r['prepare']['test_transcripts']:,} test "
          f"transcripts against {r['prepare']['train_transcripts']:,} training transcripts "
          f"(MANE, chromosomes {', '.join(r['prepare']['train_chromosomes'])}). Flagged: one "
          "alignment covers at least 80% of the test sequence at 80% identity or more.", "",
          "| rule | mRNA, minimap2 (paralogs) | mRNA, MMseqs2 | region with introns (near-duplicates) | any |",
          "|---|---:|---:|---:|---:|"]
    for rule, (i, v) in ((k, (x["identity"], x["coverage"])) for k, x in r["rules"].items()):
        md.append(f"| identity ≥ {i}, coverage ≥ {v} | {c[rule]['mrna']:,} | "
                  f"{c[rule].get('mrna_mmseqs', '–')} | {c[rule]['region']:,} | {c[rule]['any']:,} |")
    md += ["", "Top-k without the flagged genes (strict rule, any of the three):", "",
           "| run | genes | donors: all | not flagged | flagged | acceptors: all | not flagged | flagged |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for run, s in r["top_k"].items():
        f = s.get("flagged")
        n = f"{s['not flagged']['donor']['genes']:,} + {f['donor']['genes'] if f else 0}"
        md.append(f"| `{run}` | {n} | {s['all test genes']['donor']['top_k']} | "
                  f"{s['not flagged']['donor']['top_k']} ({s['not flagged']['donor']['ci95'][0]}–"
                  f"{s['not flagged']['donor']['ci95'][1]}) | {f['donor']['top_k'] if f else '–'} | "
                  f"{s['all test genes']['acceptor']['top_k']} | {s['not flagged']['acceptor']['top_k']} "
                  f"({s['not flagged']['acceptor']['ci95'][0]}–{s['not flagged']['acceptor']['ci95'][1]}) | "
                  f"{f['acceptor']['top_k'] if f else '–'} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="V4 leak check: test genes that copy training genes.")
    ap.add_argument("stage", choices=["prepare", "score"])
    ap.add_argument("--minimap2", default="?", help="minimap2's version, for the report")
    ap.add_argument("--mmseqs", default="?", help="MMseqs2's version, for the report")
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        score(args.minimap2, args.mmseqs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
