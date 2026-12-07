#!/usr/bin/env python3
"""
Verification V1: the published SpliceAI on the same 3,546 MANE test genes, scored exactly as
step 22 scores our models.

    python scripts/25_spliceai_genes.py --smoke      # 10 chr21 genes, to test the script
    python scripts/25_spliceai_genes.py              # every MANE test gene (chr1, chr3, chr20, chr21)
On the cluster (env "spliceai", built by hpc/setup_spliceai_env.sh):
    hpc/submit.sh hpc/spliceai_genes.sbatch [--smoke]
Then the paired comparison with our best model (step 24):
    python scripts/24_compare_runs.py --base v1_spliceai --runs e4_500m_full6000
    python scripts/24_compare_runs.py --base v1_spliceai --runs e4_500m_full6000 --chroms chr1 chr3

Model: SpliceAI (Jaganathan et al., Cell 2019), the five Keras models spliceai1-5.h5 that come with
the spliceai package, 10,000-letter context (5,000 letters of genome on each side of every
letter), the five averaged, as the package itself does. SpliceAI was trained on genes of
chromosomes 2, 4, 6, 8, 10-22, X and Y (GENCODE, GRCh37), so it has seen two of our four test
chromosomes (chr20, chr21) in training; chr1 and chr3 were test chromosomes for SpliceAI too.
The report therefore also gives chr1 + chr3 apart.

Genes and scoring are step 22's own code, with the window of our best run (6,000 letters, which
sets the flank of short genes): 22.rec_of (the MANE transcript plus flank), 10.gene_frame (the
gene's direction), 22.score_gene (top-k with 11_scan_report.top_k, 2-letter tolerance, and the
mistake groups), 22.pooled (all hits / all true sites, 95% interval from 2,000 bootstrap samples
of genes), 22.mistakes, 22.by_length. Only the probabilities come from SpliceAI. As in our runs
they are rounded to float16 before top-k (same ties).

Letter convention: our donor is the last exon letter, our acceptor the first exon letter. Where
SpliceAI puts its peak relative to these is measured on every true site (the offset of its
highest score within 3 letters) and written to genes.json; --shift moves SpliceAI's donor and
acceptor columns onto our letters (default: the offsets measured in the smoke run, see
docs/EXPERIMENTS.md, "V1").

Output: results/v1_spliceai_genes[_smoke]/genes.json (step 22's format, so step 24 can read it)
and report.md.
"""

import argparse
import importlib
import json
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from phase1_common import RESULTS_DIR, write_json_atomic

pp = importlib.import_module("21_per_position")           # gene scan constants, rel
g22 = importlib.import_module("22_per_position_genes")     # rec_of, score_gene, pooled, mistakes
gdata, sg = pp.gdata, pp.sg                                # parse_mane, parse_gencode, load_chrom; gene_frame

RUN = "v1_spliceai"
CONTEXT, BLOCK = 10_000, 5_000              # SpliceAI-10k: 5,000 letters on each side, 5,000 out
SPLICEAI_TEST = ["chr1", "chr3"]            # our test chromosomes that SpliceAI did not train on
COMP = str.maketrans("ACGTN", "TGCAN")


def gene_context(seq, rec, pad=CONTEXT // 2):
    """The gene region in the gene's direction with pad more letters of genome on each side
    (N beyond the chromosome's ends), as SpliceAI reads it."""
    lo, hi = rec["region_start"] - pad, rec["region_end"] + pad
    left, right = max(0, 1 - lo), max(0, hi - len(seq))
    s = "N" * left + seq[max(lo, 1) - 1:min(hi, len(seq))] + "N" * right
    return s if rec["strand"] == 1 else s.translate(COMP)[::-1]


def spliceai_probs(models, one_hot_encode, s, L, batch):
    """(L, 3) SpliceAI probabilities [none, acceptor, donor] for the L middle letters of s
    (s = L letters with 5,000 more on each side): blocks of 5,000 letters, each read with its
    5,000 letters on each side, the five models averaged."""
    nb = -(-L // BLOCK)
    x = one_hot_encode(s + "N" * (nb * BLOCK - L))
    blocks = np.stack([x[i * BLOCK:i * BLOCK + BLOCK + CONTEXT] for i in range(nb)])
    out = np.zeros((nb, BLOCK, 3), np.float64)
    for m in models:
        out += m.predict(blocks, batch_size=batch, verbose=0)
    return (out / len(models)).reshape(-1, 3)[:L].astype(np.float32), nb


def offsets(raw, sites, col, reach=3, floor=0.1):
    """Where SpliceAI's highest score of this class lies, from each true site (-3 .. +3); only
    sites where that score is at least floor (else the highest letter is noise)."""
    out = []
    for s in sites:
        a, b = max(s - reach, 0), min(s + reach + 1, len(raw))
        if raw[a:b, col].max() >= floor:
            out.append(int(np.argmax(raw[a:b, col])) + a - s)
    return out


def shifted(col, d):
    """shifted[p] = col[p + d]: moves a peak at our letter + d onto our letter."""
    out = np.zeros_like(col)
    if d >= 0:
        out[:len(col) - d] = col[d:]
    else:
        out[-d:] = col[:d]
    return out


def main():
    ap = argparse.ArgumentParser(description="SpliceAI on all MANE test genes, scored as step 22.")
    ap.add_argument("--smoke", action="store_true", help=f"{g22.SMOKE_GENES} chr21 genes only")
    ap.add_argument("--window", type=int, default=6000,
                    help="our run's window: sets the flank of short genes as in its step 22 (best run: 6000)")
    ap.add_argument("--shift", default="0,0", help="donor,acceptor: letters to move SpliceAI's columns")
    ap.add_argument("--batch", type=int, default=32, help="blocks of 15,000 letters per GPU pass")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (as step 22)")
    args = ap.parse_args()
    shift = dict(zip(("donor", "acceptor"), (int(v) for v in args.shift.split(","))))

    import tensorflow as tf
    from keras.models import load_model
    from importlib.metadata import version
    from importlib.resources import files
    from spliceai.utils import one_hot_encode

    for gpu in tf.config.list_physical_devices("GPU"):     # the L40S node is shared
        tf.config.experimental.set_memory_growth(gpu, True)
    paths = [files("spliceai") / f"models/spliceai{i}.h5" for i in range(1, 6)]
    models = [load_model(str(p), compile=False) for p in paths]
    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    sw = f"spliceai {version('spliceai')}, tensorflow {tf.__version__}"
    print(f"SpliceAI: {len(models)} models ({sw}), devices {gpus or 'CPU'}; window {args.window:,} "
          f"for the flank; shift donor {shift['donor']}, acceptor {shift['acceptor']}"
          + ("  [SMOKE: not a result]" if args.smoke else ""), flush=True)

    chroms = ["chr21"] if args.smoke else g22.TEST_CHROMS
    print("Parsing MANE and GENCODE ...", flush=True)
    mane = [t for t in gdata.parse_mane() if t["chrom"] in chroms and len(t["exons"]) >= 2]
    mane.sort(key=lambda t: (gdata.CHROMS.index(t["chrom"]), t["start"], t["transcript_id"]))
    if args.smoke:
        mane = mane[:g22.SMOKE_GENES]
    gc_sites, _, _ = gdata.parse_gencode()
    typed = g22.gencode_typed()                      # V5's scoring too (any GENCODE transcript)
    print(f"  {len(mane):,} MANE Select transcripts with an intron on {', '.join(chroms)}", flush=True)

    rows, skipped, t0 = [], {"off_chromosome": [], "not_ACGT": []}, time.time()
    offs = {c: Counter() for c in pp.COL}
    n_blocks = 0
    for c in chroms:
        gc = [t for t in mane if t["chrom"] == c]
        if not gc:
            continue
        seq = gdata.load_chrom(c)
        ann = np.array(sorted(gc_sites[c]), np.int64)
        for i, t in enumerate(gc):
            rec = g22.rec_of(t, seq, args.window)           # exactly as step 22
            if rec is None:
                skipped["off_chromosome"].append(t["symbol"])
                continue
            if not set(rec["seq_plus"]) <= set("ACGT"):
                skipped["not_ACGT"].append(t["symbol"])
                continue
            fr = sg.gene_frame(rec)
            L = len(fr["seq"])
            s = gene_context(seq, rec)
            if s[CONTEXT // 2:CONTEXT // 2 + L] != fr["seq"]:
                raise SystemExit(f"{t['symbol']}: the context does not hold the gene")
            raw, nb = spliceai_probs(models, one_hot_encode, s, L, args.batch)
            n_blocks += nb
            sc = raw.copy()
            for cls, col in pp.COL.items():
                offs[cls].update(offsets(raw, fr[f"{cls}s"], col))
                if shift[cls]:
                    sc[:, col] = shifted(raw[:, col], shift[cls])
            sc = sc.astype(np.float16).astype(np.float32)   # as our runs store probabilities
            a, b = np.searchsorted(ann, [rec["region_start"], rec["region_end"] + 1])
            mane_sites = {e for s_, e in t["exons"][:-1]} | {s_ for s_, e in t["exons"][1:]}
            other = [p for p in ann[a:b].tolist() if p not in mane_sites]
            rows.append(g22.any_transcript(g22.score_gene(t, rec, sc, nb, other), t, rec, sc, typed[c]))
            if (i + 1) % 200 == 0 or i + 1 == len(gc):
                print(f"  {c:<6} {i + 1:>5}/{len(gc)} genes  ({time.time() - t0:.0f}s)", flush=True)
        del seq

    rng = np.random.default_rng(args.seed)
    sets = {"all test genes": rows,
            "chr1 + chr3 (SpliceAI did not train on them)": [r for r in rows if r["chrom"] in SPLICEAI_TEST],
            "chr20 + chr21 (SpliceAI trained on them)": [r for r in rows if r["chrom"] in g22.OLD_CHROMS],
            **{c: [r for r in rows if r["chrom"] == c] for c in chroms}}
    summary = {name: {cls: g22.pooled(rs, cls, rng) for cls in pp.COL}
               for name, rs in sets.items() if rs}
    mist = {cls: g22.mistakes(rows, cls) for cls in pp.COL}
    any_tx = {name: {cls: g22.pooled_any(rs, cls, rng) for cls in pp.COL}
              for name, rs in sets.items() if rs}
    off = {cls: {str(k): v for k, v in sorted(offs[cls].items())} for cls in pp.COL}
    for name, s in summary.items():
        print(f"  {name:<45} genes {s['donor']['genes']:>5}  donors {s['donor']['top_k']} "
              f"{s['donor']['ci95']}  acceptors {s['acceptor']['top_k']} {s['acceptor']['ci95']}", flush=True)
    print(f"  peak offsets (SpliceAI's highest letter minus ours, within 3): {off}", flush=True)

    out = RESULTS_DIR / (f"{RUN}_genes" + ("_smoke" if args.smoke else ""))
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "smoke": args.smoke, "run": RUN, "model": "SpliceAI (Jaganathan et al. 2019)",
           "dna_model": "SpliceAI-10k", "software": sw, "models": [p.name for p in paths],
           "context": CONTEXT, "head_kind": "spliceai", "finetune": "none", "window": args.window,
           "shift": shift, "peak_offsets": off, "spliceai_training_chromosomes":
               "2, 4, 6, 8, 10-22, X, Y (as reported for SpliceAI; GENCODE, GRCh37)",
           "chromosomes": chroms, "genes_scored": len(rows), "skipped": skipped,
           "seconds": round(time.time() - t0, 1), "windows": n_blocks,
           "tolerance_bases": pp.rep.TOL,
           "bootstrap": {"samples": g22.N_BOOT, "seed": args.seed, "unit": "gene"},
           "near_bases": g22.NEAR, "summary": summary, "by_length": g22.by_length(rows, args.seed),
           "mistakes": mist, "summary_any_transcript": any_tx, "genes": rows}
    write_json_atomic(out / "genes.json", res)
    write_report(out, res)
    print(f"wrote {pp.rel(out)}/")
    return 0


def write_report(out, r):
    md = [f"# V1: SpliceAI on all MANE genes of the test chromosomes"
          + (" (SMOKE: not a result)" if r["smoke"] else ""), "",
          f"_Made by `scripts/25_spliceai_genes.py` on {r['generated_utc'][:16]} UTC; every number "
          f"is in `genes.json`. Same genes and scoring as step 22._", "",
          f"SpliceAI-10k ({r['software']}), models {', '.join(r['models'])}, averaged. "
          f"{r['genes_scored']:,} genes, {r['windows']:,} blocks of 5,000 letters. SpliceAI trained on "
          f"chromosomes {r['spliceai_training_chromosomes']}. Peak offsets (SpliceAI minus our "
          f"letter): {r['peak_offsets']}; columns moved by {r['shift']}.", "",
          "| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |",
          "|---|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for name, s in r["summary"].items():
        d, a = s["donor"], s["acceptor"]
        md.append(f"| {name} | {d['genes']:,} | {d['k']:,} | {d['hits']:,} | {d['top_k']} | "
                  f"{d['ci95'][0]}–{d['ci95'][1]} | {a['k']:,} | {a['hits']:,} | {a['top_k']} | "
                  f"{a['ci95'][0]}–{a['ci95'][1]} |")
    md += ["", "Wrong top-k picks (groups as in step 22):", "",
           "| type | wrong picks | " + " | ".join(g22.MISS_GROUPS) + " |",
           "|---|---:|" + "---:|" * len(g22.MISS_GROUPS)]
    for cls, m in r["mistakes"].items():
        md.append(f"| {cls} | {m['wrong_picks_total']:,} | "
                  + " | ".join(f"{m['wrong_picks'][g]:,}" for g in g22.MISS_GROUPS) + " |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
