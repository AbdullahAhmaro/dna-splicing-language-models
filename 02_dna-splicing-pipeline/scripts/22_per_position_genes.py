#!/usr/bin/env python3
"""
Step 22: score the trained per-position model (step 21) on ALL MANE genes of the test chromosomes.

    python scripts/22_per_position_genes.py --config configs/e3_lora6000.yaml   # one run of the ladder
    python scripts/22_per_position_genes.py --smoke      # 10 chr21 genes, to test the script
    python scripts/22_per_position_genes.py              # every MANE gene on chr1, chr3, chr20, chr21
    python scripts/22_per_position_genes.py --report-only   # rebuild report.md from genes.json
On the cluster: hpc/submit.sh -p l40s hpc/per_position_genes.sbatch [arguments]
(hpc/pp_experiment.sbatch runs step 21 and then this script for one experiment.)

Nothing is trained or changed. The head is the one step 21 kept (early stopping):
data/emb/<model>/<data>/<run>/head.pt (first run: per_position_80_20/per_position). The DNA model is
the same frozen NT-v2-50M. The window W is the one the head was trained with (600 for the first
run): W-letter windows every W/2 letters, each letter taken from the window where it is most
central. A gene shorter than W gets more flank (to W letters), so it still fills one window.
Results go to results/per_position_genes/ for the first run, else results/<run>_genes/.

Genes: every MANE Select transcript (MANE v1.3, as in 16_genome_dataset) on the test chromosomes
with at least one intron. The scored span is the transcript, start to end; the scanned sequence
adds 1,000 bases on each side (as 10_scan_gene). Genes whose sequence has a letter other than
A/C/G/T are skipped and counted.

Scan and score: exactly 21_per_position.scan_gene (600-base windows every 300 bases; every base
takes the window where it is most central, the middle 300) and 11_scan_report.top_k
(k = true sites of that class in the gene, 2-base tolerance). Over many genes: top-k = all hits
/ all true sites. 95% interval: 2,000 bootstrap samples of genes (with replacement).

Mistakes: every wrong top-k pick is put in one group (first that fits):
  other type    a true site of the other type in this gene (an acceptor picked as a donor ...)
  other tx      a splice site of another GENCODE transcript (or gene), within 2 bases
  near motif    GT after (donor) / AG before (acceptor), within 50 bases of a true site of that type
  far motif     GT / AG, farther away (split: in an intron or in an exon of the transcript)
  no motif      no GT / AG at all
and every true site the top-k missed is grouped by the model's probability there (highest
within 2 bases): below 0.01, 0.01-0.1, 0.1 and above. Each wrong pick takes the place of one
missed site, so both lists have the same length.

Outputs: results/per_position_genes[_smoke]/: genes.json (one row per gene, all numbers),
report.md.
"""

import argparse
import importlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from phase1_common import EMB_DIR, RESULTS_DIR, ROOT, model_slug, write_json_atomic

pp = importlib.import_module("21_per_position")         # head, backbone, scan_gene, constants
gdata = pp.gdata                                         # parse_mane, parse_gencode, load_chrom
sg, rep = pp.sg, pp.rep                                  # gene_frame; unit_table, top_k, TOL

TEST_CHROMS = ["chr1", "chr3", "chr20", "chr21"]
OLD_CHROMS = ["chr20", "chr21"]                          # the earlier 15 genes' chromosomes
N_BOOT, NEAR = 2000, 50
SMOKE_GENES = 10
MISS_GROUPS = ["other type", "other tx", "near motif", "far motif, intron", "far motif, exon",
               "no motif"]
PROB_GROUPS = ["below 0.01", "0.01-0.1", "0.1 and above"]
LENGTH_BINS = [("under 4 kb", 0, 4_000), ("4-25 kb (as the 15 genes)", 4_000, 25_001),
               ("25-100 kb", 25_001, 100_000), ("100 kb and over", 100_000, 10**12)]


def rec_of(t, seq, w=pp.WINDOW):
    """A MANE transcript as a 10_scan_gene record (only this transcript). Flank: 1,000 letters
    on each side, more if the region would be shorter than one w-letter window."""
    flank = max(pp.FLANK, -(-(w - (t["end"] - t["start"] + 1)) // 2))
    lo, hi = t["start"] - flank, t["end"] + flank
    if lo < 1 or hi > len(seq):
        return None
    ex = [list(e) for e in t["exons"]]
    return {"symbol": t["symbol"], "chrom": t["chrom"], "start": t["start"], "end": t["end"],
            "strand": t["strand"], "transcript_id": t["transcript_id"], "exons": ex,
            "transcript_start": t["start"], "transcript_end": t["end"],
            "transcripts": [{"id": t["transcript_id"], "is_canonical": True, "exons": ex}],
            "region_start": lo, "region_end": hi, "seq_plus": seq[lo - 1:hi]}


def matched(picks, sites):
    """11_scan_report.top_k's one-to-one matching again, to know WHICH sites were found."""
    free, flags = set(sites), []
    for pl, ph in picks:
        near = [s for s in free if pl - rep.TOL <= s <= ph + rep.TOL]
        if near:
            free.discard(min(near, key=lambda s: min(abs(s - pl), abs(s - ph))))
        flags.append(bool(near))
    return flags, free


def has_motif(seq, p, cls):
    return seq[p + 1:p + 3] == "GT" if cls == "donor" else seq[max(p - 2, 0):p] == "AG"


def miss_group(p, cls, fr, other_tx):
    other = fr["acceptors"] if cls == "donor" else fr["donors"]
    if any(abs(p - s) <= rep.TOL for s in other):
        return "other type"
    if other_tx.size and np.abs(other_tx - p).min() <= rep.TOL:
        return "other tx"
    if not has_motif(fr["seq"], p, cls):
        return "no motif"
    same = np.asarray(fr[f"{cls}s"])
    if np.abs(same - p).min() <= NEAR:
        return "near motif"
    return "far motif, exon" if any(a <= p <= b for a, b in fr["exon_spans"]) else "far motif, intron"


def prob_group(p):
    return PROB_GROUPS[0] if p < 0.01 else PROB_GROUPS[1] if p < 0.1 else PROB_GROUPS[2]


def score_gene(t, rec, sc, n_win, other_tx_genomic):
    fr = sg.gene_frame(rec)
    b0, b1 = fr["transcript_span"]
    lo_r, hi_r = rec["region_start"], rec["region_end"]
    g = np.asarray(other_tx_genomic, np.int64)
    other_tx = np.sort(g - lo_r if t["strand"] == 1 else hi_r - g)
    units = np.arange(len(sc))
    row = {"gene": t["symbol"], "transcript": t["transcript_id"],
           "ensembl": t.get("ensembl_transcript", "").split(".")[0], "chrom": t["chrom"],
           "strand": "+" if t["strand"] == 1 else "-", "scored_bases": b1 - b0, "windows": n_win}
    for cls in pp.COL:
        sites = fr[f"{cls}s"]
        s_u, lo, hi = rep.unit_table(sc[:, pp.COL[cls]], units, b0, b1)
        hits, picks, _ = rep.top_k(s_u, lo, hi, sites, len(sites))
        flags, missed = matched(picks, sites)
        if sum(flags) != hits:
            raise SystemExit(f"{t['symbol']}: matching differs from 11_scan_report.top_k")
        wrong = [miss_group(pl, cls, fr, other_tx) for (pl, _), f in zip(picks, flags) if not f]
        col = sc[:, pp.COL[cls]]
        miss_p = [float(col[max(s - rep.TOL, 0):s + rep.TOL + 1].max()) for s in sorted(missed)]
        motif_ok = [has_motif(fr["seq"], s, cls) for s in sorted(missed)]
        row[cls] = {"k": len(sites), "hits": int(hits), "picks": len(picks),
                    "wrong_picks": {m: wrong.count(m) for m in MISS_GROUPS},
                    "missed_sites": {m: sum(prob_group(p) == m for p in miss_p) for m in PROB_GROUPS},
                    "missed_without_gt_ag": int(sum(not m for m in motif_ok)),
                    "missed_prob_median": round(float(np.median(miss_p)), 4) if miss_p else None}
    return row


def pooled(rows, cls, rng):
    hits = np.array([r[cls]["hits"] for r in rows], float)
    k = np.array([r[cls]["k"] for r in rows], float)
    idx = rng.integers(len(rows), size=(N_BOOT, len(rows)))
    b = hits[idx].sum(1) / k[idx].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"genes": len(rows), "k": int(k.sum()), "hits": int(hits.sum()),
            "top_k": round(float(hits.sum() / k.sum()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def mistakes(rows, cls):
    w = {m: sum(r[cls]["wrong_picks"][m] for r in rows) for m in MISS_GROUPS}
    s = {m: sum(r[cls]["missed_sites"][m] for r in rows) for m in PROB_GROUPS}
    return {"wrong_picks": w, "wrong_picks_total": sum(w.values()), "missed_sites": s,
            "missed_sites_total": sum(s.values()),
            "missed_without_gt_ag": sum(r[cls]["missed_without_gt_ag"] for r in rows)}


def by_length(rows, seed):
    """Top-k by the scored length of the gene (the earlier 15 genes were picked at 4-25 kb)."""
    rng = np.random.default_rng([seed, 1])
    out = {}
    for name, a, b in LENGTH_BINS:
        rs = [r for r in rows if a <= r["scored_bases"] < b]
        if rs:
            out[name] = {cls: pooled(rs, cls, rng) for cls in pp.COL}
    return out


# ----------------------------------------------------------------------------- verification V5
def gencode_typed():
    """Every GENCODE splice site with its type, per chromosome: {chrom: {"donor": array,
    "acceptor": array}} of genome positions. In each transcript's own direction a donor is the
    last exon letter before an intron and an acceptor the first exon letter after it (as
    gene_frame for the MANE transcript). For verification V5 (docs/EXPERIMENTS.md)."""
    import gzip
    import re
    from collections import defaultdict

    rx = re.compile(r'transcript_id "([^"]+)"')
    exons, where = defaultdict(list), {}
    with gzip.open(gdata.src("gencode"), "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("	", 8)
            if p[2] != "exon":
                continue
            tid = rx.search(p[8]).group(1)
            exons[tid].append((int(p[3]), int(p[4])))
            where[tid] = (p[0], p[6])
    sites = defaultdict(lambda: {"donor": set(), "acceptor": set()})
    for tid, ex in exons.items():
        ex = sorted(set(ex))
        if len(ex) < 2:
            continue
        c, strand = where[tid]
        starts, ends = [a for a, _ in ex], [b for _, b in ex]
        if strand == "+":
            sites[c]["donor"].update(ends[:-1])
            sites[c]["acceptor"].update(starts[1:])
        else:                                    # - strand: the transcript runs right to left
            sites[c]["donor"].update(starts[1:])
            sites[c]["acceptor"].update(ends[:-1])
    return {c: {k: np.array(sorted(v), np.int64) for k, v in d.items()} for c, d in sites.items()}


def any_transcript(row, t, rec, sc, typed):
    """Verification V5: adds to step 22's row, per class, the k picks (genome positions) and
    hits_any_transcript = picks within 2 letters of a true site of the MANE transcript or of a
    site of the same type of any GENCODE transcript, each site counted once (as top_k matches).
    The MANE score (hits) stays the main one and is not changed."""
    fr = sg.gene_frame(rec)
    b0, b1 = fr["transcript_span"]
    lo_r, hi_r = rec["region_start"], rec["region_end"]
    plus = t["strand"] == 1
    units = np.arange(len(sc))
    for cls in pp.COL:
        sites = fr[f"{cls}s"]
        s_u, lo, hi = rep.unit_table(sc[:, pp.COL[cls]], units, b0, b1)
        hits, picks, _ = rep.top_k(s_u, lo, hi, sites, len(sites))
        if hits != row[cls]["hits"]:
            raise SystemExit(f"{t['symbol']}: the picks differ from score_gene's")
        g = typed[cls]
        a, b = np.searchsorted(g, [lo_r, hi_r + 1])
        real = set(sites) | {int(x - lo_r if plus else hi_r - x) for x in g[a:b]}
        flags, _ = matched(picks, sorted(real))
        row[cls]["picks_genomic"] = [int(lo_r + pl if plus else hi_r - pl) for pl, _ in picks]
        row[cls]["hits_any_transcript"] = int(sum(flags))
    return row


VAL_CHROMS = ["chr2"]          # the validation chromosome: --split val (choosing between variants)


def pooled_any(rows, cls, rng):
    """pooled() with hits_any_transcript as the hits (V5): picks on a real site of another
    GENCODE transcript of the same type also count as correct."""
    return pooled([{cls: {"hits": r[cls]["hits_any_transcript"], "k": r[cls]["k"]}} for r in rows],
                  cls, rng)


def main():
    ap = argparse.ArgumentParser(description="Score the per-position model on all test MANE genes.")
    ap.add_argument("--data", default="per_position_80_20")
    ap.add_argument("--run", default="per_position", help="step 21's run (where head.pt is)")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_GENES} chr21 genes only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild report.md (and the length table) from genes.json; no GPU, no scan")
    ap.add_argument("--config", metavar="YAML",
                    help="configs/<run>.yaml (as step 21): run, data and seed come from it; "
                         "--run, --data, --seed given here override it")
    ap.add_argument("--out", help="results folder name (default <run>_genes): a second scan of a "
                    "run, e.g. verification V5, must not overwrite the run's saved report")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="test: the MANE genes of chr1, 3, 20, 21 (default); val: those of chr2, the "
                         "validation chromosome, to choose between variants without the test genes "
                         "(default folder <run>_valgenes)")
    cfg_path = ap.parse_known_args()[0].config
    cfg_model = None
    if cfg_path:
        cfg_model, cfg_args = pp.run_config.load(cfg_path)
        ap.set_defaults(run=cfg_args["run"], data=cfg_args["data"], seed=cfg_args["seed"])
    args = ap.parse_args()

    default_out = (("per_position_genes" if args.run == "per_position" else f"{args.run}_genes")
                   if args.split == "test" else f"{args.run}_valgenes")
    out = RESULTS_DIR / ((args.out or default_out) + ("_smoke" if args.smoke else ""))
    if args.report_only:
        res = json.loads((out / "genes.json").read_text())
        res["by_length"] = by_length(res["genes"], res["bootstrap"]["seed"])
        write_json_atomic(out / "genes.json", res)
        write_report(out, res)
        print(f"rewrote {pp.rel(out)}/report.md from genes.json")
        return 0

    import torch
    from torch import nn
    from transformers import AutoTokenizer

    def find_head(data, run):
        """data/emb/<DNA model>/<data>/<run>/head.pt; the run name says which DNA model (E4)."""
        found = sorted(EMB_DIR.glob(f"*/{data}/{run}/head.pt"))
        if len(found) > 1:
            raise SystemExit(f"run {run} exists for more than one DNA model: {found}")
        return found[0] if found else EMB_DIR / model_slug(pp.MODEL) / data / run / "head.pt"
    head_path = find_head(args.data, args.run)
    smoke_head = find_head(f"{args.data}_smoke", f"{args.run}_smoke")
    if args.smoke and smoke_head.exists():           # step 21's smoke head, if there is one
        head_path = smoke_head
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(head_path, map_location=dev)
    if cfg_model:                                  # the config's DNA model must be the head's
        first = pp.MODELS["50m"]                   # the first run's head.pt names no model
        trained = (ck.get("model", first[0]), ck.get("revision", first[1]))
        if (cfg_model["hub"], cfg_model["revision"]) != trained:
            raise SystemExit(f"{pp.rel(head_path)} was trained with {trained[0]} at "
                             f"{trained[1]}, not the model of {cfg_path}")
        pp.use_model_spec(**cfg_model)
    else:
        pp.use_checkpoint_model(ck)
    tok = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
    lora = ck.get("lora") or {}
    bb = pp.Backbone(torch, dev, ck.get("finetune", "none"), lora.get("rank", 8),
                     lora.get("alpha", 16), ck.get("amp", "fp32") == "bf16")
    bb.load_state(ck.get("backbone"))              # fine-tuned runs (E3): their backbone weights
    head = pp.build_head(torch, nn, ck.get("head", "mlp"), bb.dim, tok).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    W = ck.get("window", pp.WINDOW)
    if ck.get("revision", pp.REVISION) != pp.REVISION:
        raise SystemExit(f"{pp.rel(head_path)} was trained on another revision of {pp.MODEL}")
    print(f"loaded {pp.rel(head_path)}: epoch {ck['epoch']} of run {args.run} (not retrained), "
          f"{W:,}-letter windows, DNA model {pp.MODEL_NAME}, head {ck.get('head', 'mlp')}, backbone "
          f"{ck.get('finetune', 'none')} "
          f"{ck.get('amp', 'fp32')}, device {dev}" + ("  [SMOKE: not a result]" if args.smoke else ""),
          flush=True)

    if args.split == "test":
        chroms = ["chr21"] if args.smoke else TEST_CHROMS
    else:
        chroms = VAL_CHROMS
    print("Parsing MANE and GENCODE ...", flush=True)
    mane = [t for t in gdata.parse_mane() if t["chrom"] in chroms and len(t["exons"]) >= 2]
    mane.sort(key=lambda t: (gdata.CHROMS.index(t["chrom"]), t["start"], t["transcript_id"]))
    if args.smoke:
        mane = mane[:SMOKE_GENES]
    gc_sites, _, _ = gdata.parse_gencode()
    typed = gencode_typed()                       # V5: every GENCODE site with its type
    print(f"  {len(mane):,} MANE Select transcripts with an intron on {', '.join(chroms)}",
          flush=True)

    rows, skipped, t0 = [], {"off_chromosome": [], "not_ACGT": []}, time.time()
    for c in chroms:
        gc = [t for t in mane if t["chrom"] == c]
        if not gc:
            continue
        seq = gdata.load_chrom(c)
        ann = np.array(sorted(gc_sites[c]), np.int64)
        for i, t in enumerate(gc):
            rec = rec_of(t, seq, W)
            if rec is None:
                skipped["off_chromosome"].append(t["symbol"])
                continue
            if not set(rec["seq_plus"]) <= set("ACGT"):
                skipped["not_ACGT"].append(t["symbol"])
                continue
            fr = sg.gene_frame(rec)
            sc, n_win = pp.scan_gene(fr["seq"], head, bb, tok, torch, W)
            a, b = np.searchsorted(ann, [rec["region_start"], rec["region_end"] + 1])
            mane_sites = {e for s, e in t["exons"][:-1]} | {s for s, e in t["exons"][1:]}
            other = [p for p in ann[a:b].tolist() if p not in mane_sites]
            rows.append(any_transcript(score_gene(t, rec, sc, n_win, other), t, rec, sc, typed[c]))
            if (i + 1) % 200 == 0 or i + 1 == len(gc):
                print(f"  {c:<6} {i + 1:>5}/{len(gc)} genes  ({time.time() - t0:.0f}s)", flush=True)
        del seq

    rng = np.random.default_rng(args.seed)
    if args.split == "test":
        sets = {"all test genes": rows,
                "chr20 + chr21": [r for r in rows if r["chrom"] in OLD_CHROMS],
                **{c: [r for r in rows if r["chrom"] == c] for c in chroms}}
    else:
        sets = {"all validation genes": rows}
    summary = {name: {cls: pooled(rs, cls, rng) for cls in pp.COL}
               for name, rs in sets.items() if rs}
    mist = {cls: mistakes(rows, cls) for cls in pp.COL}
    any_tx = {name: {cls: pooled_any(rs, cls, rng) for cls in pp.COL}       # V5, after summary
              for name, rs in sets.items() if rs}

    # the earlier 15 genes, now with their MANE transcript, next to step 21's numbers
    run21 = args.run + ("_smoke" if args.smoke and (RESULTS_DIR / f"{args.run}_smoke").exists() else "")
    prev, cross = RESULTS_DIR / run21 / "runs.json", []
    if prev.exists() and args.split == "test":
        old = {g["gene"]: g for g in json.loads(prev.read_text())["genes"]["genes"]}
        ps = json.loads((ROOT / "results" / "position_scan.json").read_text())["genes"]
        by = {r["gene"]: r for r in rows}
        for sym, g in old.items():
            if sym in by:
                r = by[sym]
                cross.append({"gene": sym, "same_transcript": r["ensembl"] == ps[sym]["transcript_id"],
                              **{c: {"k": r[c]["k"], "now": r[c]["hits"], "step21": g[c]["new"],
                                     "step21_k": g[c]["k"]} for c in pp.COL}})

    for name, s in summary.items():
        print(f"  {name:<15} genes {s['donor']['genes']:>5}  donors {s['donor']['hits']}/"
              f"{s['donor']['k']} = {s['donor']['top_k']} {s['donor']['ci95']}  acceptors "
              f"{s['acceptor']['hits']}/{s['acceptor']['k']} = {s['acceptor']['top_k']} "
              f"{s['acceptor']['ci95']}", flush=True)
    for cls in pp.COL:
        print(f"  {cls} mistakes: {mist[cls]}", flush=True)

    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "smoke": args.smoke, "run": args.run, "config": args.config, "split": args.split,
           "data": args.data, "window": W,
           "head_file": pp.rel(head_path), "head_epoch": ck["epoch"], "head_kind": ck.get("head", "mlp"),
           "finetune": ck.get("finetune", "none"), "amp": ck.get("amp", "fp32"),
           "model": pp.MODEL, "revision": pp.REVISION, "dna_model": pp.MODEL_NAME, "chromosomes": chroms,
           "genes_scored": len(rows), "skipped": skipped, "seconds": round(time.time() - t0, 1),
           "windows": int(sum(r["windows"] for r in rows)), "tolerance_bases": rep.TOL,
           "bootstrap": {"samples": N_BOOT, "seed": args.seed, "unit": "gene"},
           "near_bases": NEAR, "summary": summary, "by_length": by_length(rows, args.seed),
           "mistakes": mist, "summary_any_transcript": any_tx, "old_15_genes": cross,
           "genes": rows}
    write_json_atomic(out / "genes.json", res)
    write_report(out, res)
    print(f"wrote {pp.rel(out)}/")
    return 0


def write_report(out, r):
    md = [("# Per-position model on all MANE genes of the test chromosomes" if r.get("split", "test")
           == "test" else "# Per-position model on all MANE genes of the validation chromosome (chr2)")
          + (" (SMOKE: not a result)" if r["smoke"] else ""), "",
          f"_Made by `scripts/22_per_position_genes.py` on {r['generated_utc'][:16]} UTC; every "
          f"number is in `genes.json`._", "",
          f"Head: `{r['head_file']}`, epoch {r['head_epoch']} (kept by step 21, not retrained). "
          f"{r['genes_scored']:,} genes scored, {r['windows']:,} windows of "
          f"{r.get('window', pp.WINDOW):,} bases (every {r.get('window', pp.WINDOW) // 2:,} bases; "
          f"each base from the window where it is most central). Skipped: "
          f"{len(r['skipped']['not_ACGT'])} with letters other than A/C/G/T, "
          f"{len(r['skipped']['off_chromosome'])} too close to a chromosome end.", "",
          "## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)",
          "", "| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |",
          "|---|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for name, s in r["summary"].items():
        d, a = s["donor"], s["acceptor"]
        md.append(f"| {name} | {d['genes']:,} | {d['k']:,} | {d['hits']:,} | {d['top_k']} | "
                  f"{d['ci95'][0]}–{d['ci95'][1]} | {a['k']:,} | {a['hits']:,} | {a['top_k']} | "
                  f"{a['ci95'][0]}–{a['ci95'][1]} |")
    if r.get("by_length"):
        md += ["", "## Top-k by gene length (all test genes; scored span = the transcript)", "",
               "| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |",
               "|---|---:|---:|---|---:|---|"]
        for name, s in r["by_length"].items():
            d, a = s["donor"], s["acceptor"]
            md.append(f"| {name} | {d['genes']:,} | {d['top_k']} | {d['ci95'][0]}–{d['ci95'][1]} "
                      f"| {a['top_k']} | {a['ci95'][0]}–{a['ci95'][1]} |")
    md += ["", "## Mistakes (all genes)", "",
           "Wrong top-k picks, by what is there:", "",
           "| type | wrong picks | " + " | ".join(MISS_GROUPS) + " |",
           "|---|---:|" + "---:|" * len(MISS_GROUPS)]
    for cls, m in r["mistakes"].items():
        md.append(f"| {cls} | {m['wrong_picks_total']:,} | "
                  + " | ".join(f"{m['wrong_picks'][g]:,}" for g in MISS_GROUPS) + " |")
    md += ["", f"other type = a true site of the other type; other tx = a splice site of another "
           f"GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within "
           f"{r['near_bases']} bases of a true site of that type, or farther (in an intron or an exon); "
           f"no motif = neither.", "",
           "Missed true sites, by the model's probability there (highest within 2 bases):", "",
           "| type | missed | " + " | ".join(PROB_GROUPS) + " | without GT/AG |",
           "|---|---:|" + "---:|" * (len(PROB_GROUPS) + 1)]
    for cls, m in r["mistakes"].items():
        md.append(f"| {cls} | {m['missed_sites_total']:,} | "
                  + " | ".join(f"{m['missed_sites'][g]:,}" for g in PROB_GROUPS)
                  + f" | {m['missed_without_gt_ag']:,} |")
    if r.get("summary_any_transcript"):
        md += ["", "## V5: a pick on a real site of another GENCODE transcript counts as correct", "",
               "The main score above counts only the MANE transcript's sites. Here a pick also counts "
               "if it is within 2 letters of a site of the same type of any GENCODE transcript.", "",
               "| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |",
               "|---|---:|---:|---:|---:|---:|"]
        for name, s in r["summary_any_transcript"].items():
            d, a, dm, am = s["donor"], s["acceptor"], r["summary"][name]["donor"], r["summary"][name]["acceptor"]
            md.append(f"| {name} | {d['genes']:,} | {dm['top_k']} | {d['top_k']} ({d['ci95'][0]}–"
                      f"{d['ci95'][1]}) | {am['top_k']} | {a['top_k']} ({a['ci95'][0]}–{a['ci95'][1]}) |")
    if r["old_15_genes"]:
        md += ["", "## The earlier 15 genes, scored here with their MANE transcript", "",
               "| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |",
               "|---|:-:|---:|---:|---:|---:|---:|---:|"]
        for g in r["old_15_genes"]:
            d, a = g["donor"], g["acceptor"]
            md.append(f"| {g['gene']} | {'yes' if g['same_transcript'] else 'no'} | {d['k']} | "
                      f"{d['now']} | {d['step21']} | {a['k']} | {a['now']} | {a['step21']} |")
    (out / "report.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
