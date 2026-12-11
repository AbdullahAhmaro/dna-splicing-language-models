#!/usr/bin/env python3
"""
Improvements I1 and I2 (docs/EXPERIMENTS.md, "Improvements"): an ensemble of trained runs and
shifted-window scanning. No training. Two stages:

  scan     (GPU, one trained run per job) every gene of a split, scanned several times, and the
           probabilities of every scan saved: data/variants/<split>/<run>/<gene>.npz
  combine  (CPU) averages the probabilities of the chosen runs and scans and scores each
           variant exactly as step 22 does (score_gene, any_transcript, pooled, mistakes,
           by_length): results/<variant>_valgenes/ (--split val) or results/<variant>_genes/

    hpc/submit.sh hpc/scan_variants.sbatch scan --run v2_500m_lora6000 --split val
    hpc/submit.sh hpc/scan_variants.sbatch combine --split val --runs v2_500m_lora6000 \
        v3_500m_lora6000_s1 v3_500m_lora6000_s2 --labels s0 s1 s2

Splits: val = the MANE genes of chr2 (validation; variants are chosen here), test = those of
chr1, 3, 20, 21 (only for the final pick). Genes, flank and sites as step 22 (--window, default
6,000: the run's window).

Scans: window offsets 0 and 1,500 letters, times token shifts of 0-5 letters: 12 scans per gene.
Step 22 puts a 6,000-letter window every 3,000 letters; offset 1,500 puts the windows halfway
between (offsets 3,000 and 4,500 would repeat 0 and 1,500). A shift of s letters moves every
window by s, so the 6-letter tokens fall differently on the letters. Each scan keeps step 22's
rule: every letter is taken from the window where it is most central; a window at letter 0 and
one ending at the gene's end make sure every letter is read. Offset 0, shift 0 is exactly step
22's scan (same windows, same batches).

Variants written by combine (--name, default i12; one label per run, e.g. s0 s1 s2):
  <name>_<label>_base   one run, step 22's scan only (= that run's own step 22 score)
  <name>_<label>_tok    one run, mean of the 6 token shifts (offset 0)
  <name>_<label>_off    one run, mean of the 2 offsets (shift 0)
  <name>_<label>_both   one run, mean of all 12 scans
  <name>_ens_base, _ens_tok, _ens_off, _ens_both   the same, averaged over the runs too (I1)
Means are taken over probabilities, then rounded to float16 as our runs store them.
"""

import argparse
import importlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from phase1_common import DATA_DIR, EMB_DIR, RESULTS_DIR, write_json_atomic

pp = importlib.import_module("21_per_position")
g22 = importlib.import_module("22_per_position_genes")
gdata, sg = pp.gdata, pp.sg

OFFSETS = [0, 1500]
SHIFTS = [0, 1, 2, 3, 4, 5]
WORK = DATA_DIR / "variants"


def genes(split, smoke, w):
    """The genes of a split in step 22's order, with step 22's records: list of
    (t, rec, other_tx_genomic, chrom), and the skipped genes."""
    chroms = (["chr21"] if smoke else g22.TEST_CHROMS) if split == "test" else g22.VAL_CHROMS
    mane = [t for t in gdata.parse_mane() if t["chrom"] in chroms and len(t["exons"]) >= 2]
    mane.sort(key=lambda t: (gdata.CHROMS.index(t["chrom"]), t["start"], t["transcript_id"]))
    if smoke:
        mane = mane[:g22.SMOKE_GENES]
    gc_sites, _, _ = gdata.parse_gencode()
    out, skipped = [], {"off_chromosome": [], "not_ACGT": []}
    for c in chroms:
        gc = [t for t in mane if t["chrom"] == c]
        if not gc:
            continue
        seq = gdata.load_chrom(c)
        ann = np.array(sorted(gc_sites[c]), np.int64)
        for t in gc:
            rec = g22.rec_of(t, seq, w)
            if rec is None:
                skipped["off_chromosome"].append(t["symbol"])
                continue
            if not set(rec["seq_plus"]) <= set("ACGT"):
                skipped["not_ACGT"].append(t["symbol"])
                continue
            a, b = np.searchsorted(ann, [rec["region_start"], rec["region_end"] + 1])
            mane_sites = {e for s, e in t["exons"][:-1]} | {s for s, e in t["exons"][1:]}
            out.append((t, rec, [p for p in ann[a:b].tolist() if p not in mane_sites], c))
        del seq
    return out, skipped, chroms


def starts_of(L, w, offset, shift):
    """Window starts: every w/2 letters from offset + shift, plus one at 0 and one ending at the
    gene's end. offset 0, shift 0 gives exactly step 22's windows (21_per_position.scan_gene)."""
    first = offset + shift
    starts = list(range(first, L - w + 1, w // 2))
    if first > 0:
        starts = [0] + starts
    if not starts or starts[-1] != L - w:
        starts.append(L - w)
    return starts


def scan(seq, starts, head, bb, tok, torch, w):
    """(L, 3) probabilities from the windows at these starts; every letter from the window
    where it is most central (the rule and the code of 21_per_position.scan_gene)."""
    L = len(seq)
    wins = [seq[s:s + w] for s in starts]
    P = pp.predict(head, bb, torch.from_numpy(pp.token_ids(wins, tok, w)), torch).astype(np.float32)
    centres = np.array(starts) + w // 2
    b = np.arange(L)
    j = np.clip(np.searchsorted(centres, b), 1, len(centres) - 1)
    j = np.where(np.abs(b - centres[j - 1]) <= np.abs(centres[j] - b), j - 1, j)
    return P[j, b - np.array(starts)[j]]


def gene_file(split, run, t, smoke):
    return WORK / (split + ("_smoke" if smoke else "")) / run / f"{t['symbol']}_{t['transcript_id']}.npz"


def stage_scan(args):
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    found = sorted(EMB_DIR.glob(f"*/*/{args.run}/head.pt"))
    if len(found) != 1:
        raise SystemExit(f"run {args.run}: wanted one head.pt, found {len(found)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(found[0], map_location=dev)
    pp.use_checkpoint_model(ck)
    w = ck["window"]
    tok = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
    lora = ck.get("lora") or {}
    bb = pp.Backbone(torch, dev, ck.get("finetune", "none"), lora.get("rank", 8),
                     lora.get("alpha", 16), ck.get("amp", "fp32") == "bf16")
    bb.load_state(ck.get("backbone"))
    head = pp.build_head(torch, nn, ck.get("head", "mlp"), bb.dim, tok).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    scans = [(o, s) for o in OFFSETS for s in SHIFTS]
    print(f"scan {args.run} ({pp.MODEL_NAME}, {ck.get('finetune')}, epoch {ck['epoch']}), split "
          f"{args.split}, {w:,}-letter windows, {len(scans)} scans per gene: offsets {OFFSETS} x "
          f"shifts {SHIFTS}" + ("  [SMOKE]" if args.smoke else ""), flush=True)
    todo, skipped, _ = genes(args.split, args.smoke, w)
    t0 = time.time()
    for i, (t, rec, other, c) in enumerate(todo):
        f = gene_file(args.split, args.run, t, args.smoke)
        if f.exists():
            continue                             # a restarted job goes on where it stopped
        seq = sg.gene_frame(rec)["seq"]
        probs, nwin = [], []
        for o, s in scans:
            st = starts_of(len(seq), w, o, s)
            probs.append(scan(seq, st, head, bb, tok, torch, w).astype(np.float16))
            nwin.append(len(st))
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".part.npz")
        np.savez(tmp, probs=np.stack(probs), scans=np.array(scans), windows=np.array(nwin))
        tmp.rename(f)
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            print(f"  {i + 1:>5}/{len(todo)} genes  ({time.time() - t0:.0f}s)", flush=True)
    print(f"skipped {skipped}; saved in {WORK / args.split}")


def stage_combine(args):
    labels = args.labels or [f"r{i}" for i in range(len(args.runs))]
    if len(labels) != len(args.runs):
        raise SystemExit("one label per run")
    todo, skipped, chroms = genes(args.split, args.smoke, args.window)
    typed = g22.gencode_typed()
    groups = {"base": lambda o, s: o == 0 and s == 0, "tok": lambda o, s: o == 0,
              "off": lambda o, s: s == 0, "both": lambda o, s: True}
    names = [f"{args.name}_{lb}_{g}" for lb in labels for g in groups]
    names += [f"{args.name}_ens_{g}" for g in groups] if len(args.runs) > 1 else []
    rows = {n: [] for n in names}
    t0 = time.time()
    for i, (t, rec, other, c) in enumerate(todo):
        loaded = [np.load(gene_file(args.split, r, t, args.smoke)) for r in args.runs]
        scans = [tuple(x) for x in loaded[0]["scans"]]
        per_run = {}
        for lb, z in zip(labels, loaded):
            P = z["probs"].astype(np.float32)
            for g, keep in groups.items():
                sel = [k for k, (o, s) in enumerate(scans) if keep(o, s)]
                per_run[(lb, g)] = (P[sel].mean(0), int(z["windows"][sel].sum()))
        for g in groups:
            variants = [(f"{args.name}_{lb}_{g}", *per_run[(lb, g)]) for lb in labels]
            if len(args.runs) > 1:
                variants.append((f"{args.name}_ens_{g}",
                                 np.mean([per_run[(lb, g)][0] for lb in labels], 0),
                                 sum(per_run[(lb, g)][1] for lb in labels)))
            for n, sc, nwin in variants:
                sc = sc.astype(np.float16).astype(np.float32)     # as our runs store probabilities
                rows[n].append(g22.any_transcript(g22.score_gene(t, rec, sc, nwin, other),
                                                  t, rec, sc, typed[c]))
        if (i + 1) % 200 == 0 or i + 1 == len(todo):
            print(f"  {i + 1:>5}/{len(todo)} genes  ({time.time() - t0:.0f}s)", flush=True)
    folder = "_genes" if args.split == "test" else "_valgenes"
    for n in names:
        rs = rows[n]
        rng = np.random.default_rng(args.seed)
        sets = ({"all test genes": rs} if args.split == "test" else {"all validation genes": rs})
        summary = {name: {cls: g22.pooled(x, cls, rng) for cls in pp.COL} for name, x in sets.items()}
        any_tx = {name: {cls: g22.pooled_any(x, cls, rng) for cls in pp.COL} for name, x in sets.items()}
        lb, g = n[len(args.name) + 1:].rsplit("_", 1)
        runs_used = args.runs if lb == "ens" else [args.runs[labels.index(lb)]]
        res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "smoke": args.smoke, "run": n, "split": args.split, "variant": g,
               "runs": runs_used, "offsets": OFFSETS, "shifts": SHIFTS, "window": args.window,
               "head_file": f"variant {g} of {', '.join(runs_used)} (scripts/29_scan_variants.py)",
               "head_epoch": "-", "dna_model": "NT-v2-500M", "head_kind": "unet",
               "finetune": "lora", "chromosomes": chroms, "genes_scored": len(rs),
               "skipped": skipped, "windows": int(sum(r["windows"] for r in rs)),
               "tolerance_bases": pp.rep.TOL,
               "bootstrap": {"samples": g22.N_BOOT, "seed": args.seed, "unit": "gene"},
               "near_bases": g22.NEAR, "summary": summary,
               "by_length": g22.by_length(rs, args.seed),
               "mistakes": {cls: g22.mistakes(rs, cls) for cls in pp.COL},
               "summary_any_transcript": any_tx, "old_15_genes": [], "genes": rs}
        out = RESULTS_DIR / (n + folder + ("_smoke" if args.smoke else ""))
        write_json_atomic(out / "genes.json", res)
        g22.write_report(out, res)
        s = next(iter(summary.values()))
        print(f"{n:<28} donors {s['donor']['top_k']} {s['donor']['ci95']}  acceptors "
              f"{s['acceptor']['top_k']} {s['acceptor']['ci95']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="I1/I2: ensembles and shifted-window scans, scored as step 22.")
    ap.add_argument("stage", choices=["scan", "combine"])
    ap.add_argument("--run", help="scan: the trained run (step 21's run name)")
    ap.add_argument("--runs", nargs="+", help="combine: the runs to use")
    ap.add_argument("--labels", nargs="+", help="combine: a short label per run (e.g. s0 s1 s2)")
    ap.add_argument("--name", default="i12", help="combine: first part of the variants' names")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--window", type=int, default=6000, help="combine: the runs' window (flank of short genes)")
    ap.add_argument("--smoke", action="store_true", help=f"{g22.SMOKE_GENES} genes only")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (as step 22)")
    args = ap.parse_args()
    if args.stage == "scan":
        stage_scan(args)
    else:
        stage_combine(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
