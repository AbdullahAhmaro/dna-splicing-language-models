#!/usr/bin/env python3
"""
Export a few small test genes, with the cluster's own probabilities for them, so that
scripts/debug_one_example.py can run on the laptop (the laptop has no genome, no MANE file and
no trained model). Runs on the cluster, on the GPU type of the real runs:

    hpc/submit.sh hpc/debug_export.sbatch                       # e3_lora6000, the default genes
    hpc/submit.sh hpc/debug_export.sbatch --run e4_500m_full6000 --genes MAP1LC3A SLPI
Then on the laptop (Git Bash, VPN on): bash hpc/fetch_debug_example.sh

For each gene it does exactly what step 22 (scripts/22_per_position_genes.py) did for it in the
run's report: rec_of (the MANE transcript plus flank), gene_frame (the gene's direction),
scan_gene (the trained model), score_gene (top-k and the mistake groups). It says whether the
row it gets equals the gene's row in results/<run>_genes/genes.json, and writes to data/debug/<run>/:

  <GENE>.json             mane      the MANE Select transcript (as parse_mane gives it)
                          record    the gene record step 22 scans: transcript + flank, letters
                                    of the + strand (rec_of)
                          other_tx  splice sites of other GENCODE transcripts in the region
                                    (genome positions; step 22 uses them to group wrong picks)
                          row       step 22's row for this gene, computed again here (and
                                    row_equals_genes_json: is it the report's row?)
  <GENE>_cluster_probs.npy  (letters, 3) float32: the probabilities this GPU gave, as step 22

Only genes that fill ONE window are allowed (transcript + flank = the model's window, which
happens when the transcript is at most W - 2,000 letters long and W minus its length is even),
so the laptop needs one pass of the model. The default genes are such genes on chr20.
"""

import argparse
import importlib
import json
import subprocess

import numpy as np

from phase1_common import DATA_DIR, EMB_DIR, RESULTS_DIR, ROOT, write_json_atomic

pp = importlib.import_module("21_per_position")          # tokens, DNA model, head, scan_gene
g22 = importlib.import_module("22_per_position_genes")    # rec_of, score_gene, TEST_CHROMS
gdata, sg = pp.gdata, pp.sg                               # parse_mane, parse_gencode, load_chrom; gene_frame

RUN = "e3_lora6000"                    # E3 LoRA: NT-v2-50M + LoRA + U-Net head, 6,000 letters
GENES = ["MAP1LC3A", "RPS21", "LIME1", "SLPI"]   # chr20; MAP1LC3A is the debug script's default


def main():
    ap = argparse.ArgumentParser(description="Export small test genes for the laptop debug script.")
    ap.add_argument("--run", default=RUN, help=f"step 21's run (default {RUN})")
    ap.add_argument("--genes", nargs="+", default=GENES, help="gene symbols (MANE Select)")
    args = ap.parse_args()

    import torch
    from torch import nn
    from transformers import AutoTokenizer

    found = sorted(EMB_DIR.glob(f"*/*/{args.run}/head.pt"))
    if len(found) != 1:
        raise SystemExit(f"run {args.run}: wanted one data/emb/<model>/<data>/{args.run}/head.pt, "
                         f"found {len(found)}")
    head_path = found[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(head_path, map_location=dev)
    pp.use_model(pp.model_key(ck["model"]))
    W = ck["window"]
    lora = ck.get("lora") or {}
    tok = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
    bb = pp.Backbone(torch, dev, ck.get("finetune", "none"), lora.get("rank", 8),
                     lora.get("alpha", 16), ck.get("amp", "fp32") == "bf16")
    bb.load_state(ck.get("backbone"))
    head = pp.build_head(torch, nn, ck.get("head", "mlp"), bb.dim).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    code = subprocess.run(["git", "log", "-1", "--format=%h"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()
    print(f"run {args.run}: {pp.MODEL_NAME}, backbone {ck.get('finetune', 'none')} "
          f"({ck.get('amp', 'fp32')}), head {ck.get('head', 'mlp')}, {W:,}-letter windows, "
          f"kept epoch {ck['epoch']}; device {gpu}; code {code}", flush=True)

    saved = {r["gene"]: r for r in
             json.loads((RESULTS_DIR / f"{args.run}_genes" / "genes.json").read_text())["genes"]}
    print("Parsing MANE and GENCODE ...", flush=True)
    mane = {t["symbol"]: t for t in gdata.parse_mane()
            if t["chrom"] in g22.TEST_CHROMS and len(t["exons"]) >= 2}
    gc_sites, _, _ = gdata.parse_gencode()

    out = DATA_DIR / "debug" / args.run
    chroms = {}
    for sym in args.genes:
        if sym not in mane or sym not in saved or saved[sym]["transcript"] != mane[sym]["transcript_id"]:
            raise SystemExit(f"{sym}: not a test gene of results/{args.run}_genes/genes.json")
        t = mane[sym]
        if t["chrom"] not in chroms:
            chroms[t["chrom"]] = gdata.load_chrom(t["chrom"])
        seq = chroms[t["chrom"]]
        rec = g22.rec_of(t, seq, W)                       # exactly as step 22
        fr = sg.gene_frame(rec)
        if len(fr["seq"]) != W:
            raise SystemExit(f"{sym}: {len(fr['seq']):,} letters, not one window of {W:,}")
        sc, n_win = pp.scan_gene(fr["seq"], head, bb, tok, torch, W)
        ann = np.array(sorted(gc_sites[t["chrom"]]), np.int64)
        a, b = np.searchsorted(ann, [rec["region_start"], rec["region_end"] + 1])
        mane_sites = {e for s, e in t["exons"][:-1]} | {s for s, e in t["exons"][1:]}
        other = [p for p in ann[a:b].tolist() if p not in mane_sites]
        row = g22.score_gene(t, rec, sc, n_win, other)
        same = row == saved[sym]
        print(f"  {sym:<9} {t['chrom']} {'+' if t['strand'] == 1 else '-'}  {n_win} window, "
              f"donors {row['donor']['hits']}/{row['donor']['k']}, acceptors "
              f"{row['acceptor']['hits']}/{row['acceptor']['k']}; same row as genes.json: "
              f"{'yes' if same else 'NO'}", flush=True)
        if not same:
            print(f"    here:        {row}\n    genes.json:  {saved[sym]}", flush=True)
        write_json_atomic(out / f"{sym}.json",
                          {"run": args.run, "gene": sym, "window": W, "device": gpu, "code": code,
                           "head_file": pp.rel(head_path), "mane": t, "record": rec,
                           "other_tx": other, "row": row, "row_equals_genes_json": same})
        np.save(out / f"{sym}_cluster_probs.npy", sc.astype(np.float32))
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
