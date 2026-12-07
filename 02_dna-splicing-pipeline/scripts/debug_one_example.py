#!/usr/bin/env python3
"""
Debug ONE example from start to end: one small test gene through a trained per-position model,
on the laptop CPU. Made to be run line by line in the VS Code debugger: press F5 with the
"debug_one_example" configuration. Breakpoints and what to look at: docs/DEBUG_WALKTHROUGH.md.

    python scripts/debug_one_example.py                 # gene MAP1LC3A, model E3 LoRA (default)
    python scripts/debug_one_example.py --gene SLPI     # another exported gene (- strand)

Model: E3 LoRA, run `e3_lora6000` (docs/EXPERIMENTS.md): NT-v2-50M with LoRA adapters, a U-Net
head, 6,000-letter windows; top-k 0.921 donors / 0.922 acceptors on all 3,546 test genes.
Gene: a small test gene whose transcript plus flank is exactly one window (6,000 letters), so the
whole gene goes through the model in one pass. This is what step 22 does for every test gene.

The code is straight: one step after the other, no functions of its own. Every step calls the
same functions as the real runs: step 21 (token_ids, Backbone, build_head, scan_gene), step 10
(gene_frame), step 11 (unit_table, top_k), step 22 (score_gene). At the end it checks its numbers
against the pipeline's own scan, the cluster's probabilities and the saved cluster report
results/<run>_genes/genes.json.

Needs, not in git (copy once with `bash hpc/fetch_debug_example.sh`, VPN on):
  data/emb/<DNA model>/per_position_tiled6000_80_20/e3_lora6000/head.pt   the trained model
  data/debug/e3_lora6000/<GENE>.json, <GENE>_cluster_probs.npy             made by debug_export.py
NT-v2-50M itself (about 200 MB) is downloaded from Hugging Face the first time.
"""

import argparse
import importlib
import json
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer

from phase1_common import DATA_DIR, EMB_DIR, ROOT

pp = importlib.import_module("21_per_position")          # step 21: tokens, DNA model, head, scan
g22 = importlib.import_module("22_per_position_genes")    # step 22: score_gene (the gene report)
sg = pp.sg                                                # step 10: gene_frame
rep = pp.rep                                              # step 11: unit_table, top_k

ap = argparse.ArgumentParser(description="Debug one test gene end to end, on the CPU.")
ap.add_argument("--gene", default="MAP1LC3A", help="an exported gene (data/debug/<run>/)")
ap.add_argument("--run", default="e3_lora6000", help="step 21's run (default: E3 LoRA)")
args = ap.parse_args()
device = torch.device("cpu")
t_start = time.time()

# STEP 0: the trained model's file. checkpoint is a dict: "state_dict" = the head's weights,
# "backbone" = the LoRA weights of the DNA model, "model" = the DNA model's name, "window" = 6000,
# "head" = "unet", "finetune" = "lora", "lora" = {rank 8, alpha 16}, "amp" = "bf16", "epoch" = 11.
head_file = sorted(EMB_DIR.glob(f"*/*/{args.run}/head.pt"))[0]
checkpoint = torch.load(head_file, map_location=device)
pp.use_model(pp.model_key(checkpoint["model"]))          # step 21 now uses this DNA model (NT-v2-50M)
window = checkpoint["window"]                             # 6000 letters per pass of the model
print(f"STEP 0  model file {pp.rel(head_file)}")
print(f"        {pp.MODEL_NAME}, fine-tuning {checkpoint['finetune']}, head {checkpoint['head']}, "
      f"{window:,}-letter windows, kept epoch {checkpoint['epoch']}, DNA model in {checkpoint['amp']}")

# STEP 1: X, the letters. example = what the cluster exported for this gene (debug_export.py).
# gene_record: the MANE transcript (exon positions in the genome) and the letters of its region
# on the + strand. frame = step 10's gene_frame: the region in the GENE's direction (a - strand
# gene is reverse-complemented) and every site as a position in that string.
example = json.loads((DATA_DIR / "debug" / args.run / f"{args.gene}.json").read_text())
gene_record = example["record"]
frame = sg.gene_frame(gene_record)
x_letters = frame["seq"]                                  # str, 6,000 letters A/C/G/T
tx_start, tx_end = frame["transcript_span"]               # the transcript = letters tx_start .. tx_end-1
print(f"STEP 1  X = x_letters: {args.gene} ({gene_record['chrom']}, "
      f"{'+' if gene_record['strand'] == 1 else '-'} strand), str of {len(x_letters):,} letters; "
      f"transcript = letters {tx_start:,}..{tx_end - 1:,}, the rest is flank")
print(f"        starts {x_letters[:30]}...")

# STEP 2: Y, the true labels. true_donors: the last exon letter before each intron; true_acceptors:
# the first exon letter after each intron (lists of positions in x_letters). y_true: (6000,) int,
# one label per letter: 0 none, 1 acceptor, 2 donor.
true_donors = frame["donors"]
true_acceptors = frame["acceptors"]
y_true = np.zeros(len(x_letters), np.int64)
y_true[true_acceptors] = 1
y_true[true_donors] = 2
print(f"STEP 2  Y = y_true: {y_true.shape}, {int((y_true == 0).sum()):,} none, "
      f"{int((y_true == 1).sum())} acceptors at {true_acceptors}, {int((y_true == 2).sum())} donors at "
      f"{true_donors}")
for d in true_donors:
    print(f"        donor {d:>5}: {x_letters[d - 7:d + 1]}|{x_letters[d + 1:d + 9]}  (exon|intron, GT after the cut)")

# STEP 3: token ids. NT-v2 reads 6 letters per token: <cls> + 6,000 / 6 = 1,000 tokens.
# input_ids: (1, 1001) int64 (batch of 1 window, tokens). tokens: the same as text, to read them.
tokenizer = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
input_ids = torch.from_numpy(pp.token_ids([x_letters], tokenizer, window))
tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
print(f"STEP 3  input_ids {tuple(input_ids.shape)}: first ids {input_ids[0, :4].tolist()} = {tokens[:4]}")
print(f"        letter b is in token b // 6 + 1 (the +1 is <cls>); donor {true_donors[0]} is in "
      f"token {true_donors[0] // 6 + 1} = {tokens[true_donors[0] // 6 + 1]!r}")

# STEP 4: the DNA model (NT-v2-50M + its trained LoRA weights), last layer.
# backbone_out: (1, 1001, 512) float32, one vector of 512 numbers per token (<cls> first).
dna_model = pp.Backbone(torch, device, checkpoint["finetune"], checkpoint["lora"]["rank"],
                        checkpoint["lora"]["alpha"], bf16=checkpoint["amp"] == "bf16")
dna_model.load_state(checkpoint["backbone"])
with torch.no_grad():
    backbone_out = dna_model(input_ids)
print(f"STEP 4  backbone_out {tuple(backbone_out.shape)} (batch, tokens, numbers per token), "
      f"{dna_model.lora_layers} layers with LoRA")

# STEP 5: the head (the U-Net). It drops <cls>, looks at about +-250 letters around each token,
# and gives 6 letters x 3 scores per token. head_out: (1, 6000, 3) float32 raw scores (logits),
# columns [none, acceptor, donor].
head = pp.build_head(torch, nn, checkpoint["head"], dna_model.dim).to(device)
head.load_state_dict(checkpoint["state_dict"])
head.eval()                                               # dropout off, as in scoring
with torch.no_grad():
    head_out = head(backbone_out)
print(f"STEP 5  head_out {tuple(head_out.shape)} (batch, letters, 3 raw scores)")

# STEP 6: probabilities. Softmax over the 3 scores of each letter, so each row sums to 1.
# probs: (6000, 3) float32, row b = [P(none), P(acceptor), P(donor)] of letter b. The runs store
# probabilities as float16 (about 3 digits; step 21's predict), so this does the same.
probs = torch.softmax(head_out, dim=-1)[0].numpy()
probs = probs.astype(np.float16).astype(np.float32)
print(f"STEP 6  probs {probs.shape}: rows sum to 1 (largest error {np.abs(probs.sum(1) - 1).max():.1e})")
for d in true_donors:
    print(f"        letter {d:>5} (true donor): [none, acceptor, donor] = "
          f"[{probs[d, 0]:.4f}, {probs[d, 1]:.4f}, {probs[d, 2]:.4f}]")

# STEPS 7-10, once for donors (column 2) and once for acceptors (column 1). This is the top-k of
# every report: step 11's top_k, called for each gene by step 22 (score_gene).
letter_index = np.arange(len(x_letters))                  # 0 .. 5999: one scoring unit per letter
topk_score = {}
for cls in ["donor", "acceptor"]:
    col = pp.COL[cls]                                     # 2 = donor, 1 = acceptor
    true_sites = frame[cls + "s"]                         # positions of the true sites of this class
    site_probs = probs[:, col]                            # (6000,) P(this class) at every letter

    # STEP 7: k = the number of true sites of this class in the gene. The model gets k picks.
    k = len(true_sites)
    print(f"STEP 7  {cls}s: k = {k} true {cls}s at {true_sites}")

    # STEP 8: sort. Only letters of the transcript can be picked (unit_table keeps them):
    # scores_in_tx (n,) = their probabilities, first_letter / last_letter (n,) = their positions
    # (the same, one letter per unit). order: indices of scores_in_tx, highest first, exactly as
    # in top_k (11_scan_report.py:102). ranked: the letters, best first.
    scores_in_tx, first_letter, last_letter = rep.unit_table(site_probs, letter_index, tx_start, tx_end)
    order = np.argsort(-scores_in_tx, kind="stable")
    ranked = first_letter[order]
    print(f"STEP 8  best 6 letters by P({cls}): "
          + ", ".join(f"{b} ({site_probs[b]:.4f})" for b in ranked[:6]))

    # STEP 9: pick the k best letters, skipping one within 2 letters of a letter already picked.
    # A pick is a hit if a true site is within 2 letters of it (each true site counts once).
    # picked: list of k positions; hits: (k,) bool, True where the pick found a true site.
    # Press F11 on the top_k line to step into it and watch the sorting and picking.
    n_hits, picks, pick_is_hit = rep.top_k(scores_in_tx, first_letter, last_letter, true_sites, k)
    picked = [a for a, _ in picks]
    hits = np.array(pick_is_hit)
    _, missed = g22.matched(picks, true_sites)            # the true sites no pick found (a set)
    print(f"STEP 9  picked = {picked}, hits = {hits.tolist()}")
    for b in sorted(missed):
        near = site_probs[max(b - rep.TOL, 0):b + rep.TOL + 1].max()
        print(f"        missed: true {cls} {b}, P({cls}) there {site_probs[b]:.4f} (highest within "
              f"2 letters {near:.4f}), place {int(np.flatnonzero(ranked == b)[0]) + 1} in ranked")

    # STEP 10: the gene's top-k score = hits / k. (Over many genes, step 22 adds up all hits and
    # all k first: sum(hits) / sum(k), 22_per_position_genes.py:152.)
    topk_score[cls] = hits.sum() / k
    print(f"STEP 10 top-k {cls}s = {int(hits.sum())} / {k} = {topk_score[cls]:.3f}")

# STEP 11: checks.
# (a) The pipeline's own gene scan (step 21's scan_gene, as step 22 calls it) on the same letters
#     must give exactly these probabilities. pipeline_probs: (6000, 3).
pipeline_probs, n_windows = pp.scan_gene(x_letters, head, dna_model, tokenizer, torch, window)
diff_pipeline = float(np.abs(pipeline_probs - probs).max())
# (b) The cluster's probabilities for this gene (debug_export.py, same code on the L40S GPU).
#     The DNA model runs in bfloat16 (about 3 digits) there and here; CPU and GPU round
#     differently, so the probabilities differ a little. cluster_probs: (6000, 3).
cluster_probs = np.load(DATA_DIR / "debug" / args.run / f"{args.gene}_cluster_probs.npy")
diff_cluster = float(np.abs(cluster_probs - probs).max())
worst_letter = int(np.abs(cluster_probs - probs).max(1).argmax())
# (c) The gene's row in the saved cluster report (results/<run>_genes/genes.json, in git): hits,
#     picks, wrong-pick groups, missed sites. step 22's score_gene, here on the laptop, from the
#     cluster's probabilities (must be exactly the saved row) and from the laptop's probabilities.
saved_rows = json.loads((ROOT / "results" / f"{args.run}_genes" / "genes.json").read_text())["genes"]
saved_row = [r for r in saved_rows if r["gene"] == args.gene][0]
cluster_row = g22.score_gene(example["mane"], gene_record, cluster_probs, n_windows, example["other_tx"])
laptop_row = g22.score_gene(example["mane"], gene_record, probs, n_windows, example["other_tx"])
print("STEP 11 checks")
print(f"        (a) pipeline's scan_gene ({n_windows} window): largest difference {diff_pipeline:.1e}")
print(f"        (b) cluster's probabilities ({example['device']}): largest difference {diff_cluster:.4f}, "
      f"at letter {worst_letter}: here [" + ", ".join(f"{v:.4f}" for v in probs[worst_letter])
      + "], cluster [" + ", ".join(f"{v:.4f}" for v in cluster_probs[worst_letter]) + "]")
print("        (c) the saved report's row, scored here from the cluster's probabilities: "
      + ("the same" if cluster_row == saved_row else "DIFFERENT"))
for cls in ["donor", "acceptor"]:
    print(f"        (c) {cls}s: hits from the laptop's probabilities {laptop_row[cls]['hits']} / "
          f"{laptop_row[cls]['k']}, saved report {saved_row[cls]['hits']} / {saved_row[cls]['k']}")
different = [f"{cls}.{key}: here {laptop_row[cls][key]}, saved {saved_row[cls][key]}"
             for cls in ["donor", "acceptor"] for key in saved_row[cls]
             if laptop_row[cls][key] != saved_row[cls][key]]
print("        (c) the saved report's row, scored from the laptop's probabilities: "
      + ("the same" if laptop_row == saved_row else "differs only in " + "; ".join(different)))
print(f"done in {time.time() - t_start:.0f} s")
