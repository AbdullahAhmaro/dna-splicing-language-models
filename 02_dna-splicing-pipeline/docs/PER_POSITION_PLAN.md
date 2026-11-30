# Plan: one pass, 600 answers (the "where" model)

_Plan only, nothing built yet._

**Today:** the window classifier answers one question per window, "what is base 300?". To find
sites along a gene we slide the window one base at a time, so a 10,000-base gene costs 10,000
passes of the big model.

**Goal:** read a 600-letter window **once** and get **600 answers**, one per base: none,
acceptor or donor. The splice site can be anywhere in the window, not always at base 300.

## 1. Labels

- **Y is a list of 600 numbers**, one per base: 0 none, 1 acceptor (first base of an exon),
  2 donor (last base of an exon). These are the same rules as today, applied to every base.
- **Windows.** For every MANE Select site, cut one window with the site at a **random position**
  (seeded), so it is not always at 300. Every other MANE site that falls inside the window is
  labelled too, so a window can hold more than one site. Add some windows with no site (from
  exon and intron interiors, as the current none class) so the model also sees empty windows.
- **Direction.** Cut windows in the gene's direction (reverse-complement − strand genes, as
  `10_scan_gene.py` does), so a donor is always GT after the exon.
- **Other transcripts.** A base that is a site of a non-MANE GENCODE transcript is real but not
  in Y. Mark it (and its neighbours within 2 bases) "ignore" (`-100` in PyTorch), so the model is
  not punished for finding it.
- **Split.** The same split by chromosome as task 3 (`splice_sites_genome_80_20`): train = 19
  chromosomes, validation = chr2, test = chr1, chr3, chr20, chr21. Built by a new option in
  `16_genome_dataset.py`, which already has the sites, the genome and the GENCODE check.

## 2. From 6-letter tokens back to single bases

NT-v2 cuts 600 letters into **100 tokens of 6 letters**, from base 0, plus `<cls>` in front.
Token *t* (1 to 100) covers bases 6(*t*−1) to 6(*t*−1)+5, so base *b* lives in token
*b* // 6 + 1, at place *b* % 6 inside it. (Check: base 300 is in token 51 at place 0, which is
what `scripts/inspect_shapes.py` prints.)

```
hidden states (101, 512) -> drop <cls> -> (100, 512)
-> each token gives 6 x 3 numbers: Linear(512 -> 18) -> (100, 18)
-> reshape -> (100, 6, 3) -> (600, 3)     row b = [none, acceptor, donor] scores of base b
```

Rules this needs: windows of exactly 600 (a multiple of 6) and only A/C/G/T (an `N` or a shorter
window would make 1-letter tokens and shift the map). The code checks that the tokens spell the
window, as `10_scan_gene.window_pairs` does now.

## 3. Head

- **Version 1:** a small MLP applied to every token: Linear 512→256, ReLU, Dropout 0.2,
  Linear 256→18, then the reshape above. About 136,000 weights, half of today's head
  (263,000).
- **Version 2, if version 1 is weak at token edges:** after the reshape, a 1-D convolution over
  the 600 bases (kernel 11), so each base also sees the scores of its neighbours across a token
  boundary.
- **Backbone frozen**, as now. Caching the vectors would take 100 KB per window (about 30 GB
  for 300,000 windows), so the frozen backbone runs on the GPU in every step instead (under
  `no_grad`); only the head learns.

## 4. Loss

- **Cross-entropy at every base**, averaged over the 600 bases (ignored bases left out). One
  window gives 600 small classification problems.
- **Imbalance:** only 1 or 2 bases in a 600-base window are sites. Start with plain
  cross-entropy (SpliceAI trains this way). If the model learns to always say "none", give
  acceptor and donor larger weights in the loss and choose the weight on the validation top-k
  (below).
- Training otherwise as `03_train_head.py`: Adam, early stopping on validation loss, and a loss
  curve per run (`results/<run>/figures/loss_curve.png`).

## 5. How top-k is scored

- **Windows (test chromosomes):** for donors, let k = the number of true donor bases in all
  test windows. Take the k bases with the highest donor probability; top-k accuracy = the share
  that are true donors. Same for acceptors. Also: PR-AUC, and for one-site windows, how often
  the highest-scoring base is the site (exactly, and within 2 bases).
- **Whole genes, against today's numbers:** scan each gene with 600-base windows that overlap
  by 300 and keep the middle 300 bases of each (so no base is scored at a window edge). Then
  score with the existing `11_scan_report.top_k` on the same 15 genes (k = true sites per gene,
  2-base tolerance). Today's sliding-window classifier gets donors 50/127 = 0.39 and acceptors
  24/127 = 0.19 there (`results/position_scan_summary.md`, NT-v2-50M, 600-nt windows). The new
  model needs about 1/300 of the passes, so it can also be scored on many more test genes.
