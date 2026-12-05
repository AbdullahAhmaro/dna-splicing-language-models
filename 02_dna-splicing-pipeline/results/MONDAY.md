# Per-position splice-site model: what changed this week

_Draft, updated as the runs finish. Every number comes from the file named next to it; the
full record of each run (settings, commands, jobs) is in `docs/EXPERIMENTS.md`._

## The best result so far

**E3: NT-v2-50M fine-tuned (all its weights), 6,000-letter windows, U-Net head.**
On all 3,546 MANE test genes (chr1, 3, 20, 21) it finds **92.5% of donors and 92.4% of
acceptors** (top-k), up from 51% and 42% at the start of the week.
Source: `results/e3_full6000_genes/report.md`.

## The ladder: one change per step

Top-k on all 3,546 test genes (k = the gene's true sites, 2-letter tolerance), with the 95%
interval from 2,000 bootstrap samples of genes; and hits on the earlier 15 genes (127 donors,
127 acceptors).

| step | what changed | donors | 95% | acceptors | 95% | 15 genes | verdict | source |
|---|---|---:|---|---:|---|---:|---|---|
| E0 | start: 600-letter windows, frozen NT-v2-50M, per-token MLP | 0.508 | 0.501–0.515 | 0.421 | 0.414–0.428 | 76 / 66 | baseline | `per_position_genes/` |
| E1 control | new data (whole genes, tiled), still 600 letters | 0.526 | 0.519–0.532 | 0.426 | 0.420–0.432 | 78 / 68 | small gain | `e1_ctx600_genes/` |
| E1b | 2,000 letters (1,998) | 0.647 | 0.641–0.652 | 0.588 | 0.582–0.594 | 88 / 76 | gain | `e1_ctx1998_genes/` |
| E1 | **6,000 letters** | 0.694 | 0.689–0.699 | 0.631 | 0.624–0.637 | 95 / 83 | big gain, kept | `e1_ctx6000_genes/` |
| E2 | **U-Net head** (sees ±250 letters of neighbours) | 0.861 | 0.857–0.865 | 0.863 | 0.859–0.867 | 111 / 115 | big gain, kept | `e2_unet6000_genes/` |
| E2 control | per-token MLP as big as the U-Net (no neighbours) | | | | | | running | `e2_mlp_big_genes/` |
| E3 LoRA | fine-tune NT-v2-50M with LoRA, from E2 | 0.921 | 0.918–0.924 | 0.922 | 0.919–0.925 | 122 / 120 | gain | `e3_lora6000_genes/` |
| E3 full | **fine-tune all of NT-v2-50M**, from E2 | **0.925** | 0.922–0.928 | **0.924** | 0.921–0.927 | 118 / 117 | gain, kept (best) | `e3_full6000_genes/` |
| E4 500M | NT-v2-500M: frozen + U-Net, then fine-tuned | | | | | | running | `e4_500m_*_genes/` |
| E4 2.5B | NT 2.5B: frozen + U-Net, then LoRA | | | | | | queued | `e4_2b5_*_genes/` |

Paired comparisons (both runs on the same genes, 95% interval of the difference): E3 full
beats E2 by +0.064 donors (+0.061 to +0.067) and +0.062 acceptors (+0.059 to +0.065), and
beats E3 LoRA by +0.0039 (+0.0017 to +0.0061) and +0.0024 (+0.0004 to +0.0046). Source:
`results/compare/README.md`.

## One example

![ZNF512B scored by E0, E2 and E3](figures/gene_ZNF512B.png)

ZNF512B, a test gene on chr20 (13,227 letters, transcript start to end) with 16 donors and 16 acceptors
(`figures/gene_ZNF512B.png`, numbers in `figures/gene_ZNF512B.json`; made by
`scripts/23_gene_figure.py`). Each panel is one model's probability of "donor" (blue) and
"acceptor" (orange) at every letter. Triangles mark the true sites; crosses mark the model's
top-k picks that hit no true site.
- **E0** (start of the week) gives many medium peaks, most of them in the wrong places: it finds
  6 of 16 donors and 8 of 16 acceptors.
- **E2** (6,000 letters + U-Net) gives sharp peaks on almost every true site: 15 and 16.
- **E3** (fine-tuned) is sharper still, near 1.0 on the true sites and near 0 elsewhere: 16
  and 14 in this figure.

_Draft note: this figure was made on a smaller GPU card (RTX 3070), where E3's bfloat16
arithmetic differs very slightly from the L40S. One acceptor pick flips, so the figure shows
14 acceptors where E3's report (made on the L40S) has 15. E0 and E2, which use float32, match
their reports exactly. The final figure will be made on the L40S once a GPU is free._

## What each step taught us

- **E1, context.** The model needs to see far. With 6,000 letters instead of 600 it stops
  picking GT/AG letters deep inside introns (59% fewer of those mistakes), and the longest genes
  gain most. The new training data alone (E1 control) adds almost nothing.
- **E1b, the trend.** More context helps every time, but less each step: 2,000 letters already
  gives three quarters of the gain of 6,000.
- **E2, the head.** A head that compares neighbouring positions is worth as much as the extra
  context: +0.17 donors, +0.23 acceptors. Mistakes fall by more than half, and genes of
  100,000 letters and more are now almost as easy as short ones (0.85).
- **E2 control.** _Running: how much of E2's gain is the bigger head, and how much is seeing
  the neighbours._
- **E3, fine-tuning.** Letting the DNA model itself learn the task is the third big step:
  0.86 → 0.92 for both site types, and wrong picks fall by almost half. Fine-tuning all
  weights is a little better than LoRA (by 0.2–0.4 points); both cost about 3.7 h on top of E2.
  Every gene length is now at 0.90–0.93.
- **E4, bigger DNA models.** _Running._
