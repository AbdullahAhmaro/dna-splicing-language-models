# Per-position splice-site model: what changed this week

_Draft, updated as the runs finish. Every number comes from the file named next to it; the
full record of each run (settings, commands, jobs) is in `docs/EXPERIMENTS.md`._

## The best result so far

**E2: 6,000-letter windows and a small U-Net head**, on the frozen NT-v2-50M.
On all 3,546 MANE test genes (chr1, 3, 20, 21) it finds **86% of donors and 86% of
acceptors** (top-k), up from 51% and 42% at the start of the week.
Source: `results/e2_unet6000_genes/report.md`.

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
| E2 | **U-Net head** (sees ±250 letters of neighbours) | **0.861** | 0.857–0.865 | **0.863** | 0.859–0.867 | **111 / 115** | big gain, kept | `e2_unet6000_genes/` |
| E2 control | per-token MLP as big as the U-Net (no neighbours) | | | | | | running | `e2_mlp_big_genes/` |
| E3 LoRA | fine-tune NT-v2-50M with LoRA, from E2 | | | | | | running | `e3_lora6000_genes/` |
| E3 full | fine-tune all of NT-v2-50M, from E2 | | | | | | running | `e3_full6000_genes/` |
| E4 | best recipe on NT-v2-500M, then NT 2.5B | | | | | | to do | |

## One example

_Figure to come: `results/figures/gene_ZNF512B.png`, one test gene (16 donors, 16 acceptors)
scored by E0 and by the best model. E0 finds 6 donors and 8 acceptors; E2 finds 15 and 16._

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
- **E3, fine-tuning.** _Running._
- **E4, bigger DNA models.** _To do._
