# Improving the per-position model, one change at a time

Goal: make the per-position ("where") model better, one change per experiment, so every gain
has a reason. Every experiment is scored the same way:

- **All test genes:** every MANE Select gene with an intron on chr1, chr3, chr20, chr21
  (3,546 genes), top-k per gene (k = true sites, 2-letter tolerance), pooled over genes, with a
  95% interval from 2,000 bootstrap samples of genes. Script: `scripts/22_per_position_genes.py`.
- **The 15 genes** of `results/position_scan_summary.md`, next to the old sliding classifier.
  Script: `scripts/21_per_position.py`.
- **Test windows** (81,345 windows of 600 letters): top-k and PR-AUC. Script: step 21.

Each run has its own folders: `results/<run>/` (step 21) and `results/<run>_genes/` (step 22).
Jobs: `hpc/pp_experiment.sbatch` (step 21, then step 22), on the L40S, at most 2 GPUs at once,
a smoke run before every real run.

The ladder (NT-v2 50M first, as the advisor asked):

| step | change | status |
|---|---|---|
| E0 | baseline: 600-letter windows, frozen NT-v2-50M, per-token MLP | done |
| E1 | longer context: 6,000-letter windows (then 2,000 for the trend) | running |
| E2 | better head: a small 1-D conv / U-Net over the letters | to do |
| E3 | fine-tune the backbone (LoRA, then full) | to do |
| E4 | scale: NT-v2 500M, then NT 2.5B (LoRA) | to do |

## Results so far

| run | what changed | all genes: donors | 95% | acceptors | 95% | 15 genes: donors | acceptors |
|---|---|---:|---|---:|---|---:|---:|
| E0 `per_position` | baseline | **0.508** | 0.501–0.515 | **0.421** | 0.414–0.428 | 76/127 (0.60) | 66/127 (0.52) |

---

## E0. Baseline (`per_position`)

- **What:** 600-letter windows, each cut around one MANE splice site at a random place (89%),
  or with no site (11%). Frozen NT-v2-50M; a small MLP on every token gives 6 letters × 3
  classes. Data: `per_position_80_20` (297,132 train windows, chr2 for validation).
- **Settings:** Adam, learning rate 0.001, batch 128 windows (76,800 letters), cross-entropy at
  every letter, early stopping on validation loss (patience 20, min delta 0.0001); kept epoch 10
  of 30. About 200 s per epoch on one L40S. Job 71097 (training), job 72489 (all genes).
- **Whole genes:** 600-letter windows every 300 letters, each letter from the window where it is
  most central (the middle 300).

| score | donors | acceptors | source |
|---|---:|---:|---|
| all 3,546 test genes, top-k | 0.508 (0.501–0.515) | 0.421 (0.414–0.428) | `results/per_position_genes/report.md` |
| 15 genes, top-k | 76/127 = 0.60 | 66/127 = 0.52 | `results/per_position/report.md` |
| test windows, top-k | 0.699 | 0.603 | `results/per_position/runs.json` |
| test windows, PR-AUC | 0.757 | 0.640 | same |

What this means:
1. The model sees the real site most of the time, but in long genes a few intron GT/AG letters
   score higher.
2. 77–80% of wrong picks are a GT or AG far (over 50 letters) from any real site, inside an intron.
3. Long genes are harder: donors 0.68 under 4 kb, 0.42 at 100 kb and over.

---

## E1. Longer context: 6,000-letter windows (`e1_ctx6000`)

**Why.** The main mistake is intron GT/AG letters far from any real site. In a 600-letter
window the model sees only 300 letters on each side, often not even the nearest exon. With
6,000 letters it sees about 3,000 on each side: whole exons, intron lengths, the next site.
NT-v2 takes up to 2,048 tokens (12,000 letters), so 1,000 tokens is within its range.

**What changes.** Three things have to change together to use 6,000-letter windows. Each is
listed, and the control run below separates the first from the other two.

1. **Context:** the model reads 6,000 letters (1,000 tokens) at once and predicts all 6,000.
2. **Data:** 6,000-letter windows cut around single sites would overlap ten times over. So the
   genes are **tiled** instead: every MANE gene with an intron, plus 1,000 letters on each side,
   cut into back-to-back 6,000-letter windows from a random start (as SpliceAI does). Every
   letter of every gene is seen once per pass, and intron GT/AG look-alikes appear as often as in
   real genes. Same labels, same split, same "ignore" rule. Built by
   `16_genome_dataset.py --per-position --tile 6000` into `per_position_tiled6000_80_20`.
3. **Early stopping threshold:** on tiled genes sites are about 10 times rarer per letter (1 per
   ~6,000 letters instead of ~600), so the loss is about 10 times smaller and the old fixed
   threshold (0.0001) would stop training almost at once. Min delta is set to 0 (keep the epoch
   with the lowest validation loss).

**Kept the same as E0:** frozen NT-v2-50M at the same revision, the same head (136,000
weights), Adam 0.001, cross-entropy at every letter, patience 20, at most 100 epochs, seed 0,
the same letters per epoch (178,279,200 = one pass of E0), the same letters per batch
(13 windows × 6,000 = 78,000, against 76,800), the same number of validation letters
(3,200 windows × 6,000 = 19,197,600, a seeded subset of chr2), and the same test scoring.

**Control run (`e1_ctx600`).** The same tiled windows, cut into 600-letter pieces, trained with
exactly the same settings. Same letters, labels and batches; only the context is 600 instead of
6,000. So:
- `e1_ctx6000` vs `e1_ctx600` = the effect of **context** alone,
- `e1_ctx600` vs E0 = the effect of the **tiled data** (and min delta 0).

**Scoring with longer windows.**
- Whole genes: 6,000-letter windows every 3,000 letters, each letter from the window where it is
  most central (the middle 3,000), as E0 kept the middle half. Genes shorter than 6,000 letters
  get more flank so they fill one window.
- Test windows: the same 81,345 windows of 600 letters, each read inside 6,000 letters of genome
  (2,700 more on each side) and scored on its middle 600. So the table compares directly with E0.

**Exact commands** (from `~/dna-splicing/02_dna-splicing-pipeline`):

```bash
hpc/submit.sh hpc/per_position_data.sbatch --name per_position_tiled6000_80_20 --tile 6000
hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx6000 per_position_tiled6000_80_20 --smoke --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx6000 per_position_tiled6000_80_20 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx600 per_position_tiled6000_80_20 --window 600 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**Results:** _running._
