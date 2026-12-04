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
| E1 | longer context: 6,000-letter windows | **done: big gain, kept** |
| E1b | 2,000-letter windows (1,998), for the trend | running |
| E2 | better head: a small 1-D U-Net over the tokens (SegmentNT-style), on 6,000 letters | running |
| E3 | fine-tune the backbone (LoRA, then full) | to do |
| E4 | scale: NT-v2 500M, then NT 2.5B (LoRA) | to do |

## Results so far

All test genes = 3,546 MANE genes on chr1, 3, 20, 21 (95% interval over genes).

| run | what changed | all genes: donors | 95% | acceptors | 95% | 15 genes: donors | acceptors |
|---|---|---:|---|---:|---|---:|---:|
| E0 `per_position` | baseline | 0.508 | 0.501–0.515 | 0.421 | 0.414–0.428 | 76/127 (0.60) | 66/127 (0.52) |
| E1 control `e1_ctx600` | tiled genes, 600 letters | 0.526 | 0.519–0.532 | 0.426 | 0.420–0.432 | 78/127 (0.61) | 68/127 (0.54) |
| **E1 `e1_ctx6000`** | tiled genes, **6,000 letters** | **0.694** | 0.689–0.699 | **0.631** | 0.624–0.637 | **95/127 (0.75)** | **83/127 (0.65)** |

Best so far: **E1 `e1_ctx6000`**.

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

**Runs.** Job 73069 (`e1_ctx6000`, 7 h 36 min) and job 73070 (`e1_ctx600`, 4 h 25 min), both on
one L40S, code `efc0c63`. Smoke runs first: jobs 73038, 73039. A check that the rewritten code
still gives the first run's numbers: job 72997 (same losses and scores as the old smoke run).
Data: `results/genome_dataset_per_position_tiled6000_80_20.md` (153,657 train windows, 922 million
letters, 1 donor per 6,900 letters; 3,200 of chr2's 17,242 windows for validation).

**Results** (`results/e1_ctx6000/`, `results/e1_ctx6000_genes/`, `results/e1_ctx600/`,
`results/e1_ctx600_genes/`):

| score | E0 baseline | E1 control (600) | **E1 (6,000)** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.508 (0.501–0.515) | 0.526 (0.519–0.532) | **0.694 (0.689–0.699)** |
| all test genes, acceptors top-k | 0.421 (0.414–0.428) | 0.426 (0.420–0.432) | **0.631 (0.624–0.637)** |
| 15 genes, donors | 76/127 | 78/127 | **95/127** |
| 15 genes, acceptors | 66/127 | 68/127 | **83/127** |
| test windows, top-k donor / acceptor | 0.699 / 0.603 | 0.656 / 0.556 | **0.769 / 0.704** |
| test windows, PR-AUC donor / acceptor | 0.757 / 0.640 | 0.700 / 0.575 | **0.845 / 0.769** |
| one-site test windows: top letter is the site, donor / acceptor | 0.79 / 0.66 | 0.77 / 0.65 | **0.91 / 0.85** |
| wrong picks: far GT/AG in an intron, donor / acceptor | 13,718 / 16,664 | 11,568 / 14,643 | **5,645 / 6,917** |
| wrong picks: GT/AG within 50 letters of a real site | 557 / 820 | 1,042 / 1,431 | 1,898 / 3,021 |
| all wrong picks, donor / acceptor | 17,751 / 20,910 | 17,118 / 20,732 | **11,039 / 13,325** |
| kept epoch (of run) | 10 (30) | 55 (75) | 40 (60) |
| training time | 1.7 h | 4.2 h | 6.9 h |
| DNA-model windows to scan all genes | 753,935 | 753,935 | 73,949 |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E0 | E1 control | **E1 (6,000)** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.68 / 0.56 | 0.65 / 0.51 | **0.72 / 0.65** |
| 4–25 kb | 1,436 | 0.59 / 0.50 | 0.59 / 0.48 | **0.74 / 0.68** |
| 25–100 kb | 1,302 | 0.52 / 0.43 | 0.54 / 0.44 | **0.70 / 0.64** |
| 100 kb and over | 537 | 0.42 / 0.34 | 0.45 / 0.36 | **0.64 / 0.58** |

Notes:
- The 6,000 run's test windows are 81,334 of 81,345 (11 could not be read inside 6,000 letters of
  genome). E0 on exactly these windows: 0.699 / 0.603, PR-AUC 0.757 / 0.640 (unchanged).
- The control is worse than E0 on the test windows but better on whole genes. The test windows
  were cut around sites (a site every ~300 letters); genes have a site every ~6,000. A model
  trained on tiled genes is tuned to genes, so the gene score is the one to trust.
- Validation loss went from 0.00104 (epoch 1) to 0.00067 (kept epoch 40): the old min delta of
  0.0001 would have been 10–15% of the loss, so setting it to 0 was needed.
- Probabilities are lower than E0's (sites are rarer in the training data), e.g. the example
  window's true acceptor gets 0.27 (E0: 0.74), but it is now the top acceptor letter, well
  ahead of the AG 23 letters before it (0.012), which beat it in E0. Top-k only uses the order.

What this means:
1. **Context is the big win.** Same data, same training, only 6,000 letters instead of 600: donors
   0.53 → 0.69 and acceptors 0.43 → 0.63 on all 3,546 test genes. The tiled data alone adds little
   (+0.02 / +0.005).
2. **It fixes the main mistake.** Wrong picks at far intron GT/AG letters fall by 59% (donors) and
   58% (acceptors). The longest genes (100 kb and over) gain most: +0.23 / +0.24.
3. **What is left** are GT/AG letters close to real sites and sites of other transcripts, which
   now make a larger share of the mistakes. Scanning a gene also takes 10× fewer DNA-model passes.

---

## E1b. 2,000-letter windows, for the trend (`e1_ctx1998`)

**Why.** With 600 and 6,000 letters known, a middle point shows whether the gain grows
smoothly with context. 2,000 is not a whole number of 6-letter tokens, so the window is 1,998
letters (333 tokens). **What changes from E1:** only `--window 1998`: the same tiled data, each
6,000-letter window cut into 3 pieces of 1,998 (6 letters dropped per window, 0.1%), the same
letters per epoch, per batch (38 windows = 75,924 letters) and in validation. Test windows get
699 more letters on each side; whole genes use 1,998-letter windows every 999 letters.

```bash
hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx1998 per_position_tiled6000_80_20 --window 1998 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**Results:** _running._

---

## E2. Better head: a 1-D U-Net over the tokens (`e2_unet6000`)

**Why.** The MLP scores each token on its own vector only. Many remaining mistakes are GT/AG
letters close to a real site; a head that compares neighbouring tokens can learn "there is a
better site 20 letters away". SegmentNT (the NT authors' per-letter model) uses a 1-D U-Net on
the NT vectors for this.

**What changes from E1 (6,000):** only the head. `--head unet`: each token's vector is projected
to 64 channels, a small 1-D U-Net runs over the tokens (64 → 128 → 256 channels, two halvings,
kernel 5, skip connections), and each token then gives 6 letters × 3 classes as before. Each
letter now sees ±42 tokens (±250 letters) of vectors. 1.37 million weights (MLP: 136,000).
Same backbone, data, window, recipe, early stopping and scoring as `e1_ctx6000`.

```bash
hpc/submit.sh hpc/pp_experiment.sbatch e2_unet6000 per_position_tiled6000_80_20 --head unet --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**Results:** _running._
