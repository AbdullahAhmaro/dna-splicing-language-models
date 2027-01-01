# Improving the per-position model, one change at a time

Goal: make the per-position ("where") model better, one change per experiment, so every gain
has a reason. Every experiment is scored the same way:

- **All test genes:** every MANE Select gene with an intron on chr1, chr3, chr20, chr21
  (3,546 genes), top-k per gene (k = true sites, 2-letter tolerance), pooled over genes, with a
  95% interval from 2,000 bootstrap samples of genes. Script: `scripts/22_per_position_genes.py`.
- **The 15 genes** of `results/position_scan_summary.md`, next to the old sliding classifier.
  Script: `scripts/21_per_position.py`.
- **Test windows** (81,345 windows of 600 letters): top-k and PR-AUC. Script: step 21.
- **Paired comparison** of two runs on the same test genes (from E3 on): the 95% interval of the
  difference, from 2,000 bootstrap samples of genes with both runs scored on the same sample.
  Much narrower than the two runs' own intervals. Script: `scripts/24_compare_runs.py`; table of
  all comparisons: `results/compare/README.md`.

Each run has its own folders: `results/<run>/` (step 21) and `results/<run>_genes/` (step 22).
Jobs: `hpc/pp_experiment.sbatch` (step 21, then step 22), on the L40S, at most 2 GPUs at once,
a smoke run before every real run.

## Config files (from 7 Dec 2026)

Every run of the ladder has a config file, `configs/<run>.yaml`, with all its settings: the DNA
model (Hub name, fixed revision, most tokens, short name), the data, the window, the head, the
fine-tuning (mode, LoRA rank and alpha, learning rate, weight decay, clipping, starting head) and
the training (precision, class weights, epochs, patience, min delta, letters per epoch, per batch
and in validation, micro-batch, seed). Steps 21 and 22 read it with `--config`
(`scripts/run_config.py`); arguments given after it override it, e.g. `--smoke` or `--run`.

```bash
hpc/submit.sh hpc/pp_experiment.sbatch configs/e3_lora6000.yaml --smoke     # smoke run first
hpc/submit.sh hpc/pp_experiment.sbatch configs/e3_lora6000.yaml             # the real run
```

**A new DNA model or run is a new YAML file, no code change:** copy a config, give the new
model's Hub name, revision, most tokens and short name (and a new run name). The code reads
NT-style models (6-letter tokens, an ESM-type encoder), so that is what "any model" means here.
The commands written out further down are the runs as they were made; each now has its config.

**Nothing changed: the checks** (7 Dec 2026, one L40S per smoke run; smoke runs are not results).
Two runs are compared with `python scripts/compare_results.py <run a> <run b>`: every number in
`runs.json` (step 21) and `genes.json` (step 22), leaving out dates, times, run names and paths.

| check | result |
|---|---|
| `python scripts/check_configs.py`: each config file against the settings its run wrote in `results/<run>/runs.json` | **all 13 the same** |
| E0 smoke from `configs/per_position.yaml` (job 81280) against the E0 smoke run of 4 Dec (job 71096) | step 21: **the same numbers** (losses, top-k, PR-AUC, gene counts). Only two descriptive texts are longer now, and today's `runs.json` has 22 more fields. (The 4 Dec step 22 smoke scored the real E0 head, so it cannot be compared.) |
| E0 smoke: from the config (job 81280) against the settings given one by one, same code (job 81282) | steps 21 and 22: **identical**, every number and text |
| E3 precision check, no training (`configs/e3_check_bf16.yaml`, job 81286, against one by one, job 81287) | steps 21 and 22: **identical** |
| E3 LoRA smoke with `--deterministic`: from the config (job 81284) against one by one (job 81285) | steps 21 and 22: **identical** (top-k 0.8847 / 0.8661) |
| E3 LoRA smoke without `--deterministic`: from the config (81281), one by one today (81283), one by one on 5 Dec (76066) | all three differ a little, the two one-by-one runs too: donors top-k 0.8825, 0.8847, 0.8847; acceptors 0.8638, 0.8683, 0.8661 |

So the config files change nothing. The last row is not caused by them: training E3 on the GPU
does not repeat bit for bit. Some GPU steps (for example the convolutions' gradients in cuDNN) add
numbers up in a different order on each run, and the tiny differences grow over the training
steps. The E0 smoke run (MLP head) repeats exactly (4 Dec and today). Step 21's `--deterministic`
switch (PyTorch's deterministic algorithms, a little slower) makes a run repeat exactly, as the
fifth row shows; the ladder's runs were made without it.

The ladder (NT-v2 50M first, as the advisor asked):

| step | change | status |
|---|---|---|
| E0 | baseline: 600-letter windows, frozen NT-v2-50M, per-token MLP | done |
| E1 | longer context: 6,000-letter windows | **done: big gain, kept** |
| E1b | 2,000-letter windows (1,998), for the trend | done: between 600 and 6,000 |
| E2 | better head: a small 1-D U-Net over the tokens (SegmentNT-style), on 6,000 letters | **done: big gain, kept** |
| E2 control | a per-token MLP with as many weights as the U-Net (`e2_mlp_big`): size or neighbours? | done: size alone gives nothing; E2's gain is from the neighbours |
| E3 | fine-tune the backbone (LoRA and full), on 6,000 letters + U-Net | **done: gain, kept (full)** |
| E4 | scale: NT-v2 500M, then NT 2.5B (frozen + U-Net first, then fine-tuned) | 500M frozen done: gain; **500M fine-tuned done: gain, best**; 2.5B frozen and 2.5B LoRA done: both below the 500M, not kept |

## Results so far

All test genes = 3,546 MANE genes on chr1, 3, 20, 21 (95% interval over genes).

| run | what changed | all genes: donors | 95% | acceptors | 95% | 15 genes: donors | acceptors |
|---|---|---:|---|---:|---|---:|---:|
| E0 `per_position` | baseline | 0.508 | 0.501–0.515 | 0.421 | 0.414–0.428 | 76/127 (0.60) | 66/127 (0.52) |
| E1 control `e1_ctx600` | tiled genes, 600 letters | 0.526 | 0.519–0.532 | 0.426 | 0.420–0.432 | 78/127 (0.61) | 68/127 (0.54) |
| E1b `e1_ctx1998` | tiled genes, 1,998 letters | 0.647 | 0.641–0.652 | 0.588 | 0.582–0.594 | 88/127 (0.69) | 76/127 (0.60) |
| E1 `e1_ctx6000` | tiled genes, **6,000 letters** | 0.694 | 0.689–0.699 | 0.631 | 0.624–0.637 | 95/127 (0.75) | 83/127 (0.65) |
| E2 `e2_unet6000` | 6,000 letters, **U-Net head** | 0.861 | 0.857–0.865 | 0.863 | 0.859–0.867 | 111/127 (0.87) | 115/127 (0.91) |
| E2 control `e2_mlp_big` | 6,000 letters, per-token MLP as big as the U-Net | 0.686 | 0.681–0.692 | 0.628 | 0.621–0.634 | 98/127 (0.77) | 91/127 (0.72) |
| E3 LoRA `e3_lora6000` | E2 + DNA model fine-tuned with LoRA | 0.921 | 0.918–0.924 | 0.922 | 0.919–0.925 | 122/127 (0.96) | 120/127 (0.94) |
| E3 full `e3_full6000` | E2 + **whole DNA model fine-tuned** | 0.925 | 0.922–0.928 | 0.924 | 0.921–0.927 | 118/127 (0.93) | 117/127 (0.92) |
| E4 500M frozen `e4_500m_unet6000` | E2 with **NT-v2-500M** (frozen) | 0.943 | 0.939–0.946 | 0.940 | 0.937–0.944 | 123/127 (0.97) | 122/127 (0.96) |
| **E4 500M full `e4_500m_full6000`** | 500M frozen + **whole DNA model fine-tuned** | **0.953** | 0.951–0.955 | **0.956** | 0.954–0.959 | 122/127 (0.96) | 123/127 (0.97) |
| E4 2.5B frozen `e4_2b5_unet5994` | E2 with **NT 2.5B** (frozen), 5,994 letters | 0.936 | 0.933–0.939 | 0.932 | 0.929–0.934 | 122/127 (0.96) | 121/127 (0.95) |
| E4 2.5B LoRA `e4_2b5_lora5994` | 2.5B frozen + DNA model fine-tuned with LoRA | 0.950 | 0.947–0.952 | 0.947 | 0.945–0.950 | 124/127 (0.98) | 120/127 (0.94) |

Best: **E4 500M full `e4_500m_full6000`** (ahead of the frozen 500M by +0.011 donors and
+0.016 acceptors, and of E3 full by +0.028 and +0.032, in the paired comparison; see E4). Both
2.5B runs are below the 500M, so neither is kept: frozen 2.5B −0.006 / −0.009 against frozen
500M, LoRA 2.5B −0.003 / −0.009 against fine-tuned 500M. The ladder is finished.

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

**Run.** Job 76050 (4 h 35 min, one L40S, code `3b399d5`); smoke run first: job 76046. Kept
epoch 39 of 59, 259 s per epoch.

**Results** (`results/e1_ctx1998/`, `results/e1_ctx1998_genes/`):

| score | E1 control (600) | **E1b (1,998)** | E1 (6,000) |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.526 (0.519–0.532) | **0.647 (0.641–0.652)** | 0.694 (0.689–0.699) |
| all test genes, acceptors top-k | 0.426 (0.420–0.432) | **0.588 (0.582–0.594)** | 0.631 (0.624–0.637) |
| 15 genes, donors / acceptors | 78 / 68 | **88 / 76** | 95 / 83 |
| test windows, top-k donor / acceptor | 0.656 / 0.556 | **0.744 / 0.682** | 0.769 / 0.704 |
| test windows, PR-AUC donor / acceptor | 0.700 / 0.575 | **0.819 / 0.744** | 0.845 / 0.769 |
| wrong picks: far GT/AG in an intron, donor / acceptor | 11,568 / 14,643 | **7,170 / 8,165** | 5,645 / 6,917 |
| all wrong picks, donor / acceptor | 17,118 / 20,732 | **12,763 / 14,864** | 11,039 / 13,325 |
| genes 100 kb and over, donor / acceptor | 0.45 / 0.36 | **0.59 / 0.53** | 0.64 / 0.58 |
| DNA-model windows to scan all genes | 753,935 | 225,158 | 73,949 |

(Test windows: 81,341 of 81,345 could be read inside 1,998 letters of genome.)

What this means:
1. **More context helps every time**, but less with each step: 600 → 2,000 letters gives
   +0.12 donors / +0.16 acceptors; 2,000 → 6,000 gives +0.05 / +0.04 more.
2. About three quarters of the 6,000-letter gain is already there at 2,000 letters: the most
   useful context is the nearest 1,000 letters on each side (about one exon and its introns).
3. 6,000 stays the best window. NT-v2 could take up to about 12,000 letters; the trend says that
   would add only a little more, so it is not on the ladder for now.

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

**Run.** Job 76051 (6 h 57 min, one L40S, code `3b399d5`); smoke run first: job 76047. Kept
epoch 33 of 53, 427 s per epoch (MLP: 415 s; the frozen DNA model takes almost all the time).

**Results** (`results/e2_unet6000/`, `results/e2_unet6000_genes/`):

| score | E0 baseline | E1 (6,000, MLP) | **E2 (6,000, U-Net)** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.508 (0.501–0.515) | 0.694 (0.689–0.699) | **0.861 (0.857–0.865)** |
| all test genes, acceptors top-k | 0.421 (0.414–0.428) | 0.631 (0.624–0.637) | **0.863 (0.859–0.867)** |
| 15 genes, donors | 76/127 | 95/127 | **111/127** |
| 15 genes, acceptors | 66/127 | 83/127 | **115/127** |
| test windows, top-k donor / acceptor | 0.699 / 0.603 | 0.769 / 0.704 | **0.908 / 0.903** |
| test windows, PR-AUC donor / acceptor | 0.757 / 0.640 | 0.845 / 0.769 | **0.963 / 0.960** |
| one-site test windows: top letter is the site, donor / acceptor | 0.79 / 0.66 | 0.91 / 0.85 | **0.95 / 0.96** |
| wrong picks: far GT/AG in an intron, donor / acceptor | 13,718 / 16,664 | 5,645 / 6,917 | **2,002 / 2,030** |
| wrong picks: GT/AG within 50 letters of a real site | 557 / 820 | 1,898 / 3,021 | **509 / 830** |
| wrong picks: a site of another GENCODE transcript | | 1,707 / 1,614 | **1,288 / 1,276** |
| all wrong picks, donor / acceptor | 17,751 / 20,910 | 11,039 / 13,325 | **5,019 / 4,958** |
| kept epoch (of run) | 10 (30) | 40 (60) | 33 (53) |
| head weights | 136,000 | 136,000 | 1,367,058 |
| training time | 1.7 h | 6.9 h | 6.3 h |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E0 | E1 (6,000) | **E2 (U-Net)** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.68 / 0.56 | 0.72 / 0.65 | **0.80 / 0.82** |
| 4–25 kb | 1,436 | 0.59 / 0.50 | 0.74 / 0.68 | **0.87 / 0.86** |
| 25–100 kb | 1,302 | 0.52 / 0.43 | 0.70 / 0.64 | **0.87 / 0.87** |
| 100 kb and over | 537 | 0.42 / 0.34 | 0.64 / 0.58 | **0.85 / 0.85** |

Notes:
- The gain is large, so it was checked: the test genes (chr1, 3, 20, 21) and validation (chr2)
  are never in training (chr4–19, 22, X, Y); the U-Net only sees the DNA model's vectors of the
  same window, never a label. Every score moves the same way (genes, test windows, PR-AUC,
  15 genes), and so does validation (chr2) top-k at the kept epoch: E1 0.63 / 0.56, E2
  0.83 / 0.83 (donors / acceptors).
- The example window (`results/e2_unet6000/example_window.txt`) is one the U-Net gets wrong: the
  AG 23 letters before the true acceptor gets 0.092, the true one 0.007 (E1 had it right). One
  window only; over all 9,166 one-site acceptor windows the top letter is the site 96% of the time.
- The U-Net also differs in size (10× the weights). The control below (`e2_mlp_big`) separates
  the bigger head from "seeing the neighbours".

What this means:
1. **The head matters as much as the context.** Same frozen DNA model, same 6,000 letters: a head
   that looks at ±250 letters of vectors lifts donors 0.69 → 0.86 and acceptors 0.63 → 0.86.
   From the baseline: +0.35 donors, +0.44 acceptors.
2. **Mistakes fall by more than half** (donors 11,039 → 5,019, acceptors 13,325 → 4,958), both
   far intron GT/AG (−65% / −71%) and GT/AG close to real sites (−73% / −73%). A quarter of what
   is left are real sites of other transcripts.
3. **Long genes are no longer much harder**: 0.85 at 100 kb and over. The shortest genes
   (under 4 kb) are now the weakest group (0.80 / 0.82).

---

## E2 control. A per-token MLP as big as the U-Net (`e2_mlp_big`)

**Why.** The U-Net differs from the E1 MLP in two ways at once: it sees the neighbouring tokens
(±42 tokens, about ±250 letters), and it has 10× the weights (1,367,058 vs 135,954). This run
keeps the second and removes the first, so E2's gain can be split:
- `e2_mlp_big` vs E1 = the effect of **head size** alone,
- E2 vs `e2_mlp_big` = the effect of **seeing the neighbours** (same size).

**What changes from E1 (6,000, MLP):** only the hidden layer's width, 256 → 2,575
(`--head mlp_big`): per token Linear(512, 2575) → ReLU → Dropout 0.2 → Linear(2575, 18), still
one token at a time. 1,367,343 weights (U-Net: 1,367,058). Same frozen DNA model, data, window,
recipe (Adam 0.001, 13 windows per batch, patience 20, at most 100 epochs, min delta 0), seed and
scoring as E1 and E2.

```bash
hpc/submit.sh hpc/pp_experiment.sbatch e2_mlp_big per_position_tiled6000_80_20 --head mlp_big --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

Order (at most 2 GPUs): the smoke run goes with E3's smoke runs; the real run starts as soon
as the first E3 run ends (a SLURM dependency), before E4.

**Run.** Job 76073 (6 h 20 min, one L40S, code `21eef3e`); smoke run first: job 76068. Early
stop at epoch 45 (no better validation loss for 20 epochs), kept epoch 25; about 460 s per epoch.

**Results** (`results/e2_mlp_big/`, `results/e2_mlp_big_genes/`):

| score | E1 (6,000, small MLP) | **E2 control (big MLP)** | E2 (U-Net) |
|---|---:|---:|---:|
| head | per token, 135,954 weights | **per token, 1,367,343 weights** | ±42 tokens, 1,367,058 weights |
| all test genes, donors top-k | 0.694 (0.689–0.699) | **0.686 (0.681–0.692)** | 0.861 (0.857–0.865) |
| all test genes, acceptors top-k | 0.631 (0.624–0.637) | **0.628 (0.621–0.634)** | 0.863 (0.859–0.867) |
| paired difference from E1, donors (95%) | | **−0.0079 (−0.0111 to −0.0048)** | +0.1667 (+0.1625 to +0.1708) |
| paired difference from E1, acceptors (95%) | | **−0.0034 (−0.0067 to 0.0000)** | +0.2318 (+0.2255 to +0.2385) |
| 15 genes, donors | 95/127 | **98/127** | 111/127 |
| 15 genes, acceptors | 83/127 | **91/127** | 115/127 |
| test windows, top-k donor / acceptor | 0.769 / 0.704 | **0.767 / 0.701** | 0.908 / 0.903 |
| test windows, PR-AUC donor / acceptor | 0.845 / 0.769 | **0.841 / 0.763** | 0.963 / 0.960 |
| one-site test windows: top letter is the site, donor / acceptor | 0.91 / 0.85 | **0.90 / 0.85** | 0.95 / 0.96 |
| wrong picks: far GT/AG in an intron, donor / acceptor | 5,645 / 6,917 | **5,960 / 6,932** | 2,002 / 2,030 |
| wrong picks: GT/AG within 50 letters of a real site | 1,898 / 3,021 | **1,952 / 3,147** | 509 / 830 |
| wrong picks: a site of another GENCODE transcript | 1,707 / 1,614 | **1,670 / 1,659** | 1,288 / 1,276 |
| all wrong picks, donor / acceptor | 11,039 / 13,325 | **11,324 / 13,446** | 5,019 / 4,958 |
| validation (chr2) top-k at the kept epoch | 0.63 / 0.56 | **0.63 / 0.56** | 0.83 / 0.83 |
| kept epoch (of run) | 40 (60) | **25 (45)** | 33 (53) |
| training time | 6.9 h | **5.7 h** | 6.3 h |

**The split of E2's gain** (paired, same 3,546 genes; `results/compare/README.md`):

| | donors | 95% | acceptors | 95% |
|---|---:|---|---:|---|
| E2's whole gain over E1 (U-Net − small MLP) | +0.1667 | +0.1625 to +0.1708 | +0.2318 | +0.2255 to +0.2385 |
| head size alone (big MLP − small MLP) | −0.0079 | −0.0111 to −0.0048 | −0.0034 | −0.0067 to 0.0000 |
| seeing the neighbours, same size (U-Net − big MLP) | +0.1746 | +0.1703 to +0.1791 | +0.2351 | +0.2297 to +0.2412 |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E1 (small MLP) | **E2 control (big MLP)** | E2 (U-Net) |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.72 / 0.65 | **0.70 / 0.66** | 0.80 / 0.82 |
| 4–25 kb | 1,436 | 0.74 / 0.68 | **0.73 / 0.68** | 0.87 / 0.86 |
| 25–100 kb | 1,302 | 0.70 / 0.64 | **0.69 / 0.63** | 0.87 / 0.87 |
| 100 kb and over | 537 | 0.64 / 0.58 | **0.64 / 0.58** | 0.85 / 0.85 |

Notes:
- The acceptor interval just reaches 0: the big MLP is better than the small one in only 2.35%
  of the bootstrap samples (`results/compare/e2_mlp_big_vs_e1_ctx6000.json`). So for acceptors "no clear difference", for donors "slightly worse".
- The 15 genes give the big MLP a few more hits (98 / 91 against 95 / 83), but all 3,546 genes
  do not; 15 genes are too few to decide.
- One training run each (seed 0): the intervals cover the choice of genes, not a second seed.

What this means:
1. **A bigger head alone does nothing.** Ten times the weights, still one token at a time: donors
   0.694 → 0.686 (a little worse), acceptors 0.631 → 0.628 (no clear difference).
2. **All of E2's gain comes from seeing the neighbours.** With the same number of weights, the
   U-Net beats the big MLP by +0.17 donors and +0.24 acceptors, the whole E2 gain.
3. **The big MLP makes E1's mistakes**, in about the same numbers: GT/AG letters deep in introns and
   GT/AG close to real sites. Only a head that compares nearby positions removes them.

---

## E3. Fine-tune the DNA model (`e3_lora6000`, `e3_full6000`)

**Why.** Up to E2 the DNA model is frozen: its vectors were learned for filling in hidden
letters, not for splice sites. Letting it change a little for this task is the usual next step
(the NT paper fine-tunes; SegmentNT trains the whole model). Two ways, as in `finetune_ntv2`:
- **LoRA:** the DNA model stays as it is; small extra matrices (rank 8) are added to every
  attention and feed-forward layer and only they train (cheap, hard to break).
- **Full:** every weight of the DNA model trains, with a small learning rate.

**What changes from E2:** only that the DNA model trains. Both runs start from E2's trained
U-Net head (`--init-head`, "linear probe, then fine-tune"), so the first steps don't push
random head errors into the DNA model. Training recipe for the fine-tuning: AdamW, head learning
rate 0.001 (as before, no weight decay), DNA model learning rate 0.0002 (LoRA) or 0.00002
(full) with weight decay 0.01, gradients clipped at 1.0. Each epoch costs about 3× a frozen
epoch, so at most 20 epochs with patience 5 (E0–E2: 100 and 20). Same data, window, letters per
epoch and batch, validation and scoring as E2.

**Precision check first.** Fine-tuning in bfloat16 is 2–3× faster and is what E4 will need, but
it changes the DNA model's numbers slightly. Check: score E2's head, untouched, with the frozen
DNA model in bfloat16 (`--max-epochs 0`). If all-gene top-k stays within E2's 95% interval,
E3 uses bfloat16; otherwise float32.

```bash
# precision check (no training)
hpc/submit.sh hpc/pp_experiment.sbatch e3_check_bf16 per_position_tiled6000_80_20 --head unet --init-head per_position_tiled6000_80_20/e2_unet6000 --amp bf16 --max-epochs 0 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
# E3 runs as first planned (the precision is decided below; final commands there)
hpc/submit.sh hpc/pp_experiment.sbatch e3_lora6000 per_position_tiled6000_80_20 --head unet --init-head per_position_tiled6000_80_20/e2_unet6000 --finetune lora --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e3_full6000 per_position_tiled6000_80_20 --head unet --init-head per_position_tiled6000_80_20/e2_unet6000 --finetune full --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**Smoke runs** (jobs 76062–76065, code `61e41e4`; 102 train windows, 2 epochs; not results): all
four ran end to end. Peak GPU memory: LoRA 18.6 GB (fp32) / 20.2 GB (bf16), full 19.0 / 20.6 GB,
of 46 GB, so the batch of 13 windows of 6,000 letters fits without changes. In fp32 the
fine-tuning path gives exactly the frozen path's vectors (difference 0); bf16 differs by up to
0.19 in single numbers.

**Precision check** (job 76061, 32 min, `results/e3_check_bf16/`, `results/e3_check_bf16_genes/`):
E2's head, untouched, with the frozen DNA model in bfloat16:

| score | E2 (fp32) | E2 head, DNA model in bf16 |
|---|---:|---:|
| all test genes, donors top-k | 0.8610 (0.857–0.865) | 0.8606 (0.857–0.864) |
| all test genes, acceptors top-k | 0.8627 (0.859–0.867) | 0.8626 (0.859–0.866) |
| 15 genes, donors / acceptors | 111 / 115 | 111 / 115 |
| test windows, top-k donor / acceptor | 0.908 / 0.903 | 0.908 / 0.903 |
| test windows, PR-AUC donor / acceptor | 0.963 / 0.960 | 0.963 / 0.960 |
| validation loss / top-k donor / acceptor | 0.00029 / 0.827 / 0.829 | 0.00029 / 0.826 / 0.830 |

Every score moves by 0.0005 or less, well inside the interval, so **E3 runs in bfloat16**
(`--amp bf16`; the head and the weights stay float32, only the DNA model's arithmetic is bf16).

**Final E3 commands** (code `3767b5c` or later; smoke runs first with `--smoke`):

```bash
hpc/submit.sh hpc/pp_experiment.sbatch e3_lora6000 per_position_tiled6000_80_20 --head unet --init-head per_position_tiled6000_80_20/e2_unet6000 --amp bf16 --finetune lora --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e3_full6000 per_position_tiled6000_80_20 --head unet --init-head per_position_tiled6000_80_20/e2_unet6000 --amp bf16 --finetune full --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**First epochs** (jobs 76071, 76072): each epoch takes about 14 min (LoRA 852 s, full 812 s; frozen
E2: 427 s), 20 GB of GPU memory. After 2 epochs, validation (chr2) top-k is already above E2's
0.827 / 0.829: LoRA 0.881 / 0.884, full 0.885 / 0.884 (donors / acceptors).

**Results** (jobs 76071 LoRA, 76072 full; code `21eef3e`; both stopped early at epoch 16 and
kept epoch 11). Sources: `results/e3_lora6000[_genes]/`, `results/e3_full6000[_genes]/`,
`results/compare/`.

| score | E2 (frozen, U-Net) | E3 LoRA | **E3 full** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.861 (0.857–0.865) | 0.921 (0.918–0.924) | **0.925 (0.922–0.928)** |
| all test genes, acceptors top-k | 0.863 (0.859–0.867) | 0.922 (0.919–0.925) | **0.924 (0.921–0.927)** |
| paired gain over E2, donors (95%) | | +0.060 (+0.057 to +0.063) | **+0.064 (+0.061 to +0.067)** |
| paired gain over E2, acceptors (95%) | | +0.059 (+0.056 to +0.062) | **+0.062 (+0.059 to +0.065)** |
| genes with more / fewer hits than E2, donors | | 1,599 / 231 | 1,686 / 237 |
| 15 genes, donors | 111/127 | **122/127** | 118/127 |
| 15 genes, acceptors | 115/127 | **120/127** | 117/127 |
| test windows, top-k donor / acceptor | 0.908 / 0.903 | 0.952 / 0.951 | **0.955 / 0.952** |
| test windows, PR-AUC donor / acceptor | 0.963 / 0.960 | 0.986 / 0.983 | **0.987 / 0.984** |
| one-site test windows: top letter is the site, donor / acceptor | 0.954 / 0.956 | 0.975 / 0.977 | 0.975 / 0.979 |
| wrong picks: far GT/AG in an intron, donor / acceptor | 2,002 / 2,030 | 981 / 1,124 | 992 / 1,116 |
| wrong picks: GT/AG within 50 letters of a real site | 509 / 830 | 263 / 364 | 295 / 339 |
| wrong picks: far GT/AG in an exon | 958 / 724 | 532 / 346 | 361 / 275 |
| wrong picks: a site of another GENCODE transcript | 1,288 / 1,276 | 985 / 970 | 1,001 / 959 |
| all wrong picks, donor / acceptor | 5,019 / 4,958 | 2,852 / 2,817 | **2,713 / 2,731** |
| missed sites the model gives below 0.01, donor / acceptor | 856 / 1,004 | 702 / 798 | 698 / 718 |
| kept epoch (of run) | 33 (53) | 11 (16) | 11 (16) |
| weights that train | 1.37 M (head) | head + 1.08 M (LoRA) | head + 55.9 M (all) |
| training time (on top of E2's 6.3 h) | | 3.8 h | 3.6 h |

**LoRA or full?** Paired, on the same 3,546 genes: full − LoRA = **+0.0039 donors (+0.0017 to
+0.0061)**, **+0.0024 acceptors (+0.0004 to +0.0046)**; full finds more sites in 647 genes and
fewer in 525 (donors). Small, but the interval stays above 0, so **full is kept** and E4's 500M
stage 2 uses full fine-tuning. (One training run each: the interval covers the choice of genes,
not a second training seed. The 15 genes point the other way, 122 vs 118, but 15 genes are too
few to decide.) Full is also not slower: 812 s per epoch against LoRA's 852 s.

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E2 | E3 LoRA | **E3 full** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.80 / 0.82 | 0.89 / 0.90 | **0.90 / 0.92** |
| 4–25 kb | 1,436 | 0.87 / 0.86 | 0.92 / 0.92 | **0.92 / 0.92** |
| 25–100 kb | 1,302 | 0.87 / 0.87 | 0.93 / 0.93 | **0.93 / 0.93** |
| 100 kb and over | 537 | 0.85 / 0.85 | 0.92 / 0.92 | **0.92 / 0.92** |

Notes:
- Validation (chr2) was noisy from epoch to epoch (LoRA fell to 0.83 / 0.85 at epoch 4, then
  recovered). Both runs kept epoch 11, their lowest validation loss (0.00018 rounded, in both).
  Validation top-k was still rising a little after that (full: 0.917 / 0.914
  at epoch 15, against 0.912 / 0.913 at epoch 11), so a longer or slower schedule might add a
  little. Not tried here (one change at a time).

What this means:
1. **Letting the DNA model learn the task is the third big step.** From E2's frozen model,
   fine-tuning lifts all-gene top-k from 0.86 to 0.92 (both types), and wrong picks fall by
   almost half (donors 5,019 → 2,713). From the baseline: +0.42 donors, +0.50 acceptors.
2. **Full fine-tuning and LoRA are almost equal.** Full is ahead by 0.2–0.4 points, a small but
   clear gap on 3,546 genes; LoRA trains 50 times fewer weights in the same time.
3. **The shortest genes gained most** (under 4 kb: 0.80 → 0.90 donors), so every length group is
   now at 0.90–0.93. Of the mistakes left, more than a third are real splice sites of other
   transcripts of the gene, which top-k counts as wrong.

---

## E4. Bigger DNA models: NT-v2 500M, then NT 2.5B

**Why.** Bigger NT models were trained on the same genomes with more weights (500M: 29 layers,
1,024 numbers per token; 2.5B: 32 layers, 2,560 numbers per token; 50M: 12 and 512). If their
vectors hold more about splicing, the same head should find more sites.

**What changes from E2 / E3:** only the DNA model (`--model 500m`, `--model 2.5b`), pinned at a
fixed revision like the 50M. The best recipe so far is "frozen model + U-Net head, then
fine-tune from that head" (E2, then E3), so each model gets the same two stages:
1. **Frozen + U-Net head** (`e4_500m_unet6000`, `e4_2b5_unet5994`): the E2 recipe on the bigger
   model. This stage alone is a clean comparison with E2 (only the DNA model differs).
2. **Fine-tuned from that head**: the E3 recipe that wins (LoRA or full) for 500M; LoRA for
   2.5B (all of its 2.5 billion weights do not fit in training on one 48 GB card).

**Forced differences, all small:**
- **bfloat16** for the DNA model (checked on 50M in E3: no change in any score).
- **At most 20 epochs, patience 5** in stage 1 (E2: 100 and 20). A frozen epoch takes about 20 min
  (500M) or 40 min (2.5B), against 7 min (50M), so E2's 53 epochs would not fit before Monday. E2
  itself was at validation top-k 0.813 / 0.821 at epoch 20 (0.827 / 0.829 at its kept epoch 33),
  so the cap costs E2-style training about 0.01.
- **NT 2.5B reads at most 1,000 tokens** (<cls> included; learned positions), so its window is
  5,994 letters (999 tokens), cut from the same 6,000-letter data windows (6 letters dropped);
  test windows get 2,697 letters of context on each side instead of 2,700.
- **Fine-tuning the big models in smaller passes** (`--micro-batch`): the batch is still 13
  windows; its gradient is added up over passes of 4 (500M) or 1 (2.5B) windows, which gives
  the same gradient (checked: equal to 1e-8).

**Sizing runs** (smoke, 102 windows, 2 epochs, not results; jobs 76069, 76070):

| | peak GPU memory | time per window (train step) | estimated epoch |
|---|---:|---:|---:|
| 50M, full fine-tune, batch 13 at once | 20.6 GB | 0.03 s | 14 min (measured) |
| 500M, full fine-tune, passes of 4 | 25.4 GB | 0.10 s | about 50 min |
| 2.5B, LoRA (11.8 million weights), passes of 1 | 22.4 GB | 0.22 s | about 1.8 h |

Frozen stages cost about a third of that per window.

**Order on the cluster** (at most 2 GPUs, two lines of jobs, each waiting for the one before):
- GPU line 1: E3 LoRA → 500M stage 1 (smoke 76074, then 76075) → 500M stage 2 (smoke 76083,
  then 76084).
- GPU line 2: E3 full → E2 control (76073) → 2.5B stage 1 (smoke 76076, then 76077) → 2.5B
  stage 2 (smoke 76085, then 76086).

**Stage 2 settings.** E3 picked **full** fine-tuning (paired gain over LoRA +0.004 / +0.002), so
500M stage 2 is full fine-tuning; 2.5B stays LoRA (memory). Both start from their own stage-1
head (`--init-head`), with E3's learning rates. Fewer epochs than E3 (at most 20, patience 5),
to finish before Monday: an epoch takes about 50 min (500M) or 1.8 h (2.5B) against 14 min
(50M). E3 kept epoch 11 and was at 0.90 / 0.90 on validation by epoch 5, so most of the gain
comes early.
- 500M: **at most 12 epochs, patience 4** (about 10 h).
- 2.5B: **at most 6 epochs, patience 3** (about 11 h).

```bash
# stage 1: frozen + U-Net head
hpc/submit.sh hpc/pp_experiment.sbatch e4_500m_unet6000 per_position_tiled6000_80_20 --model 500m --head unet --amp bf16 --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e4_2b5_unet5994 per_position_tiled6000_80_20 --model 2.5b --window 5994 --head unet --amp bf16 --max-epochs 20 --patience 5 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
# stage 2: fine-tuned from the stage-1 head
hpc/submit.sh hpc/pp_experiment.sbatch e4_500m_full6000 per_position_tiled6000_80_20 --model 500m --head unet --init-head per_position_tiled6000_80_20/e4_500m_unet6000 --amp bf16 --finetune full --micro-batch 4 --max-epochs 12 --patience 4 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
hpc/submit.sh hpc/pp_experiment.sbatch e4_2b5_lora5994 per_position_tiled6000_80_20 --model 2.5b --window 5994 --head unet --init-head per_position_tiled6000_80_20/e4_2b5_unet5994 --amp bf16 --finetune lora --micro-batch 1 --max-epochs 6 --patience 3 --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
```

**Smoke run, 500M stage 1** (job 76074): ran end to end, 6.3 GB of GPU memory, 4 s per epoch of
102 windows. It scores 0 after 2 epochs of 102 windows, like the other smoke runs that start
from an untrained head (the control's, 76068, and the sizing runs); not a result.

**Smoke run, 2.5B stage 1** (job 76076): ran end to end, 15.7 GB, 9 s per epoch of 102 windows;
scores 0, like the other smoke runs from an untrained head. **Smoke run, 500M stage 2** (job
76083): ran end to end, 25.4 GB, 10 s per epoch of 102 windows; it starts from the trained
stage-1 head, so it already scores high (not a result).

### E4 500M, stage 1: frozen NT-v2-500M + U-Net (`e4_500m_unet6000`)

**Run.** Job 76075 (7 h 08 min, one L40S, code `21eef3e`). It used all 20 epochs (about 1,020 s
each) and kept the last one (validation loss 0.00016, still falling), so the 20-epoch cap stopped
it, not early stopping. Head: 1,399,826 weights (the U-Net's first layer reads 1,024 numbers per
token instead of 512).

**Results** (`results/e4_500m_unet6000/`, `results/e4_500m_unet6000_genes/`):

| score | E2 (50M frozen, U-Net) | E3 full (50M fine-tuned) | **E4 500M frozen, U-Net** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.861 (0.857–0.865) | 0.925 (0.922–0.928) | **0.943 (0.939–0.946)** |
| all test genes, acceptors top-k | 0.863 (0.859–0.867) | 0.924 (0.921–0.927) | **0.940 (0.937–0.944)** |
| paired gain over E2, donors (95%) | | +0.0639 (+0.0609 to +0.0669) | **+0.0815 (+0.0773 to +0.0853)** |
| paired gain over E2, acceptors (95%) | | +0.0617 (+0.0588 to +0.0650) | **+0.0777 (+0.0734 to +0.0817)** |
| paired gain over E3 full, donors / acceptors (95%) | | | **+0.0177 (+0.0140 to +0.0209) / +0.0161 (+0.0118 to +0.0193)** |
| 15 genes, donors | 111/127 | 118/127 | **123/127** |
| 15 genes, acceptors | 115/127 | 117/127 | **122/127** |
| test windows, top-k donor / acceptor | 0.908 / 0.903 | 0.955 / 0.952 | **0.966 / 0.961** |
| test windows, PR-AUC donor / acceptor | 0.963 / 0.960 | 0.987 / 0.984 | 0.988 / 0.981 |
| one-site test windows: top letter is the site, donor / acceptor | 0.954 / 0.956 | 0.975 / 0.979 | 0.970 / 0.971 |
| wrong picks: far GT/AG in an intron, donor / acceptor | 2,002 / 2,030 | 992 / 1,116 | **880 / 865** |
| wrong picks: GT/AG within 50 letters of a real site | 509 / 830 | 295 / 339 | **108 / 228** |
| wrong picks: far GT/AG in an exon | 958 / 724 | 361 / 275 | **236 / 241** |
| wrong picks: a site of another GENCODE transcript | 1,288 / 1,276 | 1,001 / 959 | **741 / 712** |
| all wrong picks, donor / acceptor | 5,019 / 4,958 | 2,713 / 2,731 | **2,075 / 2,151** |
| missed sites the model gives below 0.01, donor / acceptor | 856 / 1,004 | 698 / 718 | 859 / 1,059 |
| validation (chr2) top-k at the kept epoch | 0.83 / 0.83 | 0.91 / 0.91 | **0.93 / 0.92** |
| kept epoch (of run) | 33 (53) | 11 (16) | 20 (20) |
| weights that train | 1.37 M (head) | head + 55.9 M (all) | 1.40 M (head) |
| training time | 6.3 h | 3.6 h on top of E2 | 5.7 h |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E2 | E3 full | **E4 500M frozen** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.80 / 0.82 | 0.90 / 0.92 | **0.95 / 0.94** |
| 4–25 kb | 1,436 | 0.87 / 0.86 | 0.92 / 0.92 | **0.95 / 0.94** |
| 25–100 kb | 1,302 | 0.87 / 0.87 | 0.93 / 0.93 | **0.95 / 0.94** |
| 100 kb and over | 537 | 0.85 / 0.85 | 0.92 / 0.92 | **0.93 / 0.93** |

Notes:
- Clean comparison with E2: same data, window, head design, recipe and scoring; only the DNA
  model differs (plus the forced bfloat16 and the 20-epoch cap, both listed above).
- Not better on everything. On single-site test windows, fine-tuned 50M (E3) is a little sharper
  (one-site 0.975 / 0.979 against 0.970 / 0.971; acceptor PR-AUC 0.984 against 0.981), and the
  500M leaves more sites near 0 (859 / 1,059 below 0.01, E3: 698 / 718). On whole genes, where it
  must pick k sites among all letters, the 500M makes fewer wrong picks.
- Still improving when the cap stopped it: the kept epoch is the last one.

What this means:
1. **A bigger DNA model beats fine-tuning the small one.** Frozen NT-v2-500M with E2's head finds
   94.3% of donors and 94.0% of acceptors: +0.08 over E2 (only the DNA model changed) and +0.02
   over fine-tuned 50M (E3), with no fine-tuning at all.
2. **The fewest wrong picks so far** (2,075 / 2,151, E3: 2,713 / 2,731), mostly fewer GT/AG
   letters near real sites (−63% / −33% against E3) and fewer sites of other transcripts (−26%).
3. **Every gene length is now at 0.93–0.95**, the longest genes (100 kb and over) still a little
   behind.

### E4 500M, stage 2: all of NT-v2-500M fine-tuned (`e4_500m_full6000`)

**Run.** Job 76084 (9 h 34 min, one L40S, code `969be69`), from the stage-1 head, E3's full
fine-tuning recipe (AdamW, DNA model lr 2e-5, head lr 1e-3), passes of 4 windows. 44 min per
epoch (estimate was 50), 25.4 GB. Early stop at epoch 11 (no better validation loss for 4
epochs), kept epoch 7.

**Results** (`results/e4_500m_full6000/`, `results/e4_500m_full6000_genes/`):

| score | E3 full (50M fine-tuned) | E4 500M frozen | **E4 500M fine-tuned** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.925 (0.922–0.928) | 0.943 (0.939–0.946) | **0.953 (0.951–0.955)** |
| all test genes, acceptors top-k | 0.924 (0.921–0.927) | 0.940 (0.937–0.944) | **0.956 (0.954–0.959)** |
| paired gain over 500M frozen, donors / acceptors (95%) | | | **+0.0105 (+0.0078 to +0.0134) / +0.0159 (+0.0129 to +0.0194)** |
| paired gain over E3 full, donors / acceptors (95%) | | +0.0177 / +0.0161 | **+0.0282 (+0.0258 to +0.0306) / +0.0319 (+0.0295 to +0.0342)** |
| 15 genes, donors | 118/127 | 123/127 | 122/127 |
| 15 genes, acceptors | 117/127 | 122/127 | **123/127** |
| test windows, top-k donor / acceptor | 0.955 / 0.952 | 0.966 / 0.961 | **0.976 / 0.974** |
| test windows, PR-AUC donor / acceptor | 0.987 / 0.984 | 0.988 / 0.981 | **0.992 / 0.990** |
| one-site test windows: top letter is the site, donor / acceptor | 0.975 / 0.979 | 0.970 / 0.971 | **0.982 / 0.987** |
| wrong picks: far GT/AG in an intron, donor / acceptor | 992 / 1,116 | 880 / 865 | **539 / 488** |
| wrong picks: GT/AG within 50 letters of a real site | 295 / 339 | 108 / 228 | 182 / 188 |
| wrong picks: far GT/AG in an exon | 361 / 275 | 236 / 241 | **148 / 129** |
| wrong picks: a site of another GENCODE transcript | 1,001 / 959 | 741 / 712 | 789 / 758 |
| all wrong picks, donor / acceptor | 2,713 / 2,731 | 2,075 / 2,151 | **1,695 / 1,578** |
| missed sites the model gives below 0.01, donor / acceptor | 698 / 718 | 859 / 1,059 | **428 / 498** |
| validation (chr2) top-k at the kept epoch | 0.91 / 0.91 | 0.93 / 0.92 | **0.95 / 0.95** |
| kept epoch (of run) | 11 (16) | 20 (20) | 7 (11) |
| weights that train | head + 55.9 M (all) | 1.40 M (head) | head + 498 M (all) |
| training time | 3.6 h on top of E2 | 5.7 h | 8.1 h on top of stage 1 |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E3 full | E4 500M frozen | **E4 500M fine-tuned** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.90 / 0.92 | 0.95 / 0.94 | **0.95 / 0.96** |
| 4–25 kb | 1,436 | 0.92 / 0.92 | 0.95 / 0.94 | **0.95 / 0.95** |
| 25–100 kb | 1,302 | 0.93 / 0.93 | 0.95 / 0.94 | **0.96 / 0.96** |
| 100 kb and over | 537 | 0.92 / 0.92 | 0.93 / 0.93 | **0.95 / 0.95** |

Notes:
- Fine-tuning gains less on the big model than on the small one: +0.011 / +0.016 here,
  +0.064 / +0.062 for 50M (E3 over E2). The frozen 500M vectors already hold most of it.
- Almost half of the wrong picks left (789 of 1,695 donors, 758 of 1,578 acceptors) are real
  splice sites of another GENCODE transcript of the same gene. Top-k against the MANE transcript
  counts them as wrong.
- On the 15 genes it finds 122 / 123 (stage 1: 123 / 122); 15 genes are too few to separate
  these two runs.

What this means:
1. **The best model so far.** Fine-tuning all of NT-v2-500M finds 95.3% of donors and 95.6% of
   acceptors: +0.01 / +0.02 over the frozen 500M, +0.03 over fine-tuned 50M (E3), and
   +0.45 / +0.54 over the baseline of the week.
2. **Wrong picks fall by about a fifth again** (1,695 / 1,578, frozen 500M: 2,075 / 2,151), mostly GT/AG
   letters far inside introns (−39% / −44%). Sites the model is blind to (below 0.01) halve.
3. **Long genes have caught up**: 0.95 at 100 kb and over, the same as short genes.

### E4 2.5B, stage 1: frozen NT 2.5B + U-Net (`e4_2b5_unet5994`)

**Run.** Job 76077 (14 h 09 min, one L40S, code `969be69`). 39 min per epoch (2,342 s), 15.7 GB.
Early stop at epoch 17 (no better validation loss for 5 epochs), kept epoch 12, so here the
20-epoch cap did not matter. Head: 1,498,130 weights (the first layer reads 2,560 numbers per
token). Window 5,994 letters (see "Forced differences").

**Results** (`results/e4_2b5_unet5994/`, `results/e4_2b5_unet5994_genes/`):

| score | E2 (50M frozen) | E4 500M frozen | **E4 2.5B frozen** | E4 500M fine-tuned (best) |
|---|---:|---:|---:|---:|
| all test genes, donors top-k | 0.861 (0.857–0.865) | 0.943 (0.939–0.946) | **0.936 (0.933–0.939)** | 0.953 (0.951–0.955) |
| all test genes, acceptors top-k | 0.863 (0.859–0.867) | 0.940 (0.937–0.944) | **0.932 (0.929–0.934)** | 0.956 (0.954–0.959) |
| paired: 2.5B frozen minus this run, donors (95%) | +0.0752 (+0.0721 to +0.0782) | **−0.0064 (−0.0093 to −0.0033)** | | −0.0169 (−0.0192 to −0.0147) |
| paired: 2.5B frozen minus this run, acceptors (95%) | +0.0689 (+0.0658 to +0.0721) | **−0.0089 (−0.0117 to −0.0057)** | | −0.0247 (−0.0269 to −0.0225) |
| 15 genes, donors / acceptors | 111 / 115 | 123 / 122 | **122 / 121** | 122 / 123 |
| test windows, top-k donor / acceptor | 0.908 / 0.903 | 0.966 / 0.961 | **0.959 / 0.953** | 0.976 / 0.974 |
| test windows, PR-AUC donor / acceptor | 0.963 / 0.960 | 0.988 / 0.981 | **0.985 / 0.979** | 0.992 / 0.990 |
| one-site test windows: top letter is the site, donor / acceptor | 0.954 / 0.956 | 0.970 / 0.971 | **0.974 / 0.970** | 0.982 / 0.987 |
| wrong picks: far GT/AG in an intron, donor / acceptor | 2,002 / 2,030 | 880 / 865 | **752 / 971** | 539 / 488 |
| wrong picks: GT/AG within 50 letters of a real site | 509 / 830 | 108 / 228 | **221 / 331** | 182 / 188 |
| wrong picks: a site of another GENCODE transcript | 1,288 / 1,276 | 741 / 712 | **846 / 814** | 789 / 758 |
| all wrong picks, donor / acceptor | 5,019 / 4,958 | 2,075 / 2,151 | **2,305 / 2,471** | 1,695 / 1,578 |
| validation (chr2) top-k at the kept epoch | 0.83 / 0.83 | 0.93 / 0.92 | **0.93 / 0.93** | 0.95 / 0.95 |
| kept epoch (of run) | 33 (53) | 20 (20) | **12 (17)** | 7 (11) |
| training time | 6.3 h | 5.7 h | **11.1 h** | 8.1 h on top of stage 1 |

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E4 500M frozen | **E4 2.5B frozen** |
|---|---:|---|---|
| under 4 kb | 271 | 0.95 / 0.94 | **0.90 / 0.93** |
| 4–25 kb | 1,436 | 0.95 / 0.94 | **0.94 / 0.93** |
| 25–100 kb | 1,302 | 0.95 / 0.94 | **0.94 / 0.94** |
| 100 kb and over | 537 | 0.93 / 0.93 | **0.93 / 0.93** |

Notes:
- **Worse than the frozen 500M** on all genes, for both site types (paired intervals below 0),
  so it is not kept; the best stays `e4_500m_full6000`. Stage 2 (LoRA) ran as planned (below).
- The 2.5B is from the first NT generation (learned positions, at most 1,000 tokens); the 500M
  is NT-v2 (rotary positions, up to 2,048 tokens). More weights alone did not help here.
- Its windows are 6 letters shorter (5,994); that is 0.1% less context and cannot explain a gap
  of this size.
- The logs of the 2.5B jobs show a tokenizer warning, "sequence length is longer than the
  specified maximum (1001 > 1000)". It comes from the tokenizer check in `token_ids` on the
  6,000-letter data windows (1,000 tokens + `<cls>`). The model never reads those: they are cut
  into 5,994-letter pieces (999 tokens + `<cls>` = 1,000) first, and step 21 refuses any window
  the model cannot read. A 1,001-token input would also stop the 2.5B with an index error.

What this means:
1. **The 2.5B gains a lot over 50M** (+0.075 donors, +0.069 acceptors over E2) **but less than
   the 500M**: −0.006 / −0.009 against the frozen 500M.
2. **Bigger is not always better**: the newer, smaller NT-v2-500M gives better vectors for this
   task than the older NT 2.5B, in less than half the time per epoch (17 min against 39 min).
3. **More wrong picks than the 500M** (2,305 / 2,471 against 2,075 / 2,151), mostly GT/AG letters
   near real sites (221 / 331 against 108 / 228) and sites of other transcripts (846 / 814
   against 741 / 712).

**Smoke run, 2.5B stage 2** (job 76085, code `44eef5a`): ran end to end, 22.4 GB, 21 s per epoch
of 102 windows; it starts from the trained stage-1 head, so it already scores high (not a
result).

### E4 2.5B, stage 2: NT 2.5B fine-tuned with LoRA (`e4_2b5_lora5994`)

**Run.** Job 76086 (13 h 42 min, one L40S, code `44eef5a`), from the stage-1 head, with E3's
LoRA recipe: rank 8, alpha 16, on all 192 Linear layers (11,796,480 weights train), DNA model lr
2e-4, head lr 1e-3, passes of 1 window. 1.64 h per epoch (5,915–5,939 s; estimate was 1.8 h),
22.4 GB. It ran all 6 epochs (the cap) and kept epoch 5 (validation loss 0.00012); epoch 6 was
worse (0.00015). Training took 9.9 h, scoring 3.8 h.

**Results** (`results/e4_2b5_lora5994/`, `results/e4_2b5_lora5994_genes/`):

| score | E4 2.5B frozen | E4 500M fine-tuned (best) | **E4 2.5B LoRA** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.936 (0.933–0.939) | 0.953 (0.951–0.955) | **0.950 (0.947–0.952)** |
| all test genes, acceptors top-k | 0.932 (0.929–0.934) | 0.956 (0.954–0.959) | **0.947 (0.945–0.950)** |
| paired: 2.5B LoRA minus this run, donors (95%) | +0.0137 (+0.0118 to +0.0158) | **−0.0032 (−0.0052 to −0.0011)** | |
| paired: 2.5B LoRA minus this run, acceptors (95%) | +0.0155 (+0.0135 to +0.0175) | **−0.0092 (−0.0112 to −0.0072)** | |
| 15 genes, donors / acceptors | 122 / 121 | 122 / 123 | **124 / 120** |
| test windows, top-k donor / acceptor | 0.959 / 0.953 | 0.976 / 0.974 | **0.972 / 0.967** |
| test windows, PR-AUC donor / acceptor | 0.985 / 0.979 | 0.992 / 0.990 | **0.991 / 0.985** |
| one-site test windows: top letter is the site, donor / acceptor | 0.974 / 0.970 | 0.982 / 0.987 | **0.983 / 0.981** |
| wrong picks: far GT/AG in an intron, donor / acceptor | 752 / 971 | 539 / 488 | **645 / 619** |
| wrong picks: GT/AG within 50 letters of a real site | 221 / 331 | 182 / 188 | **160 / 243** |
| wrong picks: far GT/AG in an exon | 345 / 275 | 148 / 129 | **146 / 159** |
| wrong picks: a site of another GENCODE transcript | 846 / 814 | 789 / 758 | **811 / 847** |
| all wrong picks, donor / acceptor | 2,305 / 2,471 | 1,695 / 1,578 | **1,809 / 1,911** |
| missed sites the model gives below 0.01, donor / acceptor | 723 / 930 | 428 / 498 | **478 / 742** |
| validation (chr2) top-k at the kept epoch | 0.93 / 0.93 | 0.95 / 0.95 | **0.95 / 0.94** |
| kept epoch (of run) | 12 (17) | 7 (11) | **5 (6)** |
| weights that train | 1.50 M (head) | head + 498 M (all) | **head + 11.8 M (LoRA)** |
| training time | 11.1 h | 8.1 h on top of stage 1 | **9.9 h on top of stage 1** |

The paired comparison against E2 (50M frozen): +0.0889 (+0.0857 to +0.0921) donors, +0.0844
(+0.0812 to +0.0877) acceptors.

By gene length (all test genes, donors / acceptors top-k):

| length | genes | E4 2.5B frozen | E4 500M fine-tuned | **E4 2.5B LoRA** |
|---|---:|---|---|---|
| under 4 kb | 271 | 0.90 / 0.93 | 0.95 / 0.96 | **0.95 / 0.95** |
| 4–25 kb | 1,436 | 0.94 / 0.93 | 0.95 / 0.95 | **0.95 / 0.94** |
| 25–100 kb | 1,302 | 0.94 / 0.94 | 0.96 / 0.96 | **0.95 / 0.95** |
| 100 kb and over | 537 | 0.93 / 0.93 | 0.95 / 0.95 | **0.94 / 0.95** |

Notes:
- **Worse than the best** (500M fine-tuned) for both site types: both paired intervals are below
  0. So it is not kept, and the best stays `e4_500m_full6000`.
- LoRA lifted the 2.5B about as much as full fine-tuning lifted the 500M (+0.014 / +0.016 here,
  +0.011 / +0.016 there). The 2.5B started lower, so it ends lower.
- The two big models did not get the same recipe: LoRA (11.8 million weights) and at most 6
  epochs for the 2.5B, all weights and at most 12 epochs for the 500M. This was forced by memory
  and time. On 50M, full beat LoRA by only +0.004 / +0.002 (E3). Here epoch 6 was already worse
  than epoch 5, so the 6-epoch cap stopped it one epoch after its best.
- Acceptors are where it loses most (−0.009): 742 missed acceptors get below 0.01, against 498
  for the 500M.
- On the 15 genes it finds 124 donors, the most of any run, but 120 acceptors; 15 genes are too
  few to separate these runs.
- The job log's start-up check shows "max difference 1.09e+00" (the 500M: 0.27). The check
  compares the bfloat16 path with a float32 one. The LoRA weights start at 0, so precision is
  the only difference. Both stages of this run use bfloat16 throughout.

What this means:
1. **The 500M fine-tuned stays the best.** LoRA on NT 2.5B finds 95.0% of donors and 94.7% of
   acceptors: −0.003 / −0.009 against it (paired, both below 0).
2. **Fine-tuning helps every model** (+0.06 on 50M, +0.011 / +0.016 on 500M, +0.014 / +0.016 on
   2.5B), but it does not make up for weaker starting vectors: the 2.5B starts below the 500M and
   ends below it.
3. **The biggest model is the slowest and not the best**: 1.64 h per epoch (500M: 44 min), 13.7 h
   for the job. For this task NT-v2-500M is the better choice.

---

# Verification (week of 7 Dec 2026)

The advisor may show these results to others, so this week checks them, one block per item
(V1–V5). Rules as for the ladder: the config files, at most 2 L40S at once, a smoke run before
every real run, an email when a job ends or fails, and no earlier result changed or overwritten
(new runs get new names; a second scan of a run writes to its own folder). Summary in plain
words: `results/VERIFICATION.md`.

## V1. The published SpliceAI on the same test genes

**Question.** How good is 0.953 / 0.956? SpliceAI (Jaganathan et al., Cell 2019) is the standard
splice-site model; run it on the same 3,546 genes with the same scoring.

**How** (`scripts/25_spliceai_genes.py`, `hpc/spliceai_genes.sbatch`; env `spliceai` from
`hpc/setup_spliceai_env.sh`: spliceai 1.3.1, TensorFlow 2.15.1). The five published Keras models
(`spliceai1-5.h5`, SpliceAI-10k: 5,000 letters of genome on each side of every letter), averaged,
as the spliceai package does. Genes, scored span and scoring are step 22's own code: `rec_of`,
`gene_frame`, `score_gene` (top-k, 2-letter tolerance), `pooled` (95% interval over genes), so
only the probabilities differ. Paired comparison: step 24 (it now takes `--chroms`).
Smoke run job 81291, real run job 81293 (15 min on one L40S).

**Same letters.** SpliceAI's highest score sits exactly on our donor (last exon letter) for
35,653 of 35,663 true donors, and on our acceptor (first exon letter) for 35,574 of 35,676 true
acceptors (sites where SpliceAI gives 0.1 or more within 3 letters). So no shift was needed.

**What SpliceAI was trained on.** Genes of chromosomes 2, 4, 6, 8, 10–22, X and Y; tested on 1, 3,
5, 7, 9. (This split is the one OpenSpliceAI's code uses "following SpliceAI"; the Cell paper is
behind a paywall, so we could not read it ourselves.) So **SpliceAI has seen two of our four test
chromosomes, chr20 and chr21, in training**; chr1 and chr3 are new to it, as to our model. It
learned GENCODE canonical transcripts on GRCh37, not MANE. The table therefore also gives chr1 +
chr3 alone (2,886 genes).

**Results** (`results/v1_spliceai_genes/report.md`, `results/compare/`):

| genes | SpliceAI | our best (E4 500M fine-tuned) | our E3 LoRA (50M) |
|---|---:|---:|---:|
| all 3,546, donors | 0.928 (0.926–0.931) | 0.953 | 0.921 |
| all 3,546, acceptors | 0.930 (0.927–0.932) | 0.956 | 0.922 |
| chr1 + chr3 (new to SpliceAI), donors | 0.927 (0.923–0.930) | 0.952 | 0.920 |
| chr1 + chr3, acceptors | 0.929 (0.926–0.932) | 0.957 | 0.923 |
| chr20 + chr21 (SpliceAI trained on them), donors / acceptors | 0.937 / 0.933 | | |

Paired (both on the same genes, 95% interval of the difference):

| | donors | acceptors |
|---|---|---|
| best − SpliceAI, all genes | **+0.025** (+0.022 to +0.027) | **+0.027** (+0.024 to +0.029) |
| best − SpliceAI, chr1 + chr3 | **+0.026** (+0.022 to +0.029) | **+0.028** (+0.025 to +0.031) |
| E3 LoRA − SpliceAI, all genes | −0.007 (−0.010 to −0.005) | −0.008 (−0.010 to −0.005) |

Where they differ (all genes):

| | SpliceAI | our best |
|---|---:|---:|
| wrong picks, donors / acceptors | 2,585 / 2,547 | 1,695 / 1,578 |
| of these, a real site of another GENCODE transcript | 1,197 / 1,343 | 789 / 758 |
| true sites the model gives below 0.01 | 93 / 107 | 428 / 498 |
| genes under 4 kb, donors / acceptors | 0.872 / 0.916 | 0.949 / 0.959 |
| genes of 100 kb and over | 0.936 / 0.935 | 0.949 / 0.952 |

What this means:
1. **Our best model beats SpliceAI on this test, also on the chromosomes SpliceAI never saw**:
   +0.026 / +0.028 on chr1 + chr3, paired interval well above 0. The 50M models are a little
   below SpliceAI (E3 LoRA −0.007).
2. **Part of the gap is the labels, not skill.** The test asks for the MANE transcript's sites.
   Our model learned MANE sites; SpliceAI learned GENCODE canonical transcripts. Almost half of
   SpliceAI's wrong picks are real sites of another transcript (1,197 / 1,343, ours 789 / 758),
   and SpliceAI misses almost no site completely (93 / 107 below 0.01, ours 428 / 498). When a
   pick on any real GENCODE site of the right type counts as correct (V5), SpliceAI reaches
   0.962 / 0.967 and our best model 0.975 / 0.977: still ahead, by +0.013 / +0.011 (paired
   interval above 0; see V5). So about half of the gap is the labels, half is not.
3. SpliceAI scores higher on the chromosomes it trained on (0.937 / 0.933) than on the new ones
   (0.927 / 0.929), as expected.

## V2. LoRA instead of full fine-tuning on NT-v2-500M

**Question.** The advisor prefers LoRA (it matched full fine-tuning on 50M, E3). Does it on the
500M too?

**How.** `configs/v2_500m_lora6000.yaml`: exactly the best run's recipe (`e4_500m_full6000`:
from the same stage-1 head, AdamW, head lr 1e-3, batches of 13 windows in passes of 4, at most
12 epochs, patience 4, bf16, seed 0, the same validation windows), only LoRA (rank 8, alpha 16,
on all 174 Linear layers: 5,226,496 weights train, 1% of the model) and LoRA's learning rate
(2e-4, as E3). Smoke run job 81288, real run job 81289 (10.5 h, one L40S, code `92e1728`).
It ran all 12 epochs and kept epoch 9 (validation loss 0.000096); 44 min per epoch (full: 44 min),
19.9 GB of GPU memory (full: 25.4 GB). (The cluster's copy of the code was updated while step 21
trained, so step 22 of this job and of the V3 jobs ran the code with V5's extra fields; the MANE
score's code did not change, and V5 shows it gives the saved report exactly.)

**Results** (`results/v2_500m_lora6000[_genes]/`, `results/compare/`; seed 2 of full
fine-tuning is from V3):

| score | full, seed 0 (the best run) | full, seed 2 (V3) | **LoRA, seed 0** |
|---|---:|---:|---:|
| all test genes, donors top-k | 0.9531 (0.9507–0.9554) | 0.9576 (0.9553–0.9597) | **0.9625** (0.9603–0.9646) |
| all test genes, acceptors top-k | 0.9563 (0.9540–0.9586) | 0.9572 (0.9548–0.9594) | **0.9628** (0.9606–0.9649) |
| any GENCODE transcript (V5), donors / acceptors | 0.9749 / 0.9772 | 0.9783 / 0.9778 | **0.9815 / 0.9816** |
| test windows, top-k donor / acceptor | 0.976 / 0.974 | 0.976 / 0.975 | **0.983 / 0.980** |
| test windows, PR-AUC donor / acceptor | 0.992 / 0.990 | 0.994 / 0.991 | **0.994 / 0.992** |
| 15 genes, donors / acceptors | 122 / 123 | 124 / 125 | **125 / 124** |
| wrong picks, donor / acceptor | 1,695 / 1,578 | 1,532 / 1,547 | **1,355 / 1,344** |
| of these, a site of another transcript | 789 / 758 | 751 / 748 | 690 / 682 |
| true sites given below 0.01 | 428 / 498 | 396 / 408 | 475 / 524 |
| kept epoch (of run) | 7 (11) | 10 (12) | 9 (12) |

Paired, on the same 3,546 genes (95% interval of the difference):

| | donors | acceptors |
|---|---|---|
| LoRA − full (seed 0) | **+0.0094** (+0.0075 to +0.0113) | **+0.0065** (+0.0048 to +0.0082) |
| LoRA − full (seed 2) | **+0.0049** (+0.0033 to +0.0066) | **+0.0056** (+0.0039 to +0.0073) |
| LoRA − full (seed 0), any GENCODE transcript | +0.0066 (+0.0051 to +0.0081) | +0.0044 (+0.0029 to +0.0059) |
| LoRA − SpliceAI (V1), all genes / chr1 + chr3 | +0.034 / +0.035 | +0.033 / +0.034 |

What this means:
1. **On NT-v2-500M, LoRA is better than full fine-tuning**: 0.9625 / 0.9628, ahead of both full
   runs (by +0.005 to +0.009), with 1% of the weights training and less GPU memory. V3 repeats it
   with two more seeds: every LoRA run beats every full run (mean 0.9617 / 0.9641 against
   0.9545 / 0.9554).
2. On 50M, E3 found the opposite (full +0.004 / +0.002 over LoRA). V3 shows that two runs of the
   same recipe can differ by that much, so E3's choice of full was within training noise.
3. Fewer wrong picks of every kind (1,355 / 1,344 against 1,695 / 1,578), but slightly more true
   sites near 0. Its lead over SpliceAI grows to +0.034 / +0.033.

## V3. Seeds: the best configuration and LoRA again, with seeds 1 and 2

**Question.** Each run of the ladder was trained once. How much does a run change when only the
seed changes? The 95% intervals cover the choice of genes, not this.

**How.** The best configuration, both stages (frozen 500M + U-Net head, then fine-tuning from
that head), again with seed 1 and seed 2 (seed 0 = the original runs): stage 1
`configs/v3_500m_unet6000_s{1,2}.yaml`, stage 2 with full fine-tuning
`configs/v3_500m_full6000_s{1,2}.yaml`. Because LoRA beat full fine-tuning in V2, LoRA was
repeated too, from the same seeds' stage-1 heads: `configs/v3_500m_lora6000_s{1,2}.yaml`. So for
each seed, LoRA and full fine-tuning start from the same head and can be compared seed by seed.
The seed changes the head's starting weights, the order of the training windows, dropout and the
seeded subset of chr2 validation windows. Every run had its smoke run first; one L40S each.
Jobs: stage 1 81297 (seed 2), 81301 (seed 1); full 81299 (seed 2), 81303 (seed 1); LoRA 86900
(seed 2), 86902 (seed 1). Mean, spread and the seed-mean comparisons: `scripts/28_seed_summary.py`
→ `results/v3_seeds/`.

**Results** (all 3,546 test genes, top-k donors / acceptors; `results/v3_seeds/report.md`):

| recipe | seed 0 | seed 1 | seed 2 | **mean** | SD | range |
|---|---|---|---|---|---|---|
| stage 1: frozen 500M + U-Net | 0.9425 / 0.9404 | 0.9474 / 0.9396 | 0.9360 / 0.9284 (broke down, below) | 0.9420 / 0.9361 | 0.0057 / 0.0067 | 0.9360–0.9474 / 0.9284–0.9404 |
| stage 2: full fine-tuning | 0.9531 / 0.9563 | 0.9530 / 0.9529 | 0.9576 / 0.9572 | **0.9545 / 0.9554** | 0.0026 / 0.0023 | 0.9530–0.9576 / 0.9529–0.9572 |
| stage 2: **LoRA** | 0.9625 / 0.9628 | 0.9611 / 0.9647 | 0.9616 / 0.9648 | **0.9617 / 0.9641** | 0.0007 / 0.0011 | 0.9611–0.9625 / 0.9628–0.9648 |
| LoRA, any GENCODE transcript (V5) | 0.9815 / 0.9816 | 0.9816 / 0.9822 | 0.9818 / 0.9831 | **0.9816 / 0.9823** | 0.0001 / 0.0008 | |
| full, any GENCODE transcript (V5) | 0.9749 / 0.9772 | 0.9746 / 0.9738 | 0.9783 / 0.9778 | 0.9759 / 0.9763 | 0.0020 / 0.0021 | |

LoRA against full fine-tuning, seed by seed (same stage-1 head; paired over genes, step 24):

| seed | donors | acceptors |
|---|---|---|
| 0 | +0.0094 (+0.0075 to +0.0113) | +0.0065 (+0.0048 to +0.0082) |
| 1 | +0.0081 (+0.0063 to +0.0099) | +0.0119 (+0.0102 to +0.0136) |
| 2 | +0.0040 (+0.0023 to +0.0058) | +0.0076 (+0.0061 to +0.0091) |
| **mean of the seeds** (per gene, the 3 seeds' hits averaged) | **+0.0072** (+0.0061 to +0.0083) | **+0.0087** (+0.0077 to +0.0097) |

With the seed means against SpliceAI (V1; paired over genes):

| | donors | acceptors |
|---|---|---|
| LoRA − SpliceAI, all genes | **+0.0333** (+0.0311 to +0.0357) | **+0.0346** (+0.0322 to +0.0370) |
| LoRA − SpliceAI, chr1 + chr3 (new to SpliceAI) | +0.0342 (+0.0314 to +0.0369) | +0.0355 (+0.0330 to +0.0382) |
| LoRA − SpliceAI, any GENCODE transcript, all genes | +0.0202 (+0.0183 to +0.0222) | +0.0157 (+0.0136 to +0.0177) |
| LoRA − SpliceAI, any GENCODE transcript, chr1 + chr3 | +0.0216 (+0.0192 to +0.0239) | +0.0168 (+0.0146 to +0.0191) |
| full − SpliceAI, all genes | +0.0261 (+0.0238 to +0.0286) | +0.0260 (+0.0237 to +0.0283) |

**Stage 1 with seed 2 broke down for a while.** At epoch 4 the training loss jumped from 0.0003
to 0.061 and validation top-k fell from 0.93 / 0.91 to 0.04 / 0.05. It recovered (0.92 / 0.91 by
epoch 8), but early stopping (patience 5) had stopped the run by then and kept epoch 3. So this
stage-1 head is undertrained (kept epoch 3 of 8, not 20). The frozen stage trains with Adam at
lr 1e-3 and, unlike fine-tuning, no gradient clipping; one bad step can throw it off. Both stage-2
runs from this head still reached their recipe's usual score (full 0.9576 / 0.9572, LoRA 0.9616 /
0.9648). (LoRA seed 1 had a smaller jump at its epoch 3, training loss 0.0001 → 0.0005, and
recovered at once.)

What this means:
1. **LoRA is the better recipe on NT-v2-500M, for every seed**: all three LoRA runs score higher
   than all three full runs, +0.007 / +0.009 on the seed means. Over three seeds it finds **96.2% of
   donors and 96.4% of acceptors** (98.2% / 98.2% when sites of any GENCODE transcript count).
2. **LoRA is also steadier**: its three runs lie within 0.0014 / 0.0020 of each other, full
   fine-tuning's within 0.0046 / 0.0043. Two runs of one recipe can differ by about 0.005, more
   than the gene intervals show. So differences under about 0.005 between single runs in the
   ladder (E3 full against LoRA on 50M, 500M full against 2.5B LoRA for donors) cannot be called
   real; the one on 50M (full ahead by +0.004 / +0.002) is the opposite of what three seeds show on
   500M.
3. **The big steps stand**: context (+0.17 / +0.21), the U-Net head (+0.17 / +0.23), fine-tuning
   50M (+0.06) and the 500M model (+0.08 over 50M frozen) are 10 to 40 times the seed spread. The
   smallest kept step, fine-tuning the 500M (+0.011 / +0.016 over the frozen 500M), is two to three
   times it, and holds over three seeds (full mean 0.9545 / 0.9554, frozen mean 0.9420 / 0.9361).
4. **The lead over SpliceAI holds with the seed means**: +0.033 / +0.035 (LoRA), +0.034 / +0.036
   on chr1 + chr3, +0.020 / +0.016 when other transcripts' sites count.
5. **Stage 1 is fragile**: a loss spike can end it early. Gradient clipping in the frozen stage
   too (as in fine-tuning) would likely prevent it; not changed here.

## V4. Leak check: test genes that are near-copies of training genes

**Question.** If a test gene is almost the same sequence as a gene the model trained on, part of
its test score could be memory. How many such genes are there, and what is top-k without them?

**How** (`scripts/27_leak_check.py`, `hpc/leak_check.sbatch`, job 81304, CPU on an RTX 3070 node,
1 min). The 3,546 test transcripts are compared with the 13,419 MANE transcripts of the training
chromosomes (chr4–19, 22, X, Y; the training windows were cut from these genes):
- **mRNA** (exons joined): close paralogs, with minimap2 2.31 (`-x map-ont -c`, the preset
  OpenSpliceAI uses to remove paralogs) and again with MMseqs2 (nucleotide search, more
  sensitive), to be sure minimap2 misses none near the threshold;
- **genome region** (introns included): near-duplicate genes, with minimap2.

A test gene is **flagged** when one alignment covers at least 80% of it at 80% identity or more
(OpenSpliceAI's rule), in any of the three. A looser rule (80% identity over 50%) is counted too.
Top-k without the flagged genes uses step 22's own `pooled()` (95% interval over genes).

**Results** (`results/v4_leak/report.md`, the genes in `results/v4_leak/flagged_genes.tsv`):

| rule | mRNA, minimap2 | mRNA, MMseqs2 | region | flagged (any) |
|---|---:|---:|---:|---:|
| identity ≥ 80%, coverage ≥ 80% | 12 | 12 | 7 | **12 of 3,546 (0.3%)** |
| identity ≥ 80%, coverage ≥ 50% | 23 | 22 | 15 | 30 |

The 12 are known paralog pairs: DHFR2 (DHFR), FRG2C (FRG2B), GGTLC1 (GGTLC3), HNRNPCL1, HNRNPCL2
and HNRNPCL3 (HNRNPC), OR4F5 (OR4F17), POTED (POTEC), RPSA (RPSA2), TMA7 (TMA7B), TPTE (TPTE2),
ZC3H11B (ZC3H11C). Together they have 57 donors and 57 acceptors (of 36,103 each).

| run | donors: all genes | without the 12 | the 12 alone | acceptors: all | without the 12 | the 12 alone |
|---|---:|---:|---:|---:|---:|---:|
| E4 500M fine-tuned (best) | 0.9531 | 0.9531 (0.9507–0.9554) | 54/57 = 0.947 | 0.9563 | 0.9563 (0.9541–0.9585) | 55/57 = 0.965 |
| E4 500M frozen | 0.9425 | 0.9426 | 0.877 | 0.9404 | 0.9406 | 0.842 |
| E3 full | 0.9249 | 0.9250 | 0.860 | 0.9244 | 0.9243 | 0.965 |
| E3 LoRA | 0.9210 | 0.9211 | 0.877 | 0.9220 | 0.9220 | 0.930 |
| E2 | 0.8610 | 0.8611 | 0.772 | 0.8627 | 0.8627 | 0.842 |
| E0 | 0.5083 | 0.5083 | 0.544 | 0.4208 | 0.4209 | 0.368 |

What this means:
1. **Almost no test gene copies a training gene**: 12 of 3,546. Removing them changes no score
   by more than 0.0002.
2. **The 12 are not easier** for the models: the best model finds 54 of their 57 donors (0.947,
   against 0.953 on the rest), most runs score lower on them. No sign that the models remember
   training genes.
3. The split by chromosome works as intended. (This checks our model's training chromosomes.
   SpliceAI, V1, trained on other chromosomes: see there.)

## V5. Scoring against every GENCODE transcript's sites

**Question.** Top-k asks for the sites of one transcript per gene (MANE). Many genes have other
transcripts with other sites. How many "wrong picks" are real sites of another transcript, and
what is top-k when those count as correct? (The MANE score stays the main one.)

**How.** Step 22 now also writes, for every gene and class, the genome positions of its k picks
and `hits_any_transcript`: picks within 2 letters of a site of the same type (donor or acceptor)
of any GENCODE v50 transcript, the MANE transcript included, each site counted once (the same
one-to-one matching as `top_k`). The MANE fields are not touched, and the new code sits below
`pooled()`, which stays at lines 145–152. A new option `--out` writes a second scan of a run to
its own folder. The best model was scanned again:

```bash
hpc/submit.sh -p l40s --mem=48G hpc/per_position_genes.sbatch --config configs/e4_500m_full6000.yaml --out v5_e4_500m_full6000_genes
```

Smoke run job 81294, real run job 81295 (43 min on one L40S, code `3de3a62`).

**First: the saved best result reproduces exactly.** Every number and every text of the new
`genes.json` equals the saved `results/e4_500m_full6000_genes/genes.json` (checked value by value
with `compare_results.diff`): 34,408 of 36,103 donors and 34,525 of 36,103 acceptors, the same
intervals, the same mistakes. Only the new fields are added.

**Results** (`results/v5_e4_500m_full6000_genes/report.md`):

| | donors | acceptors |
|---|---:|---:|
| wrong picks (MANE score) | 1,695 | 1,578 |
| of these, a real site of the same type of another GENCODE transcript | **789 (47%)** | **755 (48%)** |
| top-k, MANE sites only (the main score) | 0.9531 (0.9507–0.9554) | 0.9563 (0.9540–0.9586) |
| top-k, a site of any GENCODE transcript counts | **0.9749** (0.9732–0.9766) | **0.9772** (0.9755–0.9788) |
| the same, chr1 / chr3 / chr20 / chr21 | 0.975 / 0.975 / 0.977 / 0.974 | 0.979 / 0.975 / 0.978 / 0.971 |

The same for SpliceAI (V1, scored by the same code): 1,194 of its 1,197 donor and 1,342 of its
1,343 acceptor "other transcript" picks are real sites of the same type; any-transcript top-k
0.9615 / 0.9666. Paired, on the same genes (step 24 `--hits hits_any_transcript`):

| best − SpliceAI, any transcript | donors | acceptors |
|---|---|---|
| all 3,546 genes | +0.0134 (+0.0111 to +0.0158) | +0.0106 (+0.0085 to +0.0127) |
| chr1 + chr3 (new to SpliceAI) | +0.0147 (+0.0119 to +0.0174) | +0.0119 (+0.0096 to +0.0143) |

What this means:
1. **About half of the best model's mistakes are not really mistakes**: real splice sites of
   another transcript of the same gene, of the right type. Counting them, it finds 97.5% of
   donors and 97.7% of acceptors. The MANE-only score (0.953 / 0.956) stays the main, stricter
   number.
2. **The gap to SpliceAI halves but stays**: +0.025 / +0.027 on the MANE score, +0.013 / +0.011
   here. So about half of V1's gap came from the labels (MANE against SpliceAI's canonical
   transcripts), and our best model is still ahead when that is taken out.
3. Re-scanning the saved model gives exactly the saved report, so the published numbers come from
   the saved model and nothing else.

---

# Improvements (from 11 Dec 2026)

Goal: improve the final model (NT-v2-500M + LoRA + U-Net head, 6,000-letter windows; 0.962 / 0.964,
mean of 3 seeds) **without changing the DNA model**, one change at a time, each with its own
config file. Rules as before: at most 2 L40S at once, a smoke run first, an email when a job ends
or fails, no earlier result changed or overwritten. Summary in plain words:
`results/IMPROVEMENTS.md`.

**Chosen on the validation genes, not the test genes.** Every variant is scored on the 1,178 MANE
genes of **chr2**, the validation chromosome (step 22 `--split val`, results in
`results/<run>_valgenes/`). Training runs of this round use step 21 `--no-test`, so they never
score the test windows or test genes (`hpc/pp_variant.sbatch`). The test genes (chr1, 3, 20, 21)
are scored **only for the final pick**, so its test score is not picked on the test set. (chr2
also gives the 3,200 validation windows for early stopping, as in every run before; it is never
used for training.)

**What counts as a gain.** Two runs of one recipe differ by up to about 0.005 (V3). So a variant
**helped** only if its paired gain over the baseline on the validation genes is at least 0.005
(mean of donors and acceptors) with both 95% intervals above 0; it is **worse** if both intervals
are below 0; otherwise **no change**. Baselines: for scoring variants (I1, I2) the same runs
scored the usual way; for training variants (I3–I6) the final model's seed-0 run
(`v2_500m_lora6000`), which starts from the same stage-1 head where the variant keeps it.

| item | change | config / script |
|---|---|---|
| I1 | ensemble: the 3 LoRA seeds' probabilities averaged (no training) | `scripts/29_scan_variants.py` |
| I2 | shifted windows: 12 scans per gene (window offsets 0 and 1,500 × token shifts 0–5), averaged; alone and with I1 (no training) | `scripts/29_scan_variants.py` |
| I3 | 12,282-letter windows (NT-v2's longest: 2,047 tokens + `<cls>`), both stages, LoRA | `configs/i3_500m_unet12282.yaml`, `configs/i3_500m_lora12282.yaml` |
| I4 | recipe: clipping also in stage 1, warm-up + cosine learning rate, stage 1 up to 40 epochs | `configs/i4_500m_unet6000.yaml`, `configs/i4_500m_lora6000.yaml` |
| I5 | head sees single letters: U-Net + letter part (one-hot letter, place in token) | `configs/i5_500m_unetletters6000.yaml`, `configs/i5_500m_lora_letters6000.yaml` |
| I6 | loss: focal (gamma 2) or class weights 1, 5, 5 (stage 2) | `configs/i6_focal2_lora6000.yaml`, `configs/i6_w155_lora6000.yaml` |

## I1 and I2. Ensemble of the 3 seeds, and shifted windows (no training)

**How** (`scripts/29_scan_variants.py`, `hpc/scan_variants.sbatch`). Each LoRA seed
(`v2_500m_lora6000`, `v3_500m_lora6000_s1`, `v3_500m_lora6000_s2`) scans every chr2 gene 12 times:
window offsets 0 and 1,500 letters × token shifts of 0–5 letters (with windows every 3,000
letters, offsets 3,000 and 4,500 would repeat 0 and 1,500). Each scan keeps step 22's rule (every
letter from the window where it is most central). The probabilities are saved per scan; a CPU
step averages them over scans and seeds and scores every variant with step 22's own code. Scan
jobs 88441 (seed 0), 88439 (seed 1), 88442 (seed 2), 4.5 h each on one L40S; combine job 88443
(13 min). Smoke runs first (jobs 88429–88432).

**Check: the scanner's offset 0, shift 0 is exactly step 22.** Step 22 scored seed 0 on chr2 the
usual way (`--split val`, job 88440). The scanner's `i12_s0_base` gives the same row for every one
of the 1,175 genes, and the same summary, mistakes and intervals (no number differs). (3 of the
1,178 chr2 genes, SH3RF3, INPP5D and TWIST2, have letters other than A/C/G/T and are skipped by
both.)

**Results on the validation genes** (chr2, 1,175 genes, top-k donors / acceptors;
`results/i12_*_valgenes/`):

| | seed 0 | seed 1 | seed 2 | ensemble (mean of the 3 seeds' probabilities) |
|---|---|---|---|---|
| step 22's scan (the baseline) | 0.9639 / 0.9653 | 0.9596 / 0.9655 | 0.9622 / 0.9655 | 0.9681 / 0.9705 |
| token shifts (6 scans) | 0.9709 / 0.9712 | 0.9668 / 0.9707 | 0.9696 / 0.9712 | 0.9729 / 0.9743 |
| window offsets (2 scans) | 0.9644 / 0.9662 | 0.9604 / 0.9668 | 0.9629 / 0.9667 | 0.9688 / 0.9712 |
| both (12 scans) | 0.9717 / 0.9712 | 0.9670 / 0.9715 | 0.9705 / 0.9714 | **0.9729 / 0.9740** |

Paired, on the same genes (step 24 `--split val`; "mean of 3 seeds" = each gene's hits averaged
over the three seeds), and the verdict by the rule above:

| change | against | donors | 95% | acceptors | 95% | verdict |
|---|---|---:|---|---:|---|---|
| I1: ensemble | mean of 3 seeds | +0.0062 | +0.0050 to +0.0076 | +0.0050 | +0.0039 to +0.0062 | **helped** (mean +0.0056) |
| I2: token shifts | mean of 3 seeds | +0.0072 | +0.0059 to +0.0085 | +0.0056 | +0.0043 to +0.0067 | **helped** (+0.0064) |
| I2: window offsets | mean of 3 seeds | +0.0007 | +0.0001 to +0.0013 | +0.0011 | +0.0005 to +0.0017 | no change (+0.0009) |
| I2: both | mean of 3 seeds | +0.0078 | +0.0065 to +0.0091 | +0.0059 | +0.0047 to +0.0072 | **helped** (+0.0069) |
| I1 + I2: ensemble, both | mean of 3 seeds | **+0.0109** | +0.0093 to +0.0126 | **+0.0085** | +0.0070 to +0.0101 | **helped** (+0.0097) |
| I2 on top of I1: ensemble, both | ensemble | +0.0047 | +0.0031 to +0.0063 | +0.0035 | +0.0021 to +0.0050 | no change by the rule (+0.0041) |

Each seed alone shows the same: token shifts +0.007 / +0.005 to +0.006, offsets about +0.001.

What this means:
1. **Reading each gene with the tokens shifted by 1–5 letters and averaging helps as much as an
   ensemble of 3 trained models** (+0.006 each), at no training cost: NT-v2 reads 6-letter tokens,
   and a site at a different place inside a token is read a little differently.
2. **Moving the windows by 1,500 letters adds almost nothing** (+0.001): the most-central-window
   rule already gives every letter a well-placed window.
3. **Together, ensemble + token shifts gain +0.011 / +0.009** on chr2 (0.973 / 0.974). The shifts
   still add +0.004 / +0.004 on top of the ensemble, clear (interval above 0) but under the 0.005
   bar, so by the rule they do not count there.
4. Cost: token shifts read every gene 6 times, the ensemble 3 times; both together 18 times
   (window offsets add nothing and can be left out).

## Rule added on 11 Dec 2026, before I4's result

**The first I3 run is confounded.** Its stage 1 (`i3_500m_unet12282`, job 88445) broke down at epoch
4: the training loss jumped from 0.00022 to 0.145 and validation top-k fell to 0.33 / 0.31; early
stopping then kept epoch 2. Its stage 2 (`i3_500m_lora12282`, job 88447) starts from that weak
head. So this run mixes two things, the long windows and a broken stage 1. It is reported, but
**not as a verdict on long windows**. I3 is run again (`i3b`, below) with a healthy stage 1.

A stage 1 **collapses** when, after epoch 2, validation top-k falls below 0.5 for donors or
acceptors, or the training loss jumps to more than 10 times the previous epoch's. (Both breakdowns
so far did: V3 seed 2, 0.0003 → 0.061 and top-k 0.04; I3, 0.00022 → 0.145 and top-k 0.33.)

From now on:
1. **I5, I6 and I3 again wait for I4's result, then use the I4 recipe** (gradient clipping in stage 1
   too, warm-up + cosine learning rate, stage 1 up to 40 epochs). Each is compared on chr2 with the
   I4 run itself (same recipe, same seed, same stage-1 head where it keeps one), so each still
   changes one thing.
2. **If I4 helps** on chr2, its recipe becomes the default.
3. **If I4 gives "no change" on chr2 but its stage 1 does not collapse, we still adopt gradient
   clipping in stage 1 as the default: for stability, not for score.** Clipping then gives no
   measurable gain on chr2, but without it 2 of the last 5 stage-1 runs broke down (V3 seed 2, I3),
   and one breakdown can spoil a whole two-stage run. The rest of the I4 recipe (warm-up, cosine,
   the 40-epoch cap) is then not adopted, and the reports say plainly why clipping is kept.
4. **If I4 is worse** on chr2, nothing else is run until we decide.

Configs for the runs after I4 (all on the I4 recipe; each differs from its I4 config in one thing):

| item | change against the I4 run | config |
|---|---|---|
| I3 again | 12,282-letter windows, both stages | `configs/i3b_500m_unet12282.yaml`, `configs/i3b_500m_lora12282.yaml` |
| I5 | the letter head, both stages | `configs/i5b_500m_unetletters6000.yaml`, `configs/i5b_500m_lora_letters6000.yaml` |
| I6 | focal loss (gamma 2), stage 2 from I4's stage-1 head | `configs/i6b_focal2_lora6000.yaml` |
| I6 | class weights 1, 5, 5, stage 2 from I4's stage-1 head | `configs/i6b_w155_lora6000.yaml` |

The first I5 / I6 configs (`i5_*`, `i6_*`, old recipe) had only their smoke runs and are not run.

## I4. Training recipe: clipping in stage 1, warm-up + cosine, stage 1 up to 40 epochs

**How.** `configs/i4_500m_unet6000.yaml` (stage 1: gradient clipping 1.0 also with the frozen DNA
model, 500 warm-up steps then a half-cosine learning rate, at most 40 epochs, patience 10) and
`configs/i4_500m_lora6000.yaml` (stage 2, LoRA from that head: 200 warm-up steps then cosine;
otherwise the final model's recipe). Seed 0, no test scoring (`--no-test`), scored on chr2.
Smoke runs 88435, 88449; real runs 88448 (stage 1, 11.4 h) and 88450 (stage 2, 9.2 h).

**Stage 1 did not collapse.** Its largest training-loss jumps were ×2.4 (epoch 4: 0.00027 →
0.00065) and ×1.6 (epoch 8); validation top-k never fell below 0.91 after epoch 2. It used all 40
epochs and kept epoch 36 (validation loss 0.000151; the old stage 1 kept epoch 20, 0.000164), still
improving slowly at the end. Stage 2 kept epoch 10 of 12 (validation loss 0.000074; the final
model's seed 0: 0.000096).

**Results on chr2** (1,175 genes; `results/i4_500m_lora6000_valgenes/`, `results/compare/`):

| | final model, seed 0 (`v2_500m_lora6000`) | **I4** |
|---|---:|---:|
| top-k donors / acceptors | 0.9639 / 0.9653 | **0.9714 / 0.9712** |
| any GENCODE transcript (V5) | 0.9814 / 0.9821 | 0.9873 / 0.9864 |
| wrong picks, donor / acceptor | 513 / 493 | 407 / 409 |
| true sites given below 0.01 | 155 / 195 | 112 / 141 |

| I4 against | donors | 95% | acceptors | 95% | verdict |
|---|---:|---|---:|---|---|
| the final model, seed 0 (same seed) | **+0.0075** | +0.0052 to +0.0096 | **+0.0059** | +0.0039 to +0.0080 | **helped** (mean +0.0067) |
| the mean of its 3 seeds | +0.0095 | +0.0077 to +0.0113 | +0.0058 | +0.0042 to +0.0074 | |
| the final model, seed 0, any GENCODE transcript | +0.0058 | +0.0041 to +0.0076 | +0.0044 | +0.0026 to +0.0060 | |

What this means:
1. **The new recipe helps** by the rule (+0.0075 / +0.0059 on chr2, both intervals above 0, mean
   above 0.005), with no collapse in stage 1. One seed so far; the 0.005 bar is there for the seed
   noise, and the final combined run repeats it with 3 seeds.
2. **By rule 2, the I4 recipe is now the default**: gradient clipping in stage 1 too, warm-up +
   cosine learning rate, stage 1 up to 40 epochs. I3 again, I5 and I6 run on it and are compared
   with this run.
3. It cannot say which part helped most (clipping, schedule or longer stage 1); the item was one
   recipe change, as planned.

## I3, first run (confounded). 12,282-letter windows with a broken stage 1

**Not a verdict on long windows** (rule of 11 Dec). Stage 1 (`i3_500m_unet12282`, job 88445)
collapsed at epoch 4 (training loss 0.00022 → 0.145, validation top-k 0.33 / 0.31) and early
stopping kept epoch 2. Stage 2 (`i3_500m_lora12282`, job 88447, 9.8 h, 32.1 GB in passes of 2
windows, 69 min per epoch) started from that head and kept epoch 4 of 8.

On chr2: 0.9650 / 0.9655, against 0.9639 / 0.9653 for the final model's seed 0: +0.0011 (−0.0016
to +0.0036) / +0.0001 (−0.0025 to +0.0026). With a stage-1 head trained for 2 epochs instead of
20, this cannot separate the effect of the longer windows from the damage of the collapse. I3 is
run again on the I4 recipe (`configs/i3b_*`, jobs 89601–89604) with a healthy stage 1.

## I3 again, I5 and I6 on the I4 recipe (`i3b_*`, `i5b_*`, `i6b_*`)

**How.** Six runs on the I4 recipe, seed 0, no test scoring (`--no-test`), scored on chr2
(`hpc/pp_variant.sbatch`). Each differs from its I4 run in one thing (table of 11 Dec above).
Smoke runs first (jobs 89601, 89603, 89605, 89607, 89609, 89611). Judged on 23 Dec 2026 by the
rule above. The test genes were not scored.

| run | change against its I4 run | job | time (training + chr2 scan) | peak GPU memory | epochs run / kept |
|---|---|---|---:|---:|---|
| `i3b_500m_unet12282` | 12,282-letter windows, stage 1 | 89602 | 18.0 h | 10.0 GB | 40 / 30 |
| `i3b_500m_lora12282` | 12,282-letter windows, stage 2 | 89604 | 14.5 h | 32.1 GB | 12 / 11 |
| `i5b_500m_unetletters6000` | letter head, stage 1 | 89610 | 11.8 h | 6.3 GB | 40 / 36 |
| `i5b_500m_lora_letters6000` | letter head, stage 2 | 89612 | 9.2 h | 19.9 GB | 12 / 10 |
| `i6b_focal2_lora6000` | focal loss (gamma 2), stage 2 from I4's head | 89606 | 9.2 h | 19.9 GB | 12 / 10 |
| `i6b_w155_lora6000` | class weights 1, 5, 5, stage 2 from I4's head | 89608 | 9.1 h | 19.9 GB | 12 / 10 |

For comparison, I4: stage 1 11.4 h and 6.3 GB, stage 2 9.2 h and 19.9 GB.

**No stage 1 collapsed** (rule of 11 Dec). `i3b_500m_unet12282`: its largest training-loss jump
was ×2.0 (epoch 3: 0.00030 → 0.00060). At that epoch validation top-k fell to 0.593 / 0.548,
above the 0.5 line, and it was back at 0.932 / 0.932 one epoch later.
`i5b_500m_unetletters6000`: largest jump ×1.3; lowest validation top-k after epoch 2: 0.922 / 0.899.

**Results on chr2** (1,175 genes; `results/<run>_valgenes/`, `results/compare/`). Stage 1 runs
are compared with I4's stage 1 (`i4_500m_unet6000`), stage 2 runs with I4 itself
(`i4_500m_lora6000`).

| stage 1 (frozen DNA model) | I4 stage 1 | I3 again | I5 |
|---|---:|---:|---:|
| top-k donors / acceptors | 0.9445 / 0.9395 | 0.9555 / 0.9507 | 0.9468 / 0.9422 |
| wrong picks, donor / acceptor | 789 / 861 | 633 / 701 | 756 / 822 |

| stage 2 (LoRA) | **I4** | I3 again | I5 | I6 focal loss | I6 weights 1, 5, 5 |
|---|---:|---:|---:|---:|---:|
| top-k donors / acceptors | 0.9714 / 0.9712 | 0.9759 / 0.9745 | 0.9724 / 0.9695 | 0.9710 / 0.9700 | 0.9699 / 0.9688 |
| any GENCODE transcript (V5) | 0.9873 / 0.9864 | 0.9901 / 0.9889 | 0.9879 / 0.9853 | 0.9868 / 0.9861 | 0.9871 / 0.9852 |
| wrong picks, donor / acceptor | 407 / 409 | 343 / 362 | 392 / 434 | 413 / 426 | 428 / 443 |
| true sites given below 0.01 | 112 / 141 | 89 / 131 | 110 / 121 | 13 / 16 | 58 / 76 |

Paired on the same genes (step 24 `--split val`), and the verdict by the rule (**helped**: mean
of donors and acceptors at least 0.005 with both intervals above 0; **worse**: both intervals
below 0; otherwise **no change**):

| run | against | donors | 95% | acceptors | 95% | verdict |
|---|---|---:|---|---:|---|---|
| I3 again, stage 1 | I4 stage 1 | **+0.0110** | +0.0082 to +0.0137 | **+0.0113** | +0.0077 to +0.0147 | **helped** (mean +0.0112) |
| I3 again, stage 2 | I4 | +0.0045 | +0.0025 to +0.0064 | +0.0033 | +0.0014 to +0.0051 | no change by the rule (+0.0039) |
| I5, stage 1 | I4 stage 1 | +0.0023 | +0.0003 to +0.0043 | +0.0027 | +0.0004 to +0.0050 | no change by the rule (+0.0025) |
| I5, stage 2 | I4 | +0.0011 | −0.0006 to +0.0026 | −0.0018 | −0.0035 to −0.0002 | no change (−0.0004) |
| I6 focal loss | I4 | −0.0004 | −0.0019 to +0.0011 | −0.0012 | −0.0028 to +0.0004 | no change (−0.0008) |
| I6 class weights 1, 5, 5 | I4 | −0.0015 | −0.0032 to +0.0002 | −0.0024 | −0.0041 to −0.0007 | no change (−0.0020) |

Any GENCODE transcript, stage 2 against I4: I3 again +0.0028 (+0.0011 to +0.0044) / +0.0025
(+0.0009 to +0.0040); I5 +0.0006 / −0.0011; I6 focal loss −0.0005 / −0.0003; I6 weights −0.0001 /
−0.0012 (for these three every interval includes 0).

What this means:
1. **None of the three changes counts as a gain for the final model.** By the rule, I3, I5 and
   both I6 runs are "no change" against I4. The model stays as it is: the I4 recipe, 6,000-letter
   windows, the U-Net head, plain cross-entropy.
2. **I3, long windows: a clear gain, but under the bar.** With the frozen DNA model, 12,282
   letters help a lot (+0.011 / +0.011). After LoRA most of that is gone: +0.0045 / +0.0033.
   Both intervals are above 0, but the mean, +0.0039, is below 0.005, which is what two seeds of
   one recipe can differ by, and this is one seed. It also costs more: stage 2 takes 14.5 h and
   32.1 GB against 9.2 h and 19.9 GB, stage 1 18.0 h against 11.4 h.
3. **I5, the letter head: no gain.** A little better in stage 1 (+0.0023 / +0.0027, clear but
   under the bar). After LoRA: donors +0.0011, acceptors −0.0018 (the acceptors' interval is
   below 0).
4. **I6, focal loss: other probabilities, the same picks.** Top-k does not move (−0.0004 /
   −0.0012). True sites given below 0.01 fall from 112 / 141 to 13 / 16, but the wrong picks
   stay (413 / 426 against 407 / 409). Top-k only looks at the order of the probabilities.
5. **I6, class weights 1, 5, 5: slightly lower.** −0.0015 / −0.0024. The acceptors' interval is
   below 0, the donors' reaches +0.0002, so by the rule it is "no change", not "worse".
6. **What helped in this round, by the rule:** I1 (ensemble), I2 (token shifts) and I4 (recipe).

# Training curves and dataset sizes (22 Dec 2026)

Tasks from the meeting of 21 Dec. No experiment was run again for this.

## Training curves of every run (`scripts/30_training_curves.py`)

```bash
python scripts/30_training_curves.py                        # laptop or cluster, seconds, no GPU
python scripts/30_training_curves.py --verify-checkpoints   # also compare with every head.pt
```

One figure per run in `results/figures/curves/<run>.png`: loss per epoch (train and validation)
and top-k per epoch, with a dashed line at the epoch whose weights were kept. The numbers of all
runs are in `results/figures/curves/README.md`. 29 runs have a figure: every trained run on the
cluster. `e3_check_bf16` has none (it was only scored, 0 epochs); `i5_*` and `i6_*` only had
smoke runs (their real runs are `i5b_*` and `i6b_*`). The training records of the six newest runs
(`results/i3b_*`, `i5b_*`, `i6b_*`: `runs.json`, `report.md`, loss curve) were fetched for this;
their chr2 scores and verdicts are in "I3 again, I5 and I6 on the I4 recipe" above.

**Where the numbers come from.** Step 21 keeps one row per epoch and saves the same list twice:
in `results/<run>/runs.json` (`history`, in git) and in the run's checkpoint `head.pt`
(`history`, on the cluster). The script reads `runs.json`. On the cluster the two lists are equal
for all 29 runs (`--verify-checkpoints`, 22 Dec 2026).

**What one row holds** (all runs before 22 Dec 2026): `epoch`; `train_loss` (mean over the epoch,
while the weights change, dropout on); `val_loss` (after the epoch, dropout off);
`val_top_k_donor` and `val_top_k_acceptor` (top-k over all letters of the validation windows,
after the epoch); `seconds`. Nothing else.

- **Train top-k per epoch was never measured**, so the old figures show validation top-k only.
  It cannot be made now without training again: only the kept epoch's weights were saved.
- **Losses were saved with 5 decimals.** The best runs have losses near 0.00007, so their loss
  curves move in steps of one digit.
- **Validation = the chr2 windows of early stopping** (3,200 windows in the 6,000-letter runs).
  No test window or test gene is read. This top-k is over windows; the reports' top-k is per gene (step 22).

**Added to step 21, for future runs only** (`--train-sample-bases`, on by default). After every
epoch a fixed, seeded sample of training windows is scored exactly like the validation windows
(same number of letters: 3,200 windows in a 6,000-letter run). Each row gets `train_sample_loss`,
`train_sample_top_k_donor` and `train_sample_top_k_acceptor`, and the figures then show train
and validation top-k side by side. Losses are now saved with 7 decimals. The sample is only
scored (no gradient, dropout off, its own random numbers). Checked on the laptop CPU with a tiny
made-up dataset: with the sample on and off, the train loss, validation loss and validation
top-k of every epoch are identical. Cost: one more scoring pass per epoch, the size of the
validation pass.

Smoke run on the cluster (job 132005, not a result): `configs/e2_unet6000.yaml --smoke --no-test
--run trainsample_check`, frozen NT-v2-50M + U-Net, 2 epochs, 25 sample windows. Every row has
the three new numbers, and `runs.json` has `train_sample_windows`. Peak GPU memory 4.1 GB, as
`e2_mlp_big` before. It ran on an RTX 3070: the L40S node took no new jobs on 22 Dec (state
"draining", reason "Prolog error"), and LoRA needs about 20 GB. **Still to do:** a LoRA smoke run
on an L40S before the next real run.

**What the curves show** (numbers in `results/figures/curves/README.md`):

- One "epoch" is 29,713 windows, 19.3% of the 153,657 train windows. One pass over the train
  windows is 5.2 epochs.
- **Fine-tuned runs start to fit the windows they have seen.** The train loss falls in one step
  when the second pass begins (epoch 6): `i4_500m_lora6000` 0.00010 → 0.00007,
  `e4_500m_full6000` 0.00012 → 0.00009, `v2_500m_lora6000` 0.00010 → 0.00009. The validation loss
  does not make that step. In `i4_500m_lora6000` it is lowest at epochs 9–10 (0.00007) and rises
  to 0.00008 at epochs 11–12 while the train loss goes on down to 0.00004.
- **The gap at the kept epoch is small:** `i4_500m_lora6000` train 0.00006, validation 0.00007.
  The train loss is measured with dropout on and while the weights move, so the real gap is a
  little larger than these two numbers show. The new train sample will measure it.
- **Frozen runs** (stage 1) have train and validation loss close together for 20–40 epochs
  (4–8 passes), e.g. `e4_500m_unet6000` 0.00017 / 0.00016 at its last epoch.

## Dataset sizes (`scripts/31_dataset_sizes.py`, `docs/DATASET.md`)

`docs/DATASET.md` has the tables: genes, 6,000-letter windows, letters, donor and acceptor sites
and the share of "none" letters, for train, validation and test. Its numbers are read from the
files the pipeline wrote when it built and scored the data. `scripts/31_dataset_sizes.py`
(`hpc/dataset_sizes.sbatch`) counts everything again from the data files and the genome and
checks itself against those files. It also cuts the test chromosomes the way the dataset was cut
and counts the windows, without saving them: for this `16_genome_dataset.build_per_position_tiled`
got an optional `only` argument (the dataset build does not use it, its output is unchanged).

It ran on the cluster on 22 Dec 2026 (job 132037, 66 seconds, about 4 GB of memory). Its four checks
all say "the same": chr2 cut again gives `val.parquet`'s numbers, the train and early-stopping
counts equal step 21's, and the validation and test genes equal the gene reports.

**Found on the way:** the windows of two close genes of one strand overlap. 4,958,888 train
letters (0.54%) are in two windows, and 1,231 of the 133,465 donor labels are a site counted
twice. It is inside one split (no leak) and does not touch the gene scores of step 22. The
numbers per split are in `docs/DATASET.md`.

# Learning-curve test: does more training data help? (prepared 23 Dec 2026, runs submitted that evening)

**Question.** Does the final recipe still get better when it gets more train genes? If it does
not, a training set 10 times bigger is unlikely to pay. This section, the four config files and
the rule below were committed **before any run**.

**The draw is by whole genes** (changed on 23 Dec 2026, before any run; the first version of this
section drew single windows, and no run used it). A bigger training set would bring new genes, so
the test leaves whole genes out.

**The runs.** The final recipe (NT-v2-500M, stage 1 frozen + U-Net, stage 2 LoRA, I4 recipe,
seed 0) trained on a share of the train genes. The 100% point is I4 itself.

| share of the train genes | genes | windows | share of the windows | stage 1 | stage 2 |
|---|---:|---:|---:|---|---|
| 25% | 3,356 | 37,828 | 24.6% | `configs/lc25_500m_unet6000.yaml` | `configs/lc25_500m_lora6000.yaml` |
| 50% | 6,710 | 75,200 | 48.9% | `configs/lc50_500m_unet6000.yaml` | `configs/lc50_500m_lora6000.yaml` |
| 100% | 13,419 | 153,657 | 100% | `i4_500m_unet6000` (done) | `i4_500m_lora6000` (done) |

The genes and windows of each share were counted on the train data with step 21's own draw
(`scripts/32_gene_shares.py`, job 134427, 33 seconds, no model; `results/lc_gene_shares/`).

- **One change.** Each config is its I4 config with one more line, `train_gene_fraction` (step 21
  `--train-gene-fraction`). Stage 2 starts from the stage-1 head of the same share, so no stage
  sees more than its share.
- **Which genes.** One seeded order of the train genes (seed 0); a share takes its beginning. So
  the 25% genes are inside the 50%. A drawn gene comes with all its windows.
- **Genes that touch are drawn together.** Two genes are one group if they share a window or if
  their windows share letters (the windows of close genes overlap, `docs/DATASET.md`). The 13,419
  genes make 11,269 groups: 9,796 genes stand alone, 3,623 are in groups of 2 or more (the largest
  has 22). The order above is an order of groups. So no gene is cut, and no letter of a kept
  window is in a window that is left out: a gene that is left out is not seen at all.
- **Counted, not assumed** (`results/lc_gene_shares/report.md`): genes cut 0, letters shared with
  left-out windows 0, the 25% inside the 50%: yes.
- **Everything else as I4.** The same letters per epoch (29,713 windows), per batch and in
  validation, the same epochs and learning-rate schedule. So every run takes the same number of
  steps; a smaller set is passed over more often (one pass = 1.27 epochs at 25%, 2.53 at 50%,
  5.17 at 100%).
- **Scored on chr2 only.** Early stopping on the same 3,200 chr2 windows, then the 1,175 chr2
  genes (step 22 `--split val`, `hpc/pp_variant.sbatch`). Step 21 runs with `--no-test`: it
  loads the test windows, as every run does, but never scores them, and no test gene is read.
- **Checked on the laptop** (made-up data, CPU): without the option, and with
  `--train-gene-fraction 1`, step 21 gives the same numbers as the code of 22 Dec. A made-up file
  with known gene groups gives the expected groups and shares.

**What is compared** (step 24 `--split val`: paired, 2,000 bootstrap samples of genes). The
verdict is on stage 2, the final model. Stage 1 is reported, not judged.

- **Step A, 50% → 100% of the genes:** `i4_500m_lora6000` against `lc50_500m_lora6000`.
- **Step B, 25% → 50% of the genes:** `lc50_500m_lora6000` against `lc25_500m_lora6000`.

**The rule for reading the result.**

1. **More data still helps** if step A is a gain of at least 0.005 (mean of donors and acceptors)
   with both 95% intervals above 0. This is the bar of the improvements round: each point is one
   seed, and two seeds of one recipe differ by up to 0.005. Then the three points are run again
   with seeds 1 and 2 before any bigger training set is built.
2. **No sign that more data helps** if step A is under 0.005, or one of its intervals includes 0.
   Then we do not build a bigger training set now. If step A is clear (both intervals above 0)
   but under 0.005, we say so in words, as for I3.
3. **Step B checks the shape.** A learning curve flattens, so we expect B to be at least as large
   as A. If A is larger than B by more than 0.005, the curve is not smooth and one seed is not
   enough: nothing is concluded before seeds 1 and 2.
4. **What a 10 times bigger set could give.** 10 times is 3.3 doublings. If step A helps, we
   report the range from A (the curve goes flat after one more doubling) to 3.3 × A (every
   doubling gives as much as the last one, which a flattening curve does not). No more is claimed.
5. **A broken run is not a point of the curve.** If a stage 1 collapses (rule of 11 Dec), the run
   is made again with the same config under a new run name, and the first result stays.

**Limits, said in advance.** (a) One seed per point: one draw of genes and one training seed.
(b) The shares are 25% and 50% of the genes; their windows are 24.6% and 48.9%, because genes
differ in length. (c) The genes that are left out are human genes of the same chromosomes, and
some are relatives of genes that are kept. So this measures more human genes of the same kind,
not other species. (d) I4 ran before step 21 scored a train sample each epoch; that scoring does
not change the training (checked on 22 Dec).

**How the runs are started** (written on 23 Dec, when the L40S node took jobs again, and
committed before any run). At most 2 L40S at a time. Cost: like I4, about 11.4 h for stage 1 and
9.2 h for stage 2, for two shares: about 41 GPU-hours, or about 21 hours with 2 L40S.

- **The gate first:** a LoRA smoke run of the new code on an L40S. Only if it passes is anything
  else submitted.
- **Stage 2 waits for a collapse check.** When both stage-1 runs are done, a small job applies the
  collapse rule of 11 Dec to them (`scripts/check_collapse.py`, `hpc/stage1_gate.sbatch`). If a
  stage 1 collapsed, the job fails and SLURM cancels the stage-2 jobs that wait for it
  (`--dependency=afterok`). So no stage 2 starts from a broken head.
- **A job could not load torch on 23 Dec** (job 138500, the first try of the gate, failed after
  one second, before our code ran): `libtorch_cpu.so: failed to map segment from shared object`.
  Cause: since 20:17 that day the login node limits virtual memory to 2 GB, and SLURM passes the
  limits of the shell that submits a job into the job. Inside a job this is only a soft limit
  (the hard limit there is unlimited), so every job file in `hpc/` now puts it back with
  `ulimit -Sv unlimited`. Checked in a CPU job: torch fails to load with the limit and loads
  after that line.

```bash
# 0. the gate: a LoRA smoke run of the new code on an L40S (not a result)
hpc/submit.sh -p l40s hpc/per_position.sbatch --config configs/i4_500m_lora6000.yaml \
    --smoke --no-test --run lc_smoke_lora --train-gene-fraction 0.25
# 1. stage 1, both shares at once (2 L40S): smoke runs, then the real runs (jobs J25 and J50)
hpc/submit.sh hpc/pp_variant.sbatch configs/lc25_500m_unet6000.yaml --smoke
hpc/submit.sh hpc/pp_variant.sbatch configs/lc50_500m_unet6000.yaml --smoke
hpc/submit.sh hpc/pp_variant.sbatch configs/lc25_500m_unet6000.yaml             # job J25
hpc/submit.sh hpc/pp_variant.sbatch configs/lc50_500m_unet6000.yaml             # job J50
# 2. the collapse check, when J25 and J50 are done (job G): it fails if a stage 1 collapsed
hpc/submit.sh --dependency=afterok:J25:J50 --kill-on-invalid-dep=yes \
    hpc/stage1_gate.sbatch lc25_500m_unet6000 lc50_500m_unet6000
# 3. stage 2: the smoke runs wait for G, each real run waits for its own smoke run
hpc/submit.sh --dependency=afterok:G --kill-on-invalid-dep=yes hpc/pp_variant.sbatch configs/lc25_500m_lora6000.yaml --smoke
hpc/submit.sh --dependency=afterok:G --kill-on-invalid-dep=yes hpc/pp_variant.sbatch configs/lc50_500m_lora6000.yaml --smoke
hpc/submit.sh --dependency=afterok:<its smoke run> --kill-on-invalid-dep=yes hpc/pp_variant.sbatch configs/lc25_500m_lora6000.yaml
hpc/submit.sh --dependency=afterok:<its smoke run> --kill-on-invalid-dep=yes hpc/pp_variant.sbatch configs/lc50_500m_lora6000.yaml
# 4. on the laptop, after fetching results/<run>/ and results/<run>_valgenes/
python scripts/24_compare_runs.py --split val --base lc50_500m_lora6000 --runs i4_500m_lora6000    # step A
python scripts/24_compare_runs.py --split val --base lc25_500m_lora6000 --runs lc50_500m_lora6000  # step B
python scripts/24_compare_runs.py --split val --base lc50_500m_unet6000 --runs i4_500m_unet6000    # stage 1, reported
python scripts/24_compare_runs.py --split val --base lc25_500m_unet6000 --runs lc50_500m_unet6000
```

**Submitted on 23 Dec 2026** (cluster time 21:47 to 22:02; code `e2a9ca3`). At most 2 L40S at a time.

| job | what | waits for | state at 22:02 |
|---|---|---|---|
| 138500 | the gate, first try | | failed after 1 second: torch could not load (the login node's limit, above) |
| 138505 | the gate: LoRA smoke run of the new code, on an L40S | | **passed** (34 seconds) |
| 138506, 138507 | stage-1 smoke runs, 25% and 50% | | passed (2 minutes each) |
| 138508 | stage 1, 25% of the genes (`lc25_500m_unet6000`) | | running |
| 138509 | stage 1, 50% of the genes (`lc50_500m_unet6000`) | | running |
| 138510 | the collapse check of both stage-1 runs | 138508 and 138509 | waiting |
| 138511, 138512 | stage-2 smoke runs, 25% and 50% | 138510 | waiting |
| 138513 | stage 2, 25% (`lc25_500m_lora6000`) | 138511 | waiting |
| 138514 | stage 2, 50% (`lc50_500m_lora6000`) | 138512 | waiting |

- **Why the gate counts as passed** (job 138505, `results/lc_smoke_lora_smoke/` on the cluster,
  not a result). It ended without error. LoRA is on 174 layers with 5,226,496 weights and the
  peak GPU memory is 19.9 GB, as in the I4 LoRA smoke run of 12 Dec (job 88449). It starts from
  the same head and scores the same 25 validation windows as that run, and gives the same
  validation top-k, 0.9583 / 1.0. The share was drawn (25 of the smoke run's 101 genes, with all
  their windows), every epoch row has the train-sample numbers, and the test windows were not
  scored.
- **The stage-1 smoke runs** behave like the I4 stage-1 smoke run of 11 Dec (job 88435): the loss
  stays near 1.0928 for both epochs (there: 1.0927 and 1.0921), with 6.3 GB. The warm-up keeps
  the learning rate near 0 during a smoke run's few steps.
- **The real runs train on the counted shares.** Their logs say 3,356 of 13,419 genes with 37,828
  windows (job 138508) and 6,710 genes with 75,200 windows (job 138509), 29,713 windows per epoch
  and 3,200 validation windows, as planned.
- **Until the last job ends, the cluster's code stays as it is** (no `sync_to_hpc.sh` with code
  changes), so stage 2 runs on the same code as stage 1.

## Learning-curve test: results (fetched on 1 Jan 2027)

All seven jobs ended on 24 Dec 2026, on code `e2a9ca3`. Their result folders were fetched on
1 Jan 2027: `results/lc25_*` and `results/lc50_*` (step 21), each with its `_valgenes` folder
(step 22 `--split val`). No test window and no test gene was scored.

| run | share of the genes | job | job time | epochs run / kept | chr2 top-k, donors / acceptors |
|---|---|---|---:|---|---|
| `lc25_500m_unet6000` | 25%, stage 1 | 138508 | 5 h 50 min | 18 / 8 | 0.9354 / 0.9273 |
| `lc50_500m_unet6000` | 50%, stage 1 | 138509 | 9 h 29 min | 30 / 20 | 0.9414 / 0.9337 |
| `i4_500m_unet6000` | 100%, stage 1 | 88448 | 11.4 h | 40 / 36 | 0.9445 / 0.9395 |
| `lc25_500m_lora6000` | 25%, stage 2 | 138513 | 4 h 58 min | 6 / 2 | 0.9589 / 0.9582 |
| `lc50_500m_lora6000` | 50%, stage 2 | 138514 | 7 h 17 min | 9 / 5 | 0.9661 / 0.9655 |
| `i4_500m_lora6000` | 100%, stage 2 | 88450 | 9.2 h | 12 / 10 | 0.9714 / 0.9712 |

**No stage 1 collapsed** (job 138510, `scripts/check_collapse.py`). After epoch 2 the largest
training-loss jump is ×1.0 for `lc25_500m_unet6000` and ×1.5 for `lc50_500m_unet6000`, and the
lowest validation top-k is 0.8977 and 0.898. So the gate opened and stage 2 ran (smoke runs 138511
and 138512 first).

Paired on the 1,175 chr2 genes (step 24 `--split val`; `results/compare/`). "Mean" is the mean of
donors and acceptors.

| step | B − A | donors | 95% | acceptors | 95% | mean |
|---|---|---:|---|---:|---|---:|
| **A: 50% → 100%**, stage 2 | `i4_500m_lora6000` − `lc50_500m_lora6000` | +0.0053 | +0.0032 to +0.0073 | +0.0058 | +0.0037 to +0.0079 | **+0.0055** |
| **B: 25% → 50%**, stage 2 | `lc50_500m_lora6000` − `lc25_500m_lora6000` | +0.0072 | +0.0046 to +0.0098 | +0.0072 | +0.0048 to +0.0099 | **+0.0072** |
| 50% → 100%, stage 1 (reported) | `i4_500m_unet6000` − `lc50_500m_unet6000` | +0.0032 | +0.0010 to +0.0054 | +0.0058 | +0.0036 to +0.0080 | +0.0045 |
| 25% → 50%, stage 1 (reported) | `lc50_500m_unet6000` − `lc25_500m_unet6000` | +0.0060 | +0.0037 to +0.0084 | +0.0064 | +0.0041 to +0.0088 | +0.0062 |

**Read by the rule above** (committed on 23 Dec, before any run):

1. **Rule 1: more data still helps.** Step A is +0.0055, at least 0.005, and both its intervals
   are above zero. It is only just over the bar. So the three points are to be run again with
   seeds 1 and 2 before any bigger training set is built. Not started.
2. **Rule 3: the shape is as expected.** B (+0.0072) is at least as large as A (+0.0055): the
   curve flattens.
3. **Rule 4: what a 10 times bigger set could give.** Between +0.0055 and 3.3 × 0.0055 = +0.018.
   No more is claimed.
4. **Rule 5: no point is left out.** No stage 1 collapsed.

Also seen:

- **With fewer genes, early stopping keeps an earlier epoch:** stage 2 kept epoch 2 (25%), 5 (50%)
  and 10 (100%).
- **These four runs are the first with the train sample of 22 Dec.** `lc25_500m_lora6000` at its
  last epoch (6): top-k 0.9928 / 0.9927 on the train sample, 0.9572 / 0.9546 on the validation
  windows. At its kept epoch (2): 0.9748 / 0.9732 against 0.9524 / 0.9498. `lc50_500m_lora6000` at
  its kept epoch (5): 0.9825 / 0.9839 against 0.9636 / 0.9608.
- The four runs have no figure in `results/figures/curves/` yet
  (`python scripts/30_training_curves.py` draws every run and rewrites the index).

# For the report (1 Jan 2027)

`docs/REPORT.md` (with `REPORT.pdf` and `REPORT_CLAIMS.md`) is the project report the advisor
asked for on 28 Dec. No model ran for it. What was made from saved files:

- **Figures:** `scripts/33_report_figures.py` (figures 1, 2, 3 and 6 of the report);
  `scripts/34_report_pdf.py` turns the Markdown into the PDF.
- **Two paired comparisons** (step 24, test genes): the 3-seed mean of NT-v2-500M + LoRA against
  NT-v2-50M + LoRA, +0.0407 (+0.0385 to +0.0431) / +0.0421 (+0.0400 to +0.0442); and NT 2.5B +
  LoRA against NT-v2-500M + LoRA (seed 0), −0.0126 (−0.0144 to −0.0108) / −0.0157 (−0.0175 to
  −0.0138).

## V4 again, for the final model (`scripts/35_leak_rescore.py`)

V4 scored the near-copy genes for the runs that existed on 7 Dec. Step 35 reads the 12 flagged
genes (strict rule) from `results/v4_leak/leak.json` and scores the three LoRA seeds and their
mean from the saved gene reports, with step 22's `pooled()`. No alignment was made again.
Output: `results/v4_leak_lora/`.

| run | donors: all genes | without the 12 | the 12 alone | acceptors: all | without the 12 | the 12 alone |
|---|---:|---:|---:|---:|---:|---:|
| `v2_500m_lora6000` (seed 0) | 0.9625 | 0.9625 | 54/57 | 0.9628 | 0.9627 | 56/57 |
| `v3_500m_lora6000_s1` | 0.9611 | 0.9611 | 53/57 | 0.9647 | 0.9647 | 56/57 |
| `v3_500m_lora6000_s2` | 0.9616 | 0.9616 | 55/57 | 0.9648 | 0.9647 | 56/57 |
| **mean of the 3 seeds** | 0.9617 | 0.9617 | 54/57 | 0.9641 | 0.9641 | 56/57 |

No score moves by more than 0.0001, so the final model's score is not memory of near-copies
either. The "all genes" column equals each run's saved top-k. The intervals in the output use
bootstrap seed 0, as step 27 does; the gene reports of seeds 1 and 2 used their own seed, so an
end of an interval can differ by 0.0001.

## What the DNA model was pre-trained on

NT-v2 was pre-trained on 850 whole genomes (NCBI; no plants, no viruses) by filling in hidden
tokens, with no labels. The published list of these genomes (Hugging Face dataset
`InstaDeepAI/multi_species_genomes`, files `urls.txt` and `original_urls.csv`, read on 1 Jan 2027)
names the human assembly GCF_000001405.40 (GRCh38.p14), the genome of our genes. So the DNA model
has very likely read the letters of our test chromosomes, but never their splice-site labels.
This is in the report's limits (section 12, with its references 4 and 5).

# Learning-curve test: seeds 1 and 2 (prepared on 1 Jan 2027, before any of these runs)

The rule of 23 Dec says: if step A helps, "the three points are run again with seeds 1 and 2
before any bigger training set is built". Step A helped, only just (above). This section and the
12 config files were committed **before any of these runs**.

**The runs.** Each config is its seed-0 config with `seed: 1` or `seed: 2`. Stage 2 starts from
the stage-1 head of the same seed and share (`init_head`). Nothing else differs
(checked with `scripts/check_configs.py`'s reader: the settings differ in the run name, the seed
and, for stage 2, the starting head).

| share of the train genes | stage 1 (frozen + U-Net) | stage 2 (LoRA) |
|---|---|---|
| 100% | `configs/i4_500m_unet6000_s1.yaml`, `_s2.yaml` | `configs/i4_500m_lora6000_s1.yaml`, `_s2.yaml` |
| 50% | `configs/lc50_500m_unet6000_s1.yaml`, `_s2.yaml` | `configs/lc50_500m_lora6000_s1.yaml`, `_s2.yaml` |
| 25% | `configs/lc25_500m_unet6000_s1.yaml`, `_s2.yaml` | `configs/lc25_500m_lora6000_s1.yaml`, `_s2.yaml` |

- **What the seed changes** (step 21): the draw of the train genes for 25% and 50% (`gene_share`
  draws with the run's seed, so seeds 1 and 2 train on other genes than seed 0; inside one seed
  the 25% genes are inside the 50%), the 3,200 chr2 windows of early stopping, the head's
  starting weights, the order of the train windows, dropout and the train sample. The chr2 genes
  that are scored are the same 1,175 for every run.
- **The 100% runs are also seeds 1 and 2 of the I4 recipe**, the final recipe. I4 then has three
  seeds on chr2.
- **The same training code as the seed-0 runs of 25% and 50%.** Since their commit `e2a9ca3`
  only scripts that train nothing were added or changed (33, 34, 35; `--out` in 32). The 100%
  seed 0 (I4, 11 and 12 Dec) ran before step 21 scored a train sample; that scoring does not
  change the training (checked on 22 Dec).
- **Scored on chr2 only** (`hpc/pp_variant.sbatch`: step 21 `--no-test`, step 22 `--split val`).
  No test window and no test gene is scored.
- **The gene shares of seeds 1 and 2 are counted** like seed 0's, with the runs' own draw:
  `scripts/32_gene_shares.py --seed 1` and `--seed 2`, into `results/lc_gene_shares_s1/` and
  `_s2/`. (The script now has a folder for each seed, so it cannot write over seed 0's count.)

**Order.** At most 2 L40S: two lines of jobs, one for each seed, and each line uses one GPU at a
time. In each line the 100% point comes first, then 50%, then 25%. For every share:

stage-1 smoke run → stage 1 → collapse check of that run → stage-2 smoke run → stage 2

- Each job waits for the one before it (`--dependency=afterok`), so a stage 2 starts only if its
  own stage 1 ran and did not collapse (`hpc/stage1_gate.sbatch`, the rule of 11 Dec).
- The next share waits until the stage 2 before it has ended, whatever its end (`afterany`). So a
  share that fails does not stop the shares after it.
- One difference from 23 Dec: the collapse check is made for each run by itself, not for both
  seeds together. A collapse in one seed then does not hold back the other seed's stage 2.
- Until the last job ends, the cluster's code stays as it is (no `sync_to_hpc.sh`).

```bash
# on the cluster, in ~/dna-splicing/02_dna-splicing-pipeline; for S in 1 2 (one line of jobs each)
# and for P in i4 lc50 lc25 (100%, 50%, 25%), each job waiting as written above:
hpc/submit.sh hpc/pp_variant.sbatch configs/${P}_500m_unet6000_s${S}.yaml --smoke
hpc/submit.sh hpc/pp_variant.sbatch configs/${P}_500m_unet6000_s${S}.yaml
hpc/submit.sh hpc/stage1_gate.sbatch ${P}_500m_unet6000_s${S}
hpc/submit.sh hpc/pp_variant.sbatch configs/${P}_500m_lora6000_s${S}.yaml --smoke
hpc/submit.sh hpc/pp_variant.sbatch configs/${P}_500m_lora6000_s${S}.yaml
# the gene shares of the two seeds (CPU, a minute each)
hpc/submit.sh hpc/gene_shares.sbatch --seed 1
hpc/submit.sh hpc/gene_shares.sbatch --seed 2
```

**How the result will be read** (written before the runs). The rule of 23 Dec, unchanged, on the
means of the three seeds: for every chr2 gene the three seeds' hits are averaged (step 24 with
`a+b+c` on both sides), paired over the 1,175 genes.

```bash
M100=i4_500m_lora6000+i4_500m_lora6000_s1+i4_500m_lora6000_s2
M50=lc50_500m_lora6000+lc50_500m_lora6000_s1+lc50_500m_lora6000_s2
M25=lc25_500m_lora6000+lc25_500m_lora6000_s1+lc25_500m_lora6000_s2
python scripts/24_compare_runs.py --split val --base $M50 --runs $M100    # step A
python scripts/24_compare_runs.py --split val --base $M25 --runs $M50     # step B
```

1. **More data still helps** if step A, on the seed means, is at least 0.005 (mean of donors and
   acceptors) with both 95% intervals above 0. Otherwise **no sign that more data helps**; if it
   is clear (both intervals above 0) but under 0.005, we say so in words.
2. **The shape:** B is expected to be at least as large as A. If A is larger than B by more than
   0.005, the curve is not smooth and nothing is concluded.
3. **What a 10 times bigger set could give:** if step A helps, the range from A to 3.3 × A. No
   more is claimed.
4. **A point is a seed mean only when its three seeds are healthy runs.** A stage 1 that
   collapses is run again with the same config under a new run name (rule 5), and the first
   result stays.
5. **Also reported, not judged:** each seed's own steps A and B; the three seeds of each point
   with their mean and SD; stage 1; the train-sample top-k next to the validation top-k.
6. **By-product, reported:** I4 with three seeds against the old recipe's three seeds on chr2
   (`i12_s0_base+i12_s1_base+i12_s2_base`), read by the rule of the improvements round.

**Limits, said in advance.** Three seeds are few: the SD over seeds is shown next to every point.
The interval of a seed mean covers the choice of the chr2 genes; the mean over three seeds takes
out a part of the seed noise, not all of it. For 25% and 50% a seed is also another draw of
genes, so these means are over draws of genes as well. The genes left out are human genes of the
same chromosomes. The test genes stay unscored.

**Submitted on 1 Jan 2027** (cluster time 11:53; code `2133f11`, the commit of the configs and of
this plan). Job numbers:

| share of the train genes | seed | stage-1 smoke run | stage 1 | collapse check | stage-2 smoke run | stage 2 |
|---|---|---|---|---|---|---|
| 100% | 1 | 158998 | 158999 | 159000 | 159001 | 159002 |
| 50% | 1 | 159003 | 159004 | 159005 | 159006 | 159007 |
| 25% | 1 | 159008 | 159009 | 159010 | 159011 | 159012 |
| 100% | 2 | 159013 | 159014 | 159015 | 159016 | 159017 |
| 50% | 2 | 159018 | 159019 | 159020 | 159021 | 159022 |
| 25% | 2 | 159023 | 159024 | 159025 | 159026 | 159027 |

Each line of a seed runs from left to right and from top to bottom: a job waits for the job on
its left, and the first job of a share waits for the stage 2 of the share above it.

State at 11:57:

- **Both stage-1 smoke runs of the 100% point passed** (jobs 158998 and 159013, 1 min 47 s each,
  6.3 GB). The loss stays near 1.10 for both epochs, as in every stage-1 smoke run of this recipe
  (the warm-up keeps the learning rate near 0).
- **Both stage-1 runs of the 100% point are running** (jobs 158999 and 159014, since 11:55, on
  2 L40S). The other 26 jobs wait for the job before them.
- With the times of seed 0 (stage 1: 11.4 h, 9.5 h, 5.8 h; stage 2: 9.2 h, 7.3 h, 5.0 h) each
  line needs about two days, if the two GPUs stay free for us.

**The gene shares of seeds 1 and 2, counted** (jobs 159028 and 159029, under a minute each, no
model; `results/lc_gene_shares_s1/`, `results/lc_gene_shares_s2/`; seed 0 for comparison):

| seed | 25%: genes | windows | share of the windows | 50%: genes | windows | share of the windows |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3,356 | 37,828 | 24.6% | 6,710 | 75,200 | 48.9% |
| 1 | 3,355 | 38,992 | 25.4% | 6,710 | 77,112 | 50.2% |
| 2 | 3,355 | 39,174 | 25.5% | 6,710 | 77,080 | 50.2% |

For both new seeds: genes cut 0, letters shared with left-out windows 0, the 25% inside the 50%:
yes. The shares are of the gene groups, so the number of genes and windows differs a little from
seed to seed.

**When all jobs have ended:** fetch `results/<run>/` and `results/<run>_valgenes/` of the 12 new
runs; read the three points as seed means by the rule above; draw the curve figures
(`scripts/30_training_curves.py`; the new runs have train top-k); update section 11 and "Missing"
of `docs/REPORT.md`. No test gene is scored.

# R1. Ranking on full-precision scores (prepared on 1 Jan 2027; not run)

This section was committed **before any run and before any code for it**. It runs after the
chain of 1 Jan has ended. Until then the cluster's code stays as it is.

**Why.** The review found it (`docs/REVIEW_2027-01.md`, W1). Step 21's `predict` stores the
probabilities as float16, about 3 digits: everything above 0.99976 becomes exactly 1.0. Top-k
(`11_scan_report.top_k`) then ranks equal scores from left to right. So among very sure
letters the place in the gene decides a pick, not the score. Signs that this costs hits:

- `results/v3_500m_lora6000_s2_genes/genes.json`: 12 genes missed acceptors that the model gave
  0.999 or more (0 to 2 genes in the other runs looked at).
- The fine-tuned scan track of November (`results/position_scan.json`): 86 of 254 true sites
  score exactly 1.0, and YTHDF1 has all four donors at 1.0 and 0 hits of 4.
- The learning-curve step A passed its bar by 15 sites of 28,440 (+157 against 142.2).

On the laptop nothing changed: 4 debug genes, NT-v2-50M + LoRA, 30 hits of 32 sites with rounded
and with unrounded scores; no score there reached 1.0. So the size and the direction are not
known. This experiment measures them.

**The change: one thing, the order of the letters.** Nothing is trained. The scan (windows every
3,000 letters, each letter from the window where it is most central), k, the ±2 rule, the
matching, the pooling and the bootstrap stay as they are.

| | old ranking ("rounded", as now) | new ranking ("full") |
|---|---|---|
| our models | softmax in float32, stored as float16, ranked | the log-odds of the class, in float64, from the head's three raw scores z: z_c − log(sum of exp(z_j) over the other two classes) |
| SpliceAI | the five models' probabilities averaged, stored as float16, ranked | the same average in float64, not rounded |
| equal scores | left to right in the gene's direction (a stable sort) | the same rule, and every pick decided by it is counted |

- The log-odds rise exactly as the unrounded probability rises, so the new order is the order of
  the model's own probabilities. They do not stop at 1.0.
- SpliceAI gives probabilities, not raw scores. Its average can be exactly 1 only where all five
  models return 1.0.
- **The tie rule is fixed:** two letters with exactly the same score are ranked left to right,
  as now. For every run and class the number of picks whose place was decided by a tie is
  reported, for both rankings. With the new ranking we expect 0 or close to it.
- **Counted, not changed:** picks that are 3 or 4 letters apart on one true site
  (`docs/REVIEW_2027-01.md`, W16). One change at a time.

**What is measured: chr2 only.** Every run is scanned once and both rankings are scored from
that one scan. So old and new are compared on the same genes and the same model outputs (paired,
step 24).

| runs | old chr2 report that the old ranking must give again |
|---|---|
| the final model, three LoRA seeds: `v2_500m_lora6000`, `v3_500m_lora6000_s1`, `v3_500m_lora6000_s2` | `results/v2_500m_lora6000_valgenes/`, `results/i12_s1_base_valgenes/`, `results/i12_s2_base_valgenes/` |
| the three learning-curve points: `lc25_500m_lora6000`, `lc50_500m_lora6000`, `i4_500m_lora6000`, and their seeds 1 and 2 if those runs ended well | `results/<run>_valgenes/` |
| SpliceAI, on chr2 (step 25 has to learn `--split val`) | none: SpliceAI was never scored on chr2 |

- **First check:** the old ranking of the new scan must give the saved report hit for hit. If
  not, nothing is read.
- **SpliceAI on chr2 is not a comparison with our model:** chr2 is one of SpliceAI's training
  chromosomes. Here it only answers whether the ranking changes SpliceAI's own number.
- **For every run and class:** top-k old, top-k new, the paired difference with its 95%
  interval, the genes with more and with fewer hits, the picks that differ, the picks decided by
  a tie (old, new), and the double picks (W16).

**The headline numbers and the rule** (written before any run). The headline numbers on chr2 are
the pooled top-k, donors and acceptors, of:

1. the final model, mean of its three seeds;
2. the 25% point, 3. the 50% point, 4. the 100% point of the learning curve (the mean of three
   seeds where all three exist, else seed 0);
5. SpliceAI.

That is ten numbers.

- **If any of the ten moves by more than 0.001** between the two rankings (in either direction),
  **the new ranking becomes the metric.** Then the test genes are scored again **once**, for the
  final model (its three seeds) and SpliceAI together, under both rankings. Old and new numbers
  are both reported wherever a test number is given, and the learning-curve test is read under
  both.
- **If none moves by more than 0.001,** the old ranking stays the metric. Nothing is scored on
  the test genes. The report's limit is rewritten with the measured size.
- **Reported either way, not part of the rule:** each seed by itself, steps A and B of the
  learning curve under both rankings, and all the counts above.

**Limits, said in advance.** chr2 only: the size on the test genes can differ. The validation
loss and early stopping are computed from the same rounded numbers (W1); training is not touched
here, so the kept epochs stay. The ensembles and shifted scans of I1 and I2 average rounded
probabilities; they are not measured again here.

**The code it needs** (not written yet). Every default stays as it is, so saved results can be
made again exactly; this is checked on a smoke run with `scripts/compare_results.py`.

- Step 21, `predict`: can also return the raw scores.
- Step 22: `--rank both` scores one scan under both rankings and writes a new folder,
  `results/<run>_valgenes_rank/`; each gene row also gets the hits and picks of the new ranking
  and the counts. No saved folder is written over.
- Step 24: compares the old and the new hits of one folder.
- Step 25: `--split val`, and the same two rankings.

**When and how.** After the chain of 1 Jan has ended and its results are fetched. A smoke run
first (10 genes) for step 22 and for step 25. At most 2 L40S. These are scans only: about 25
minutes for each of our runs (one of the 12 scans of I2 took about 22), less for SpliceAI.
