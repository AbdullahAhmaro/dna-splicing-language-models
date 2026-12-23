# The dataset in numbers

## For the advisor: genes and windows

- **A gene** is one MANE transcript with at least one intron, read from its first to its last
  letter. Train has **13,419 genes** (14,597 with validation). This is the "about 14,000".
- **A window** is a piece of 6,000 letters cut from a gene, and one training example. The 13,419
  train genes are cut into **153,657 windows**, about 11 per gene: a gene with its flank is about
  69,000 letters long on average.
- **The model trains on windows and is scored on genes:** it learns from the 153,657 train
  windows, and its top-k is counted over the 1,175 validation genes and the 3,546 test genes.

Train, validation and test of the per-position model: how many genes, windows, letters and splice
sites. Dataset: `per_position_tiled6000_80_20` (MANE Select genes of GRCh38, cut into 6,000-letter
windows). How it is built and labelled: `results/genome_dataset_per_position_tiled6000_80_20.md`.

**Every number here was counted from the data, none is estimated.** One command reads the data
files and the genome and counts:

```bash
python scripts/31_dataset_sizes.py              # on the cluster: hpc/submit.sh hpc/dataset_sizes.sbatch
```

It ran on the cluster on 22 Dec 2026 (job 132037, code `5a8469f`, 66 seconds, no model). Its
output is `results/dataset_sizes/report.md` (these tables) and `sizes.json` (every number).

## Table 1: the genes cut into back-to-back 6,000-letter windows

This is what the model trains on. Each gene is cut into windows that follow one another.

| split | chromosomes | genes | 6,000-letter windows | letters | donor sites | acceptor sites | ignored letters | "none" letters | share "none" |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | chr4-19, 22, X, Y | 13,419 | 153,657 | 921,942,000 | 133,465 | 133,322 | 1,246,237 | 920,428,976 | 99.836% |
| validation, all windows | chr2 | 1,178 | 17,242 | 103,452,000 | 14,337 | 14,311 | 120,104 | 103,303,248 | 99.856% |
| validation, the windows of early stopping (seed 0) | chr2 | 874 | 3,200 | 19,200,000 | 2,689 | 2,707 | 23,710 | 19,170,894 | 99.848% |
| test, cut the same way (counted, not saved) | chr1, 3, 20, 21 | 3,553 | 41,417 | 248,502,000 | 36,418 | 36,370 | 327,862 | 248,101,350 | 99.839% |

- donors + acceptors + ignored + none = letters, in every row.
- **Ignored** letters are splice sites of other GENCODE transcripts (or of the other strand) and
  the letters within 2 of them. They are left out of the loss and of the scores (label −100).
- **Splice sites are rare:** about 1 letter in 3,456 is a site in train (1 donor per 6,908 letters).
  85,207 of the 153,657 train windows (55.5%) have no site at all.
- **The split by windows:** train 72.4%, validation 8.1%, test 19.5% of the 212,316 windows.
- **Some letters are in two windows.** The windows of a gene start a little before it and end a
  little after it. When two genes of one strand lie close, their windows overlap. In train
  4,958,888 letters (0.54%) are in two windows, in validation 434,906 (0.42%), in test 1,308,927
  (0.53%). So a few sites have two labelled letters. Counted as different places in the genome:

  | split | donor labels | different donor places | acceptor labels | different acceptor places |
  |---|---:|---:|---:|---:|
  | train | 133,465 | 132,234 | 133,322 | 132,208 |
  | validation, all windows | 14,337 | 14,226 | 14,311 | 14,218 |
  | validation, early stopping | 2,689 | 2,682 | 2,707 | 2,699 |
  | test, cut the same way | 36,418 | 36,148 | 36,370 | 36,156 |

  This is inside one split, so it is no leak. It does not touch the reported top-k: step 22 reads
  each gene by itself (table 2). The dataset's own report says "every base of every gene is in
  one window" (`results/genome_dataset_per_position_tiled6000_80_20.md`); that is true for 99.5%
  of the letters.
- **The dataset has no test windows.** The test genes are never cut and saved: step 22 reads each
  test gene whole (table 2). For the test row, script 31 cuts the test chromosomes with the
  dataset's own code, counts the windows and saves nothing. No model runs, nothing is scored.
- **Validation is used in three sizes.** The dataset holds 17,242 chr2 windows. Step 21 takes
  3,200 of them (a seeded draw: `val_bases: 19197600` in the configs) for the validation loss of
  every epoch; seeds 1 and 2 draw other windows. The validation genes of table 2 are all of chr2.
- **One "epoch" is not one pass over the train windows.** A run trains on 29,713 windows per
  epoch (`epoch_bases: 178279200`), which is 19.3% of the 153,657. One full pass = 5.2 epochs.

## Table 2: the genes as step 22 scores them

This is what the reported top-k is measured on. Each gene is read whole: its transcript plus
flank, in 6,000-letter windows that start every 3,000 letters. Only the transcript is scored.

| split | chromosomes | genes with an intron | genes scored | skipped | scan windows (6,000 letters) | letters read | letters scored | donor sites | acceptor sites | share "none" of the scored letters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation genes | chr2 | 1,178 | 1,175 | 3 | 31,690 | 96,789,822 | 94,343,484 | 14,220 | 14,220 | 99.970% |
| test genes | chr1, 3, 20, 21 | 3,553 | 3,546 | 7 | 73,949 | 227,130,535 | 219,627,139 | 36,103 | 36,103 | 99.967% |

- **Skipped** genes have a letter other than A/C/G/T in their sequence (validation: SH3RF3, INPP5D,
  TWIST2; test: TTC34, CAPN8, LYPD8, PLCL2, FHIT, DLGAP4, PRDM15).
- **Scan windows overlap by half**, so each letter is read twice and taken from the window where
  it is nearer the middle. That is why 73,949 windows cover 227 million letters, not 444 million.
- **Letters read** = transcript plus 1,000 letters of flank on each side (more for a gene shorter
  than one window). A gene has as many donors as acceptors: one of each per intron.
- Here nothing is ignored: other transcripts' sites count as "none", as in the reported top-k.
- **Why table 1 has more test donors than table 2** (36,418 against 36,103): 270 of the 36,418
  labels are a site that is in two windows (36,148 different places), and the other 45 are sites
  of the 7 skipped genes, which table 1 still counts.

## The checks script 31 made

All four came out "the same" (`results/dataset_sizes/sizes.json`, `checks`):

| check | against |
|---|---|
| chr2 cut again by the dataset's own code gives every number of the validation row | `val.parquet` on the cluster |
| train and early-stopping rows | the windows step 21 counted when it loaded them: `results/v2_500m_lora6000/runs.json`, `counts` |
| table 2, validation genes | `results/i4_500m_lora6000_valgenes/genes.json` (step 22, 12 Dec 2026) |
| table 2, test genes | `results/v2_500m_lora6000_genes/genes.json` (step 22, 8 Dec 2026) |

The train and validation rows also equal the counts step 16 wrote when it built the dataset on
4 Dec 2026 (`results/genome_dataset_per_position_tiled6000_80_20.json`, `splits`).
