# The dataset in numbers

Train, validation and test of the per-position model: how many genes, windows, letters and splice
sites. Dataset: `per_position_tiled6000_80_20` (MANE Select genes of GRCh38, cut into 6,000-letter
windows). How it is built and labelled: `results/genome_dataset_per_position_tiled6000_80_20.md`.

**Where the numbers come from (22 Dec 2026).** Every number below was counted from the data by the
pipeline, not estimated. They are read from files in git that the pipeline wrote when it built
and scored the data; the source of each row is in the last table. One command counts everything
again from the data files and the genome, and fills the one cell that is still empty:

```bash
python scripts/31_dataset_sizes.py              # on the cluster: hpc/submit.sh hpc/dataset_sizes.sbatch
```

It writes `results/dataset_sizes/report.md` (these two tables) and `sizes.json`, and checks its
counts against the files below. **It has not run yet:** the data is only on the cluster, and the
cluster could not be reached on 22 Dec (VPN off). When it has run, this page takes its numbers.

## Table 1: the genes cut into back-to-back 6,000-letter windows

This is what the model trains on. Every letter of every gene is in exactly one window.

| split | chromosomes | genes | 6,000-letter windows | letters | donor sites | acceptor sites | ignored letters | "none" letters | share "none" |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | chr4-19, 22, X, Y | 13,419 | 153,657 | 921,942,000 | 133,465 | 133,322 | 1,246,237 | 920,428,976 | 99.836% |
| validation, all windows | chr2 | 1,178 | 17,242 | 103,452,000 | 14,337 | 14,311 | 120,104 | 103,303,248 | 99.856% |
| validation, the windows of early stopping (seed 0) | chr2 | not counted yet | 3,200 | 19,200,000 | 2,689 | 2,707 | 23,710 | 19,170,894 | 99.848% |
| test | chr1, 3, 20, 21 | see table 2 | not counted yet | | | | | | |

- donors + acceptors + ignored + none = letters, in every row.
- **Ignored** letters are splice sites of other GENCODE transcripts (or of the other strand) and
  the letters within 2 of them. They are left out of the loss and of the scores (label −100).
- **Splice sites are rare:** about 1 letter in 3,456 is a site in train (1 donor per 6,908 letters).
  85,207 of the 153,657 train windows (55.5%) have no site at all.
- **The test row is empty on purpose.** The dataset has no test windows: the test genes are never
  cut and saved, step 22 reads each test gene whole (table 2). Script 31 cuts the test chromosomes
  with the dataset's own code, counts the windows and saves nothing.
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

## The command and source of each row

| row | counted by | when | file in git |
|---|---|---|---|
| table 1, train and validation (all windows) | `python scripts/16_genome_dataset.py --per-position --tile 6000 --name per_position_tiled6000_80_20`: after writing `train.parquet` and `val.parquet` it reads them again and counts | 4 Dec 2026 | `results/genome_dataset_per_position_tiled6000_80_20.json`, `splits` |
| table 1, validation windows of early stopping | `python scripts/21_per_position.py --config configs/v2_500m_lora6000.yaml`: it counts the labels of the windows it loads | 8 Dec 2026 | `results/v2_500m_lora6000/runs.json`, `counts.val` (the same in all 11 runs with seed 0; `counts.train` equals the row above in all 17 runs) |
| table 2, validation genes | `python scripts/22_per_position_genes.py --config configs/i4_500m_lora6000.yaml --split val` | 12 Dec 2026 | `results/i4_500m_lora6000_valgenes/genes.json` |
| table 2, test genes | `python scripts/22_per_position_genes.py --config configs/v2_500m_lora6000.yaml` | 8 Dec 2026 | `results/v2_500m_lora6000_genes/genes.json` |

"Letters read" is not in the gene reports. It is worked out from each gene's scored letters with
step 22's flank rule (`rec_of`); the same rule gives each gene's number of scan windows, and that
matches the reports for all 4,721 genes.
