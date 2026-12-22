# Dataset sizes of `per_position_tiled6000_80_20`, counted from the data

_Made by `python scripts/31_dataset_sizes.py` on 2026-12-22 16:52 UTC; every number is in `results/dataset_sizes/sizes.json`. No model ran._

## Table 1: the genes cut into back-to-back 6,000-letter windows

| split | genes | 6,000-letter windows | letters | donor sites | acceptor sites | ignored letters | "none" letters | share "none" |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 13,419 | 153,657 | 921,942,000 | 133,465 | 133,322 | 1,246,237 | 920,428,976 | 99.836% |
| validation (chr2), all windows | 1,178 | 17,242 | 103,452,000 | 14,337 | 14,311 | 120,104 | 103,303,248 | 99.856% |
| validation (chr2), the windows of early stopping | 874 | 3,200 | 19,200,000 | 2,689 | 2,707 | 23,710 | 19,170,894 | 99.848% |
| test (chr1, chr3, chr20, chr21), cut the same way, not saved | 3,553 | 41,417 | 248,502,000 | 36,418 | 36,370 | 327,862 | 248,101,350 | 99.839% |

donors + acceptors + ignored + none = letters. Ignored = a splice site of another GENCODE transcript (or of the other strand) and the letters within 2 of it: they are left out of the loss and of the scores.

The windows of two neighbouring genes of one strand can overlap, so some letters and sites are in two windows:

| split | letters in two windows | share of the letters | donor sites as different places in the genome | acceptor sites as different places |
|---|---:|---:|---:|---:|
| train | 4,958,888 | 0.54% | 132,234 | 132,208 |
| validation (chr2), all windows | 434,906 | 0.42% | 14,226 | 14,218 |
| validation (chr2), the windows of early stopping | 10,636 | 0.06% | 2,682 | 2,699 |
| test (chr1, chr3, chr20, chr21), cut the same way, not saved | 1,308,927 | 0.53% | 36,148 | 36,156 |

## Table 2: the genes as step 22 scores them

| split | genes with an intron | genes scored | skipped (a letter other than A/C/G/T) | scan windows (6,000 letters, one every 3,000) | letters read | letters scored | donor sites | acceptor sites | share "none" of the scored letters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation (chr2) | 1,178 | 1,175 | 3 | 31,690 | 96,789,822 | 94,343,484 | 14,220 | 14,220 | 99.970% |
| test (chr1, chr3, chr20, chr21) | 3,553 | 3,546 | 7 | 73,949 | 227,130,535 | 219,627,139 | 36,103 | 36,103 | 99.967% |

Letters read = transcript plus flank (1,000 on each side, more for a gene shorter than one window). Letters scored = the transcript. Each letter is read in two scan windows and taken from the one where it is nearer the middle.

## Checks

- chr2 cut again by the dataset's code against `val.parquet` (every number of table 1): the same.
- table 2, validation genes, against the gene report: the same (`results/i4_500m_lora6000_valgenes/genes.json`).
- table 2, test genes, against the gene report: the same (`results/v2_500m_lora6000_genes/genes.json`).
- table 1, train and early-stopping rows, against `counts` in `results/v2_500m_lora6000/runs.json`: the same.
