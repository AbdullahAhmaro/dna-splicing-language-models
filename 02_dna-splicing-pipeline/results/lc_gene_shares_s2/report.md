# Gene shares of the learning-curve test, counted on the train data

_Made by `python scripts/32_gene_shares.py --seed 2` on 2027-01-01 09:54 UTC; every number is in `results/lc_gene_shares_s2/shares.json`. No model ran._

A share is a seeded draw (seed 2) of whole train genes of `per_position_tiled6000_80_20`, each with all its windows, made by step 21's `gene_share` (`--train-gene-fraction`). Genes that share a window or letters are one group and are drawn together.

| share of the train genes | genes | gene groups | windows | share of the windows | letters | donor labels | acceptor labels | share "none" | one pass over it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 3,355 | 2,834 | 39,174 | 25.5% | 235,044,000 | 33,736 | 33,701 | 99.839% | 1.32 epochs |
| 50% | 6,710 | 5,618 | 77,080 | 50.2% | 462,480,000 | 67,152 | 67,074 | 99.835% | 2.59 epochs |
| 100% (I4) | 13,419 | 11,269 | 153,657 | 100.0% | 921,942,000 | 133,465 | 133,322 | 99.836% | 5.17 epochs |

An epoch is 29,713 windows in every run.

Groups by the number of genes in them (all train genes): 9,796 with 1, 1,086 with 2, 249 with 3, 79 with 4, 26 with 5, 16 with 6, 4 with 7, 7 with 8, 2 with 9, 1 with 11, 1 with 12, 1 with 15, 1 with 22.

## Checks

- share 25%: genes cut (some windows in, some out): 0; letters of a kept window that are also in a left-out window: 0.
- share 50%: genes cut (some windows in, some out): 0; letters of a kept window that are also in a left-out window: 0.
- every smaller share is inside every larger one (genes and windows): yes.
