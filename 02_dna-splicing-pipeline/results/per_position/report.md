# Per-position model, run `per_position`

_Made by `scripts/21_per_position.py` on 2026-12-04T01:42 UTC; every number is in `runs.json`. The plain-words summary is `summary.md`._

NT-v2-50M frozen (no_grad in every step, weights unchanged); head: per token: Linear(512,256) -> ReLU -> Dropout(0.2) -> Linear(256,18); reshape (100,18) -> (600,3); standardised input (mean/SD of 1,024 train windows) (135,954 weights). Recipe: Adam lr 1e-3, batch 128 windows, cross-entropy per base (ignore -100), early stopping on val loss (patience 20, at most 100 epochs), best weights kept. Class weights (none, acceptor, donor): [1.0, 1.0, 1.0].

| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |
|---|---|---:|---:|---:|---:|
| train | chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY | 297,132 | 281,701 | 283,308 | 813,794 |
| val | chr2 | 31,996 | 29,288 | 29,459 | 72,124 |
| test | chr1, chr3, chr20, chr21 | 81,345 | 75,463 | 75,670 | 207,378 |

Kept epoch 10 of 30 (validation loss 0.00551); training took 6017.4 s.

## Test windows

| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |
|---|---:|---:|---:|---:|---:|---:|
| donor | 75,463 | 0.6992 | 0.7574 | 9,318 | 0.7879 | 0.7879 |
| acceptor | 75,670 | 0.6031 | 0.6404 | 9,168 | 0.662 | 0.6622 |

Plain argmax over non-ignored test bases: site recall {'acceptor': 0.4346, 'donor': 0.5762}; 99,115 bases called a site; predicts none everywhere: no.

Top-k per test chromosome: chr1 donor 0.7011, acceptor 0.6049 (n=42,663), chr3 donor 0.6981, acceptor 0.6036 (n=24,690), chr20 donor 0.693, acceptor 0.599 (n=9,989), chr21 donor 0.7049, acceptor 0.59 (n=4,003).

## Whole genes, against today's sliding classifier

Same genes and scoring as `results/position_scan_summary.md` (top-k, 2-base tolerance). Sliding = `NT-v2-50M · centre ++ previous token · 600-nt windows`.

| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |
|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| MMP9 | chr20 | + | 12 | 6 | 2 | 12 | 8 | 4 | 32 |
| SOD1 | chr21 | + | 4 | 2 | 1 | 4 | 2 | 0 | 37 |
| PCNA | chr20 | - | 5 | 5 | 3 | 5 | 2 | 2 | 48 |
| HMGN1 | chr21 | - | 5 | 3 | 3 | 5 | 3 | 2 | 31 |
| BPIFA1 | chr20 | + | 8 | 5 | 5 | 8 | 3 | 2 | 31 |
| CPXM1 | chr20 | - | 13 | 8 | 4 | 13 | 9 | 2 | 29 |
| WFDC2 | chr20 | + | 3 | 2 | 1 | 3 | 3 | 0 | 47 |
| CFAP410 | chr21 | - | 6 | 5 | 2 | 6 | 3 | 1 | 41 |
| ERGIC3 | chr20 | + | 12 | 9 | 7 | 12 | 6 | 1 | 58 |
| YTHDF1 | chr20 | - | 4 | 2 | 2 | 4 | 2 | 1 | 75 |
| MTG2 | chr20 | + | 6 | 3 | 1 | 6 | 1 | 1 | 75 |
| TMPRSS3 | chr21 | - | 12 | 7 | 5 | 12 | 4 | 1 | 87 |
| CDC25B | chr20 | + | 15 | 8 | 3 | 15 | 9 | 4 | 73 |
| ZNF512B | chr20 | - | 16 | 6 | 8 | 16 | 8 | 2 | 50 |
| OGFR | chr20 | + | 6 | 5 | 3 | 6 | 3 | 1 | 39 |
| **all** | | | 127 | **76** | 50 | 127 | **66** | 24 | 753 |

Top-k: donors 0.5984 (sliding 0.3937), acceptors 0.5197 (sliding 0.189). Forward passes of the big model: 753 (sliding 177,928).

## Figures

![Loss curve](figures/loss_curve.png)

![One test window](figures/example_window.png)

The example's 600 letters and labels: `example_window.txt`.
