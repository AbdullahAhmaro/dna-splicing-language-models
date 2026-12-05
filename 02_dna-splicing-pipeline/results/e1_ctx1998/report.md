# Per-position model, run `e1_ctx1998`

_Made by `scripts/21_per_position.py` on 2026-12-05T00:04 UTC; every number is in `runs.json`. The plain-words summary is `summary.md`._

NT-v2-50M frozen (no_grad in every step, weights unchanged); head: per token: Linear(512,256) -> ReLU -> Dropout(0.2) -> Linear(256,18); reshape (333,18) -> (1998,3); standardised input (mean/SD over the tokens of 308 train windows) (135,954 weights). Recipe: Adam lr 1e-3, batch 38 windows of 1,998 letters, cross-entropy per base (ignore -100), 89,229 windows per epoch, early stopping on val loss (patience 20, min delta 0.0, at most 100 epochs), best weights kept. Class weights (none, acceptor, donor): [1.0, 1.0, 1.0].

Window: 1,998 letters. Train and validation data: `per_position_tiled6000_80_20` (6,000-letter windows, each cut into 3 pieces); test windows: `per_position_80_20`.

| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |
|---|---|---:|---:|---:|---:|
| train | chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY | 460,971 | 133,335 | 133,163 | 1,244,805 |
| val | chr2 | 9,600 | 2,682 | 2,702 | 23,685 |
| test | chr1, chr3, chr20, chr21 | 81,341 | 75,459 | 75,666 | 207,373 |

Kept epoch 39 of 59 (validation loss 0.00077); training took 15280.7 s.

## Test windows

Each 600-letter test window was read inside 1,998 letters of genome (699 more on each side) and scored on its middle 600 letters. 81,341 of 81,345 windows kept (4 would run past a chromosome end or take in a letter other than A/C/G/T). The 600-letter run on the same windows: top-k donor 0.6992, acceptor 0.6032; PR-AUC {'acceptor': 0.6404, 'donor': 0.7574}.

| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |
|---|---:|---:|---:|---:|---:|---:|
| donor | 75,459 | 0.7444 | 0.8191 | 9,318 | 0.8822 | 0.8825 |
| acceptor | 75,666 | 0.6815 | 0.7438 | 9,167 | 0.8226 | 0.8233 |

Plain argmax over non-ignored test bases: site recall {'acceptor': 0.4143, 'donor': 0.492}; 76,386 bases called a site; predicts none everywhere: no.

Top-k per test chromosome: chr1 donor 0.743, acceptor 0.68 (n=42,659), chr3 donor 0.7431, acceptor 0.6802 (n=24,690), chr20 donor 0.7525, acceptor 0.6921 (n=9,989), chr21 donor 0.7519, acceptor 0.6772 (n=4,003).

## Whole genes, against today's sliding classifier

Same genes and scoring as `results/position_scan_summary.md` (top-k, 2-base tolerance). Sliding = `NT-v2-50M · centre ++ previous token · 600-nt windows`.

| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |
|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| MMP9 | chr20 | + | 12 | 9 | 2 | 12 | 9 | 4 | 9 |
| SOD1 | chr21 | + | 4 | 2 | 1 | 4 | 3 | 0 | 11 |
| PCNA | chr20 | - | 5 | 4 | 3 | 5 | 2 | 2 | 14 |
| HMGN1 | chr21 | - | 5 | 4 | 3 | 5 | 4 | 2 | 9 |
| BPIFA1 | chr20 | + | 8 | 5 | 5 | 8 | 4 | 2 | 9 |
| CPXM1 | chr20 | - | 13 | 7 | 4 | 13 | 6 | 2 | 8 |
| WFDC2 | chr20 | + | 3 | 2 | 1 | 3 | 1 | 0 | 14 |
| CFAP410 | chr21 | - | 6 | 4 | 2 | 6 | 4 | 1 | 12 |
| ERGIC3 | chr20 | + | 12 | 8 | 7 | 12 | 9 | 1 | 17 |
| YTHDF1 | chr20 | - | 4 | 3 | 2 | 4 | 1 | 1 | 22 |
| MTG2 | chr20 | + | 6 | 4 | 1 | 6 | 3 | 1 | 22 |
| TMPRSS3 | chr21 | - | 12 | 7 | 5 | 12 | 6 | 1 | 26 |
| CDC25B | chr20 | + | 15 | 11 | 3 | 15 | 9 | 4 | 21 |
| ZNF512B | chr20 | - | 16 | 13 | 8 | 16 | 11 | 2 | 15 |
| OGFR | chr20 | + | 6 | 5 | 3 | 6 | 4 | 1 | 11 |
| **all** | | | 127 | **88** | 50 | 127 | **76** | 24 | 220 |

Top-k: donors 0.6929 (sliding 0.3937), acceptors 0.5984 (sliding 0.189). Forward passes of the big model: 220 (sliding 177,928).

## Figures

![Loss curve](figures/loss_curve.png)

![One test window](figures/example_window.png)

The example's 600 letters and labels: `example_window.txt`.
