# Per-position model, run `e4_2b5_unet5994`

_Made by `scripts/21_per_position.py` on 2026-12-06T04:21 UTC; every number is in `runs.json`. The plain-words summary is `summary.md`._

NT-2.5B frozen (no_grad in every step, weights unchanged); head: per token Linear(2560,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); reshape (999,18) -> (5994,3); standardised input (mean/SD over the tokens of 103 train windows) (1,498,130 weights). Recipe: Adam lr 1e-3, batch 13 windows of 5,994 letters, cross-entropy per base (ignore -100), 29,743 windows per epoch, early stopping on val loss (patience 5, min delta 0.0, at most 20 epochs), best weights kept. Class weights (none, acceptor, donor): [1.0, 1.0, 1.0].

Window: 5,994 letters. Train and validation data: `per_position_tiled6000_80_20`; test windows: `per_position_80_20`.

| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |
|---|---|---:|---:|---:|---:|
| train | chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY | 153,657 | 133,335 | 133,163 | 1,244,805 |
| val | chr2 | 3,200 | 2,682 | 2,702 | 23,685 |
| test | chr1, chr3, chr20, chr21 | 81,334 | 75,453 | 75,660 | 207,333 |

Kept epoch 12 of 17 (validation loss 0.00015); training took 39820.9 s.

## Test windows

Each 600-letter test window was read inside 5,994 letters of genome (2,697 more on each side) and scored on its middle 600 letters. 81,334 of 81,345 windows kept (11 would run past a chromosome end or take in a letter other than A/C/G/T). The 600-letter run on the same windows: top-k donor 0.6992, acceptor 0.6031; PR-AUC {'acceptor': 0.6404, 'donor': 0.7574}.

| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |
|---|---:|---:|---:|---:|---:|---:|
| donor | 75,453 | 0.9594 | 0.9853 | 9,317 | 0.974 | 0.9759 |
| acceptor | 75,660 | 0.9528 | 0.9793 | 9,166 | 0.9696 | 0.9723 |

Plain argmax over non-ignored test bases: site recall {'acceptor': 0.9171, 'donor': 0.9239}; 141,018 bases called a site; predicts none everywhere: no.

Top-k per test chromosome: chr1 donor 0.9589, acceptor 0.9522 (n=42,654), chr3 donor 0.9601, acceptor 0.9535 (n=24,690), chr20 donor 0.9604, acceptor 0.9558 (n=9,989), chr21 donor 0.9596, acceptor 0.9505 (n=4,001).

## Whole genes, against today's sliding classifier

Same genes and scoring as `results/position_scan_summary.md` (top-k, 2-base tolerance). Sliding = `NT-v2-50M · centre ++ previous token · 600-nt windows`.

| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |
|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| MMP9 | chr20 | + | 12 | 12 | 2 | 12 | 12 | 4 | 3 |
| SOD1 | chr21 | + | 4 | 4 | 1 | 4 | 4 | 0 | 3 |
| PCNA | chr20 | - | 5 | 5 | 3 | 5 | 5 | 2 | 4 |
| HMGN1 | chr21 | - | 5 | 4 | 3 | 5 | 4 | 2 | 3 |
| BPIFA1 | chr20 | + | 8 | 7 | 5 | 8 | 7 | 2 | 3 |
| CPXM1 | chr20 | - | 13 | 13 | 4 | 13 | 13 | 2 | 2 |
| WFDC2 | chr20 | + | 3 | 3 | 1 | 3 | 3 | 0 | 4 |
| CFAP410 | chr21 | - | 6 | 6 | 2 | 6 | 6 | 1 | 4 |
| ERGIC3 | chr20 | + | 12 | 12 | 7 | 12 | 12 | 1 | 5 |
| YTHDF1 | chr20 | - | 4 | 4 | 2 | 4 | 3 | 1 | 7 |
| MTG2 | chr20 | + | 6 | 5 | 1 | 6 | 5 | 1 | 7 |
| TMPRSS3 | chr21 | - | 12 | 11 | 5 | 12 | 10 | 1 | 8 |
| CDC25B | chr20 | + | 15 | 15 | 3 | 15 | 15 | 4 | 7 |
| ZNF512B | chr20 | - | 16 | 15 | 8 | 16 | 16 | 2 | 5 |
| OGFR | chr20 | + | 6 | 6 | 3 | 6 | 6 | 1 | 3 |
| **all** | | | 127 | **122** | 50 | 127 | **121** | 24 | 68 |

Top-k: donors 0.9606 (sliding 0.3937), acceptors 0.9528 (sliding 0.189). Forward passes of the big model: 68 (sliding 177,928).

## Figures

![Loss curve](figures/loss_curve.png)

![One test window](figures/example_window.png)

The example's 600 letters and labels: `example_window.txt`.
