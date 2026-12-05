# Per-position model, run `e3_full6000`

_Made by `scripts/21_per_position.py` on 2026-12-05T09:04 UTC; every number is in `runs.json`. The plain-words summary is `summary.md`._

NT-v2-50M fine-tuned: full, 55,904,972 weights train, AdamW lr 2e-05, weight decay 0.01, gradient norm clipped to 1.0; head: per token Linear(512,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); reshape (1000,18) -> (6000,3); standardised input (mean/SD over the tokens of 102 train windows) (1,367,058 weights). Recipe: Adam lr 1e-3, batch 13 windows of 6,000 letters, cross-entropy per base (ignore -100), 29,713 windows per epoch, early stopping on val loss (patience 5, min delta 0.0, at most 20 epochs), best weights kept. Class weights (none, acceptor, donor): [1.0, 1.0, 1.0].

Window: 6,000 letters. Train and validation data: `per_position_tiled6000_80_20`; test windows: `per_position_80_20`.

| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |
|---|---|---:|---:|---:|---:|
| train | chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY | 153,657 | 133,465 | 133,322 | 1,246,237 |
| val | chr2 | 3,200 | 2,689 | 2,707 | 23,710 |
| test | chr1, chr3, chr20, chr21 | 81,334 | 75,453 | 75,660 | 207,333 |

Kept epoch 11 of 16 (validation loss 0.00018); training took 13033.8 s.

## Test windows

Each 600-letter test window was read inside 6,000 letters of genome (2,700 more on each side) and scored on its middle 600 letters. 81,334 of 81,345 windows kept (11 would run past a chromosome end or take in a letter other than A/C/G/T). The 600-letter run on the same windows: top-k donor 0.6992, acceptor 0.6031; PR-AUC {'acceptor': 0.6404, 'donor': 0.7574}.

| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |
|---|---:|---:|---:|---:|---:|---:|
| donor | 75,453 | 0.9545 | 0.9865 | 9,317 | 0.9748 | 0.9754 |
| acceptor | 75,660 | 0.9523 | 0.9839 | 9,166 | 0.9791 | 0.9799 |

Plain argmax over non-ignored test bases: site recall {'acceptor': 0.9215, 'donor': 0.9299}; 143,354 bases called a site; predicts none everywhere: no.

Top-k per test chromosome: chr1 donor 0.9541, acceptor 0.9519 (n=42,654), chr3 donor 0.9554, acceptor 0.9523 (n=24,690), chr20 donor 0.9545, acceptor 0.9519 (n=9,989), chr21 donor 0.9564, acceptor 0.9546 (n=4,001).

## Whole genes, against today's sliding classifier

Same genes and scoring as `results/position_scan_summary.md` (top-k, 2-base tolerance). Sliding = `NT-v2-50M · centre ++ previous token · 600-nt windows`.

| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |
|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| MMP9 | chr20 | + | 12 | 12 | 2 | 12 | 12 | 4 | 3 |
| SOD1 | chr21 | + | 4 | 4 | 1 | 4 | 4 | 0 | 3 |
| PCNA | chr20 | - | 5 | 5 | 3 | 5 | 5 | 2 | 4 |
| HMGN1 | chr21 | - | 5 | 4 | 3 | 5 | 4 | 2 | 3 |
| BPIFA1 | chr20 | + | 8 | 7 | 5 | 8 | 7 | 2 | 3 |
| CPXM1 | chr20 | - | 13 | 12 | 4 | 13 | 12 | 2 | 2 |
| WFDC2 | chr20 | + | 3 | 3 | 1 | 3 | 3 | 0 | 4 |
| CFAP410 | chr21 | - | 6 | 5 | 2 | 6 | 6 | 1 | 4 |
| ERGIC3 | chr20 | + | 12 | 11 | 7 | 12 | 12 | 1 | 5 |
| YTHDF1 | chr20 | - | 4 | 4 | 2 | 4 | 4 | 1 | 7 |
| MTG2 | chr20 | + | 6 | 4 | 1 | 6 | 4 | 1 | 7 |
| TMPRSS3 | chr21 | - | 12 | 11 | 5 | 12 | 9 | 1 | 8 |
| CDC25B | chr20 | + | 15 | 14 | 3 | 15 | 14 | 4 | 7 |
| ZNF512B | chr20 | - | 16 | 16 | 8 | 16 | 15 | 2 | 5 |
| OGFR | chr20 | + | 6 | 6 | 3 | 6 | 6 | 1 | 3 |
| **all** | | | 127 | **118** | 50 | 127 | **117** | 24 | 68 |

Top-k: donors 0.9291 (sliding 0.3937), acceptors 0.9213 (sliding 0.189). Forward passes of the big model: 68 (sliding 177,928).

## Figures

![Loss curve](figures/loss_curve.png)

![One test window](figures/example_window.png)

The example's 600 letters and labels: `example_window.txt`.
