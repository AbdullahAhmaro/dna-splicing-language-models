# Per-position model, run `v3_500m_lora6000_s2`

_Made by `scripts/21_per_position.py` on 2026-12-09T00:58 UTC; every number is in `runs.json`. The plain-words summary is `summary.md`._

NT-v2-500M fine-tuned: lora (LoRA rank 8, alpha 16, on 174 Linear layers), 5,226,496 weights train, AdamW lr 0.0002, weight decay 0.01, gradient norm clipped to 1.0; head: per token Linear(1024,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); reshape (1000,18) -> (6000,3); standardised input (mean/SD over the tokens of 102 train windows) (1,399,826 weights). Recipe: Adam lr 1e-3, batch 13 windows of 6,000 letters, cross-entropy per base (ignore -100), 29,713 windows per epoch, early stopping on val loss (patience 4, min delta 0.0, at most 12 epochs), best weights kept. Class weights (none, acceptor, donor): [1.0, 1.0, 1.0].

Window: 6,000 letters. Train and validation data: `per_position_tiled6000_80_20`; test windows: `per_position_80_20`.

| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |
|---|---|---:|---:|---:|---:|
| train | chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY | 153,657 | 133,465 | 133,322 | 1,246,237 |
| val | chr2 | 3,200 | 2,669 | 2,674 | 22,561 |
| test | chr1, chr3, chr20, chr21 | 81,334 | 75,453 | 75,660 | 207,333 |

Kept epoch 8 of 12 (validation loss 0.00008); training took 31683.8 s.

## Test windows

Each 600-letter test window was read inside 6,000 letters of genome (2,700 more on each side) and scored on its middle 600 letters. 81,334 of 81,345 windows kept (11 would run past a chromosome end or take in a letter other than A/C/G/T). The 600-letter run on the same windows: top-k donor 0.6992, acceptor 0.6031; PR-AUC {'acceptor': 0.6404, 'donor': 0.7574}.

| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |
|---|---:|---:|---:|---:|---:|---:|
| donor | 75,453 | 0.9819 | 0.9949 | 9,317 | 0.9872 | 0.9883 |
| acceptor | 75,660 | 0.9793 | 0.9925 | 9,166 | 0.9875 | 0.9878 |

Plain argmax over non-ignored test bases: site recall {'acceptor': 0.9617, 'donor': 0.9689}; 146,836 bases called a site; predicts none everywhere: no.

Top-k per test chromosome: chr1 donor 0.9819, acceptor 0.9794 (n=42,654), chr3 donor 0.9819, acceptor 0.9798 (n=24,690), chr20 donor 0.9815, acceptor 0.9779 (n=9,989), chr21 donor 0.9821, acceptor 0.9776 (n=4,001).

## Whole genes, against today's sliding classifier

Same genes and scoring as `results/position_scan_summary.md` (top-k, 2-base tolerance). Sliding = `NT-v2-50M · centre ++ previous token · 600-nt windows`.

| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |
|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| MMP9 | chr20 | + | 12 | 12 | 2 | 12 | 12 | 4 | 3 |
| SOD1 | chr21 | + | 4 | 4 | 1 | 4 | 4 | 0 | 3 |
| PCNA | chr20 | - | 5 | 5 | 3 | 5 | 5 | 2 | 4 |
| HMGN1 | chr21 | - | 5 | 5 | 3 | 5 | 5 | 2 | 3 |
| BPIFA1 | chr20 | + | 8 | 8 | 5 | 8 | 8 | 2 | 3 |
| CPXM1 | chr20 | - | 13 | 13 | 4 | 13 | 13 | 2 | 2 |
| WFDC2 | chr20 | + | 3 | 3 | 1 | 3 | 3 | 0 | 4 |
| CFAP410 | chr21 | - | 6 | 5 | 2 | 6 | 6 | 1 | 4 |
| ERGIC3 | chr20 | + | 12 | 12 | 7 | 12 | 12 | 1 | 5 |
| YTHDF1 | chr20 | - | 4 | 4 | 2 | 4 | 4 | 1 | 7 |
| MTG2 | chr20 | + | 6 | 5 | 1 | 6 | 5 | 1 | 7 |
| TMPRSS3 | chr21 | - | 12 | 12 | 5 | 12 | 11 | 1 | 8 |
| CDC25B | chr20 | + | 15 | 15 | 3 | 15 | 15 | 4 | 7 |
| ZNF512B | chr20 | - | 16 | 16 | 8 | 16 | 16 | 2 | 5 |
| OGFR | chr20 | + | 6 | 6 | 3 | 6 | 6 | 1 | 3 |
| **all** | | | 127 | **125** | 50 | 127 | **125** | 24 | 68 |

Top-k: donors 0.9843 (sliding 0.3937), acceptors 0.9843 (sliding 0.189). Forward passes of the big model: 68 (sliding 177,928).

## Figures

![Loss curve](figures/loss_curve.png)

![One test window](figures/example_window.png)

The example's 600 letters and labels: `example_window.txt`.
