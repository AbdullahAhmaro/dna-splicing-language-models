# Per-position dataset `per_position_tiled6000_80_20` (genes tiled into 6,000-base windows): counts and checks

_Made by `scripts/16_genome_dataset.py --per-position --tile 6000 --name per_position_tiled6000_80_20` on 2026-12-04T02:31 UTC; every number is in `results/genome_dataset_per_position_tiled6000_80_20.json`. Files: `data/genome/per_position_tiled6000_80_20/` (git-ignored)._

**What one example is.** X = 6,000 letters of DNA, read in the gene's direction (genes on the − strand are reverse-complemented). Y = 6,000 numbers, one per letter: 0 none, 1 acceptor (first base of an exon), 2 donor (last base of an exon), −100 ignore. The labels follow exactly the rules of `per_position_80_20`.

**How the windows were cut** (experiment E1, `docs/EXPERIMENTS.md`):

- Every MANE Select transcript with an intron, plus 1,000 bases on each side (the region step 22 scans). Regions of one strand that overlap are merged.
- Each region is cut into back-to-back 6,000-base windows, starting at a seeded random place before the region. So every base of every gene is in one window, and sites, introns and intron GT/AG look-alikes appear in their natural numbers (no window is cut around a site).
- All MANE sites of the strand are labelled; sites of other GENCODE transcripts (and of the other strand), and their neighbours within 2 bases, are −100.
- Train and validation only: train = chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY; val = chr2. The test genes are scored by `scripts/22_per_position_genes.py`.

| split | windows | bases | donor bases | acceptor bases | ignored bases | bases per donor | windows with 0 / 1 / 2 / 3+ sites | genes |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| train | 153,657 | 921,942,000 | 133,465 | 133,322 | 1,246,237 | 6,908 | 85,207 / 13,605 / 20,188 / 34,657 | 13,419 |
| val | 17,242 | 103,452,000 | 14,337 | 14,311 | 120,104 | 7,216 | 9,688 / 1,374 / 2,402 / 3,778 | 1,178 |

Regions: 13,779 (14,597 transcripts, 943,304,144 bases). Windows left out: 0 past a chromosome end, 79 with a letter other than A/C/G/T.

## Checks

- train: donors with GT after 99.1%, acceptors with AG before 99.9%; windows equal the genome: 500/500 sampled.
- val: donors with GT after 98.9%, acceptors with AG before 99.8%; windows equal the genome: 500/500 sampled.
- Identical sequences in two splits: train and val 0.
