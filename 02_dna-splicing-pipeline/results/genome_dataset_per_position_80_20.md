# Per-position dataset `per_position_80_20`: counts and checks

_Made by `scripts/16_genome_dataset.py --per-position --name per_position_80_20` on 2026-12-03T23:58 UTC; every number is in `results/genome_dataset_per_position_80_20.json`. Files: `data/genome/per_position_80_20/` (git-ignored)._

**What one example is.** X = 600 letters of DNA, read in the gene's direction (genes on the − strand are reverse-complemented). Y = 600 numbers, one per letter: 0 none, 1 acceptor (first base of an exon), 2 donor (last base of an exon), −100 ignore.

**How the windows were cut** (`docs/PER_POSITION_PLAN.md`, section 1):

- One window for every splice site of every MANE Select transcript, with the site at a random (seeded) place in the window, not always at 300.
- Every other MANE site of the same strand inside the window is labelled too.
- Sites of other GENCODE transcripts (and of the other strand), and their neighbours within 2 bases, are −100 (ignored): real sites, but not in Y.
- Empty windows (no annotated site at all): about 0.25 per MANE intron, centred at random places inside the genes.
- Split by chromosome: train = chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY; val = chr2; test = chr1, chr3, chr20, chr21.

| split | windows | with sites | empty | 1 site | 2 sites | 3+ sites | donor bases | acceptor bases | ignored bases | genes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 297,132 | 264,478 | 32,654 | 65,740 | 141,472 | 57,266 | 281,701 | 283,308 | 813,794 | 13,415 |
| val | 31,996 | 28,450 | 3,546 | 6,873 | 16,397 | 5,180 | 29,288 | 29,459 | 72,124 | 1,178 |
| test | 81,345 | 72,309 | 9,036 | 18,486 | 39,756 | 14,067 | 75,463 | 75,670 | 207,378 | 3,552 |

Share of all windows: train 72.4%, val 7.8%, test 19.8%. "1 site" counts windows with exactly one labelled donor or acceptor base; a window cut for an empty region has 0.

## Checks

- train: donors with GT after 99.1%, acceptors with AG before 99.9%; the site a window was cut for sits at 0–599 (mean 299.5; per 100 bases [44260, 43782, 44278, 43777, 44304, 44077]); windows equal the genome: 500/500 sampled.
- val: donors with GT after 98.9%, acceptors with AG before 99.9%; the site a window was cut for sits at 0–599 (mean 299.9; per 100 bases [4677, 4674, 4854, 4792, 4712, 4741]); windows equal the genome: 500/500 sampled.
- test: donors with GT after 99.1%, acceptors with AG before 99.9%; the site a window was cut for sits at 0–599 (mean 299.3; per 100 bases [12108, 11949, 12147, 12037, 12046, 12022]); windows equal the genome: 500/500 sampled.
- Identical 600-letter sequences in two splits: train and val 0, train and test 0, val and test 0.
- Sites with no window: 0 (a donor in one MANE transcript and an acceptor in another), 3 (window runs off the chromosome or has a letter other than A/C/G/T). Empty windows: 45,236 found of 45,649 wanted.
