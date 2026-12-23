# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-13T10:42 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/i6b_focal2_lora6000/head.pt`, epoch 10 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,807 | 0.971 | 0.9679–0.9742 | 14,220 | 13,794 | 0.97 | 0.9667–0.9732 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9208–0.982 | 0.9761 | 0.9537–0.9945 |
| 4-25 kb (as the 15 genes) | 387 | 0.9705 | 0.9627–0.9776 | 0.9613 | 0.9517–0.9699 |
| 25-100 kb | 454 | 0.9709 | 0.9666–0.9754 | 0.971 | 0.9663–0.9757 |
| 100 kb and over | 263 | 0.9717 | 0.9666–0.9764 | 0.9722 | 0.9674–0.9764 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 426 | 0 | 229 | 45 | 119 | 30 | 3 |
| donor | 413 | 0 | 225 | 21 | 118 | 41 | 8 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 426 | 16 | 81 | 329 | 23 |
| donor | 413 | 13 | 60 | 340 | 18 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.971 | 0.9868 (0.9846–0.9888) | 0.97 | 0.9861 (0.9839–0.9882) |
