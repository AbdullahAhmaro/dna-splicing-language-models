# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-14T07:42 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/i5b_500m_unetletters6000/head.pt`, epoch 36 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,464 | 0.9468 | 0.9418–0.9519 | 14,220 | 13,398 | 0.9422 | 0.9364–0.9477 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9178–0.9792 | 0.9522 | 0.9215–0.9776 |
| 4-25 kb (as the 15 genes) | 387 | 0.9556 | 0.9459–0.9643 | 0.9437 | 0.9314–0.9548 |
| 25-100 kb | 454 | 0.9474 | 0.9404–0.954 | 0.9452 | 0.938–0.9523 |
| 100 kb and over | 263 | 0.9429 | 0.9329–0.9518 | 0.9384 | 0.928–0.9473 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 822 | 0 | 270 | 116 | 375 | 59 | 2 |
| donor | 756 | 0 | 273 | 45 | 345 | 80 | 13 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 822 | 326 | 244 | 252 | 23 |
| donor | 756 | 242 | 239 | 275 | 36 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9468 | 0.966 (0.9614–0.9702) | 0.9422 | 0.9612 (0.9562–0.9658) |
