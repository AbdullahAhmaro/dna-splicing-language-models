# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-12T00:56 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/i4_500m_unet6000/head.pt`, epoch 36 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,431 | 0.9445 | 0.9392–0.9498 | 14,220 | 13,359 | 0.9395 | 0.9323–0.9458 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9474 | 0.9082–0.9763 | 0.9665 | 0.9401–0.9872 |
| 4-25 kb (as the 15 genes) | 387 | 0.9476 | 0.9371–0.9575 | 0.9432 | 0.931–0.9542 |
| 25-100 kb | 454 | 0.9465 | 0.9393–0.9535 | 0.9451 | 0.9372–0.9528 |
| 100 kb and over | 263 | 0.9414 | 0.9315–0.9502 | 0.9319 | 0.9185–0.9431 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 861 | 0 | 249 | 91 | 429 | 66 | 26 |
| donor | 789 | 0 | 259 | 42 | 389 | 76 | 23 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 861 | 391 | 236 | 234 | 22 |
| donor | 789 | 280 | 248 | 261 | 30 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9445 | 0.9627 (0.9577–0.9672) | 0.9395 | 0.957 (0.9506–0.9628) |
