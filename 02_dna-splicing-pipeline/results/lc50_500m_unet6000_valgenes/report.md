# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-24T05:27 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/lc50_500m_unet6000/head.pt`, epoch 20 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,386 | 0.9414 | 0.9354–0.9471 | 14,220 | 13,277 | 0.9337 | 0.926–0.9406 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.933 | 0.8913–0.9652 | 0.9522 | 0.9235–0.9761 |
| 4-25 kb (as the 15 genes) | 387 | 0.9507 | 0.9409–0.9598 | 0.9366 | 0.9237–0.9481 |
| 25-100 kb | 454 | 0.9433 | 0.936–0.9506 | 0.9392 | 0.9312–0.947 |
| 100 kb and over | 263 | 0.9363 | 0.9243–0.9465 | 0.9268 | 0.9114–0.9394 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 943 | 0 | 258 | 99 | 458 | 67 | 61 |
| donor | 834 | 0 | 274 | 36 | 401 | 83 | 40 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 943 | 505 | 197 | 241 | 20 |
| donor | 834 | 360 | 217 | 257 | 29 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9414 | 0.9606 (0.9549–0.9657) | 0.9337 | 0.9517 (0.9444–0.9581) |
