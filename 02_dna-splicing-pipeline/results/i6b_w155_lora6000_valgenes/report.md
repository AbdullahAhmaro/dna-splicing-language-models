# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-13T19:53 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/i6b_w155_lora6000/head.pt`, epoch 10 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,792 | 0.9699 | 0.9668–0.9729 | 14,220 | 13,777 | 0.9688 | 0.9656–0.972 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9268–0.9805 | 0.9761 | 0.9548–0.9946 |
| 4-25 kb (as the 15 genes) | 387 | 0.9696 | 0.962–0.9768 | 0.9613 | 0.952–0.9698 |
| 25-100 kb | 454 | 0.9687 | 0.9644–0.973 | 0.9707 | 0.9661–0.9754 |
| 100 kb and over | 263 | 0.9715 | 0.9663–0.976 | 0.9697 | 0.9647–0.974 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 443 | 0 | 233 | 52 | 121 | 35 | 2 |
| donor | 428 | 0 | 246 | 18 | 120 | 36 | 8 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 443 | 76 | 85 | 282 | 23 |
| donor | 428 | 58 | 76 | 294 | 17 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9699 | 0.9871 (0.9852–0.9891) | 0.9688 | 0.9852 (0.9831–0.9872) |
