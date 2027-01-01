# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-24T10:27 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/lc25_500m_lora6000/head.pt`, epoch 2 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,636 | 0.9589 | 0.955–0.9627 | 14,220 | 13,626 | 0.9582 | 0.9546–0.9619 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9234 | 0.8771–0.9598 | 0.9665 | 0.9417–0.9873 |
| 4-25 kb (as the 15 genes) | 387 | 0.9608 | 0.9513–0.9691 | 0.9498 | 0.9392–0.9598 |
| 25-100 kb | 454 | 0.959 | 0.9534–0.9643 | 0.9587 | 0.9528–0.9641 |
| 100 kb and over | 263 | 0.9593 | 0.9527–0.9654 | 0.9607 | 0.9554–0.9657 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 594 | 1 | 234 | 73 | 225 | 36 | 25 |
| donor | 584 | 2 | 268 | 29 | 175 | 88 | 22 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 594 | 254 | 169 | 171 | 23 |
| donor | 584 | 273 | 148 | 163 | 27 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9589 | 0.9777 (0.9748–0.9803) | 0.9582 | 0.9747 (0.9717–0.9776) |
