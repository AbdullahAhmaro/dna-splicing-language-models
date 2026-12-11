# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant base of v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,683 | 0.9622 | 0.9586–0.9658 | 14,220 | 13,730 | 0.9655 | 0.962–0.9691 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9185–0.9794 | 0.9761 | 0.9543–0.9949 |
| 4-25 kb (as the 15 genes) | 387 | 0.9608 | 0.9524–0.9686 | 0.9591 | 0.9493–0.9683 |
| 25-100 kb | 454 | 0.9634 | 0.9582–0.9685 | 0.9673 | 0.9621–0.9723 |
| 100 kb and over | 263 | 0.962 | 0.9554–0.968 | 0.9659 | 0.96–0.971 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 490 | 0 | 226 | 51 | 171 | 38 | 4 |
| donor | 537 | 0 | 283 | 16 | 192 | 37 | 9 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 490 | 145 | 117 | 228 | 23 |
| donor | 537 | 132 | 101 | 304 | 24 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9622 | 0.982 (0.9795–0.9843) | 0.9655 | 0.9814 (0.9789–0.9838) |
