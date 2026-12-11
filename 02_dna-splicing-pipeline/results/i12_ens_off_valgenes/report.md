# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant off of v2_500m_lora6000, v3_500m_lora6000_s1, v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 191,742 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,777 | 0.9688 | 0.9656–0.972 | 14,220 | 13,810 | 0.9712 | 0.9679–0.9745 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9474 | 0.9126–0.9758 | 0.9761 | 0.9543–0.9947 |
| 4-25 kb (as the 15 genes) | 387 | 0.967 | 0.9588–0.9743 | 0.963 | 0.9542–0.9713 |
| 25-100 kb | 454 | 0.9698 | 0.965–0.9743 | 0.9733 | 0.9685–0.9777 |
| 100 kb and over | 263 | 0.9694 | 0.9635–0.9743 | 0.972 | 0.9664–0.9768 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 410 | 0 | 211 | 38 | 130 | 30 | 1 |
| donor | 443 | 0 | 245 | 25 | 133 | 36 | 4 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 410 | 106 | 94 | 210 | 23 |
| donor | 443 | 72 | 97 | 274 | 19 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9688 | 0.9861 (0.9839–0.988) | 0.9712 | 0.986 (0.9836–0.9881) |
