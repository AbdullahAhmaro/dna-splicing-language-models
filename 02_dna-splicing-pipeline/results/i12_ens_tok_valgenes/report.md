# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant tok of v2_500m_lora6000, v3_500m_lora6000_s1, v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 586,956 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,834 | 0.9729 | 0.9698–0.9759 | 14,220 | 13,854 | 0.9743 | 0.9712–0.9773 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9474 | 0.9126–0.9758 | 0.9761 | 0.9543–0.9947 |
| 4-25 kb (as the 15 genes) | 387 | 0.9683 | 0.9606–0.9756 | 0.9639 | 0.9552–0.9722 |
| 25-100 kb | 454 | 0.9739 | 0.9695–0.9781 | 0.976 | 0.9718–0.9801 |
| 100 kb and over | 263 | 0.9745 | 0.9696–0.9791 | 0.9765 | 0.9714–0.9807 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 366 | 0 | 202 | 37 | 99 | 28 | 0 |
| donor | 386 | 0 | 235 | 12 | 98 | 36 | 5 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 366 | 99 | 80 | 187 | 23 |
| donor | 386 | 58 | 80 | 248 | 14 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9729 | 0.9894 (0.9876–0.991) | 0.9743 | 0.9885 (0.9865–0.9902) |
