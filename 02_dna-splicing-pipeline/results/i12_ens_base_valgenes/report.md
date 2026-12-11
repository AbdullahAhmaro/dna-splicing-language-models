# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant base of v2_500m_lora6000, v3_500m_lora6000_s1, v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 95,070 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,767 | 0.9681 | 0.9648–0.9713 | 14,220 | 13,800 | 0.9705 | 0.9671–0.9738 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9474 | 0.9126–0.9758 | 0.9761 | 0.9543–0.9947 |
| 4-25 kb (as the 15 genes) | 387 | 0.9679 | 0.9593–0.9755 | 0.963 | 0.9541–0.9713 |
| 25-100 kb | 454 | 0.9682 | 0.9633–0.9727 | 0.9732 | 0.9684–0.9776 |
| 100 kb and over | 263 | 0.9689 | 0.9631–0.9741 | 0.9705 | 0.9648–0.9754 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 420 | 0 | 215 | 43 | 130 | 30 | 2 |
| donor | 453 | 0 | 245 | 23 | 144 | 34 | 7 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 420 | 108 | 93 | 219 | 23 |
| donor | 453 | 78 | 86 | 289 | 18 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9681 | 0.9854 (0.9831–0.9873) | 0.9705 | 0.9856 (0.9831–0.9877) |
