# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant off of v3_500m_lora6000_s1 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 63,914 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,657 | 0.9604 | 0.9565–0.9641 | 14,220 | 13,748 | 0.9668 | 0.9634–0.9701 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9378 | 0.8965–0.9695 | 0.9713 | 0.9478–0.991 |
| 4-25 kb (as the 15 genes) | 387 | 0.9591 | 0.9502–0.9669 | 0.9591 | 0.9508–0.9671 |
| 25-100 kb | 454 | 0.9603 | 0.955–0.9654 | 0.9684 | 0.9635–0.9731 |
| 100 kb and over | 263 | 0.9618 | 0.9551–0.9678 | 0.9681 | 0.9623–0.973 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 472 | 0 | 229 | 47 | 164 | 30 | 2 |
| donor | 563 | 0 | 290 | 38 | 167 | 56 | 12 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 472 | 137 | 126 | 209 | 23 |
| donor | 563 | 96 | 134 | 333 | 27 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9604 | 0.9808 (0.9784–0.9833) | 0.9668 | 0.9829 (0.9804–0.9851) |
