# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant both of v2_500m_lora6000, v3_500m_lora6000_s1, v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 1,166,979 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,834 | 0.9729 | 0.9698–0.9759 | 14,220 | 13,850 | 0.974 | 0.9708–0.9771 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9474 | 0.9126–0.9758 | 0.9761 | 0.9543–0.9947 |
| 4-25 kb (as the 15 genes) | 387 | 0.9683 | 0.9605–0.9755 | 0.9644 | 0.9556–0.9725 |
| 25-100 kb | 454 | 0.9744 | 0.9701–0.9786 | 0.9749 | 0.9707–0.979 |
| 100 kb and over | 263 | 0.974 | 0.9689–0.9786 | 0.9766 | 0.9716–0.9808 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 370 | 0 | 207 | 37 | 98 | 28 | 0 |
| donor | 386 | 0 | 238 | 11 | 93 | 39 | 5 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 370 | 96 | 77 | 197 | 23 |
| donor | 386 | 55 | 81 | 250 | 13 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9729 | 0.9896 (0.9878–0.9913) | 0.974 | 0.9885 (0.9865–0.9903) |
