# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant both of v3_500m_lora6000_s1 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 388,993 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,751 | 0.967 | 0.9637–0.9703 | 14,220 | 13,815 | 0.9715 | 0.9684–0.9747 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9378 | 0.8965–0.9695 | 0.9713 | 0.9478–0.991 |
| 4-25 kb (as the 15 genes) | 387 | 0.9622 | 0.9533–0.9704 | 0.9595 | 0.9502–0.968 |
| 25-100 kb | 454 | 0.9679 | 0.9632–0.9725 | 0.9737 | 0.9692–0.9776 |
| 100 kb and over | 263 | 0.9691 | 0.9635–0.974 | 0.974 | 0.969–0.9782 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 405 | 0 | 223 | 43 | 113 | 25 | 1 |
| donor | 469 | 0 | 267 | 21 | 123 | 56 | 2 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 405 | 110 | 108 | 187 | 23 |
| donor | 469 | 57 | 118 | 294 | 20 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.967 | 0.9858 (0.9837–0.9877) | 0.9715 | 0.9872 (0.9853–0.9891) |
