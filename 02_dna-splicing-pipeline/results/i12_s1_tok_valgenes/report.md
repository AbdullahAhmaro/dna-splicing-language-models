# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant tok of v3_500m_lora6000_s1 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 195,652 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,748 | 0.9668 | 0.9634–0.9702 | 14,220 | 13,803 | 0.9707 | 0.9675–0.9739 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9378 | 0.8965–0.9695 | 0.9713 | 0.9478–0.991 |
| 4-25 kb (as the 15 genes) | 387 | 0.9617 | 0.9526–0.97 | 0.9582 | 0.9488–0.9668 |
| 25-100 kb | 454 | 0.9673 | 0.9624–0.972 | 0.9724 | 0.968–0.9767 |
| 100 kb and over | 263 | 0.9692 | 0.9634–0.9743 | 0.9737 | 0.9686–0.978 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 417 | 0 | 227 | 43 | 117 | 29 | 1 |
| donor | 472 | 0 | 272 | 22 | 118 | 57 | 3 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 417 | 113 | 106 | 198 | 23 |
| donor | 472 | 60 | 117 | 295 | 20 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9668 | 0.9859 (0.9837–0.9879) | 0.9707 | 0.9866 (0.9847–0.9885) |
