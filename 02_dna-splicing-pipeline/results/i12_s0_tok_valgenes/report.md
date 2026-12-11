# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant tok of v2_500m_lora6000 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 195,652 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,806 | 0.9709 | 0.9679–0.974 | 14,220 | 13,811 | 0.9712 | 0.968–0.9744 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9295–0.9802 | 0.9713 | 0.9497–0.9902 |
| 4-25 kb (as the 15 genes) | 387 | 0.9679 | 0.9593–0.976 | 0.9617 | 0.9527–0.9703 |
| 25-100 kb | 454 | 0.9724 | 0.9683–0.9768 | 0.9723 | 0.9677–0.9767 |
| 100 kb and over | 263 | 0.971 | 0.9656–0.9757 | 0.9738 | 0.9689–0.9781 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 409 | 0 | 213 | 46 | 117 | 27 | 6 |
| donor | 414 | 0 | 235 | 15 | 117 | 37 | 10 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 409 | 148 | 69 | 192 | 23 |
| donor | 414 | 109 | 110 | 195 | 15 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9709 | 0.9874 (0.9854–0.9894) | 0.9712 | 0.9862 (0.9841–0.9881) |
