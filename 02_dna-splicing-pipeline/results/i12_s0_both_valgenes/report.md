# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant both of v2_500m_lora6000 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 388,993 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,817 | 0.9717 | 0.9686–0.9746 | 14,220 | 13,810 | 0.9712 | 0.9679–0.9745 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9295–0.9802 | 0.9713 | 0.9497–0.9902 |
| 4-25 kb (as the 15 genes) | 387 | 0.9674 | 0.9585–0.9755 | 0.9622 | 0.9523–0.9711 |
| 25-100 kb | 454 | 0.9735 | 0.9695–0.9776 | 0.9728 | 0.9681–0.9772 |
| 100 kb and over | 263 | 0.972 | 0.9667–0.9769 | 0.973 | 0.9679–0.9774 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 410 | 0 | 214 | 46 | 117 | 28 | 5 |
| donor | 403 | 0 | 225 | 21 | 114 | 35 | 8 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 410 | 147 | 63 | 200 | 23 |
| donor | 403 | 104 | 108 | 191 | 16 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9717 | 0.9875 (0.9855–0.9895) | 0.9712 | 0.9862 (0.9841–0.9883) |
