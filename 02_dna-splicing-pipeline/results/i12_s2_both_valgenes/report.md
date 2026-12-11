# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant both of v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 388,993 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,801 | 0.9705 | 0.9673–0.9737 | 14,220 | 13,814 | 0.9714 | 0.9681–0.9746 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9185–0.9794 | 0.9761 | 0.9543–0.9949 |
| 4-25 kb (as the 15 genes) | 387 | 0.9648 | 0.9565–0.9725 | 0.96 | 0.9504–0.9688 |
| 25-100 kb | 454 | 0.9723 | 0.9678–0.9766 | 0.974 | 0.9694–0.9782 |
| 100 kb and over | 263 | 0.9717 | 0.9662–0.9766 | 0.9732 | 0.9677–0.9778 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 406 | 0 | 209 | 46 | 119 | 32 | 0 |
| donor | 419 | 0 | 254 | 11 | 109 | 39 | 6 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 406 | 116 | 83 | 207 | 23 |
| donor | 419 | 76 | 81 | 262 | 15 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9705 | 0.9884 (0.9866–0.9902) | 0.9714 | 0.9861 (0.984–0.9881) |
