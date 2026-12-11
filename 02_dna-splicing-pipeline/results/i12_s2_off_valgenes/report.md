# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:44 UTC; every number is in `genes.json`._

Head: `variant off of v3_500m_lora6000_s2 (scripts/29_scan_variants.py)`, epoch - (kept by step 21, not retrained). 1,175 genes scored, 63,914 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,693 | 0.9629 | 0.9592–0.9666 | 14,220 | 13,747 | 0.9667 | 0.963–0.9702 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9185–0.9794 | 0.9761 | 0.9543–0.9949 |
| 4-25 kb (as the 15 genes) | 387 | 0.96 | 0.9516–0.9678 | 0.9604 | 0.9507–0.9696 |
| 25-100 kb | 454 | 0.9647 | 0.9593–0.9698 | 0.9682 | 0.963–0.9733 |
| 100 kb and over | 263 | 0.9628 | 0.9562–0.9688 | 0.9674 | 0.9614–0.9726 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 473 | 0 | 215 | 54 | 163 | 36 | 5 |
| donor | 527 | 0 | 278 | 20 | 183 | 39 | 7 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 473 | 140 | 115 | 218 | 23 |
| donor | 527 | 124 | 99 | 304 | 22 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9629 | 0.9824 (0.9798–0.9848) | 0.9667 | 0.9819 (0.9793–0.9842) |
