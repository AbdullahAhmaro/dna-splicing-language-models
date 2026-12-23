# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-13T19:28 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled12282_80_20/i3b_500m_unet12282/head.pt`, epoch 30 (kept by step 21, not retrained). 1,175 genes scored, 15,353 windows of 12,282 bases (every 6,141 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,587 | 0.9555 | 0.9511–0.9596 | 14,220 | 13,519 | 0.9507 | 0.9449–0.9561 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9426 | 0.905–0.9738 | 0.9569 | 0.9282–0.9812 |
| 4-25 kb (as the 15 genes) | 387 | 0.9578 | 0.9482–0.9663 | 0.9507 | 0.9388–0.9607 |
| 25-100 kb | 454 | 0.9578 | 0.9516–0.9638 | 0.9548 | 0.9481–0.9612 |
| 100 kb and over | 263 | 0.9529 | 0.9453–0.9596 | 0.9467 | 0.936–0.9566 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 701 | 0 | 250 | 72 | 304 | 40 | 35 |
| donor | 633 | 0 | 249 | 30 | 274 | 56 | 24 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 701 | 349 | 140 | 212 | 23 |
| donor | 633 | 268 | 142 | 223 | 26 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9555 | 0.973 (0.9692–0.9765) | 0.9507 | 0.9683 (0.9627–0.9732) |
