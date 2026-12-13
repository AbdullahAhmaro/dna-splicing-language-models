# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T22:51 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled12282_80_20/i3_500m_lora12282/head.pt`, epoch 4 (kept by step 21, not retrained). 1,175 genes scored, 15,353 windows of 12,282 bases (every 6,141 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,722 | 0.965 | 0.9617–0.9683 | 14,220 | 13,729 | 0.9655 | 0.9618–0.9689 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9227–0.9851 | 0.9761 | 0.9537–0.9945 |
| 4-25 kb (as the 15 genes) | 387 | 0.9586 | 0.95–0.967 | 0.9542 | 0.944–0.9636 |
| 25-100 kb | 454 | 0.9654 | 0.9605–0.9702 | 0.9673 | 0.9623–0.9721 |
| 100 kb and over | 263 | 0.9672 | 0.9617–0.9721 | 0.9676 | 0.9617–0.9727 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 491 | 1 | 215 | 60 | 168 | 39 | 8 |
| donor | 498 | 0 | 258 | 27 | 157 | 42 | 14 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 491 | 137 | 94 | 260 | 23 |
| donor | 498 | 105 | 100 | 293 | 18 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.965 | 0.9831 (0.9808–0.9852) | 0.9655 | 0.9806 (0.978–0.983) |
