# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-14T09:57 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled12282_80_20/i3b_500m_lora12282/head.pt`, epoch 11 (kept by step 21, not retrained). 1,175 genes scored, 15,353 windows of 12,282 bases (every 6,141 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,877 | 0.9759 | 0.9731–0.9787 | 14,220 | 13,858 | 0.9745 | 0.9715–0.9774 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9617 | 0.9293–0.9856 | 0.9713 | 0.9478–0.991 |
| 4-25 kb (as the 15 genes) | 387 | 0.9758 | 0.9689–0.9821 | 0.9666 | 0.9567–0.9751 |
| 25-100 kb | 454 | 0.9762 | 0.972–0.9802 | 0.9772 | 0.9731–0.9811 |
| 100 kb and over | 263 | 0.9761 | 0.9712–0.9806 | 0.9751 | 0.9702–0.9793 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 362 | 0 | 204 | 42 | 85 | 24 | 7 |
| donor | 343 | 0 | 202 | 18 | 95 | 24 | 4 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 362 | 131 | 76 | 155 | 23 |
| donor | 343 | 89 | 81 | 173 | 20 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9759 | 0.9901 (0.9883–0.9918) | 0.9745 | 0.9889 (0.987–0.9907) |
