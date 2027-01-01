# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-24T12:46 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/lc50_500m_lora6000/head.pt`, epoch 5 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,738 | 0.9661 | 0.9625–0.9695 | 14,220 | 13,729 | 0.9655 | 0.9618–0.9689 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9171–0.979 | 0.9713 | 0.9478–0.991 |
| 4-25 kb (as the 15 genes) | 387 | 0.9657 | 0.9571–0.9736 | 0.9538 | 0.9431–0.9634 |
| 25-100 kb | 454 | 0.9664 | 0.9615–0.9714 | 0.9671 | 0.962–0.9722 |
| 100 kb and over | 263 | 0.9664 | 0.96–0.9717 | 0.9681 | 0.9628–0.9727 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 491 | 0 | 223 | 72 | 148 | 38 | 10 |
| donor | 482 | 0 | 263 | 17 | 144 | 49 | 9 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 491 | 203 | 98 | 190 | 22 |
| donor | 482 | 129 | 112 | 241 | 22 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9661 | 0.9846 (0.9823–0.9867) | 0.9655 | 0.9811 (0.9785–0.9835) |
