# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T09:28 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v2_500m_lora6000/head.pt`, epoch 9 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,707 | 0.9639 | 0.9606–0.9673 | 14,220 | 13,727 | 0.9653 | 0.9617–0.969 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9569 | 0.9295–0.9802 | 0.9713 | 0.9497–0.9902 |
| 4-25 kb (as the 15 genes) | 387 | 0.9648 | 0.956–0.9729 | 0.9582 | 0.9487–0.967 |
| 25-100 kb | 454 | 0.9645 | 0.9599–0.9693 | 0.9671 | 0.9622–0.9722 |
| 100 kb and over | 263 | 0.9633 | 0.9568–0.9689 | 0.9661 | 0.9602–0.9712 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 493 | 0 | 238 | 41 | 169 | 37 | 8 |
| donor | 513 | 0 | 250 | 27 | 174 | 47 | 15 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 493 | 195 | 77 | 221 | 23 |
| donor | 513 | 155 | 133 | 225 | 19 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9639 | 0.9814 (0.979–0.9837) | 0.9653 | 0.9821 (0.9794–0.9845) |
