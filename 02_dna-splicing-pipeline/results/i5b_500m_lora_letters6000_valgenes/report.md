# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-14T16:55 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/i5b_500m_lora_letters6000/head.pt`, epoch 10 (kept by step 21, not retrained). 1,175 genes scored, 31,690 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,828 | 0.9724 | 0.9694–0.9754 | 14,220 | 13,786 | 0.9695 | 0.9661–0.9728 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9522 | 0.9167–0.9797 | 0.9617 | 0.9368–0.984 |
| 4-25 kb (as the 15 genes) | 387 | 0.9714 | 0.9639–0.9782 | 0.9613 | 0.952–0.9698 |
| 25-100 kb | 454 | 0.973 | 0.9689–0.9772 | 0.9714 | 0.9665–0.9762 |
| 100 kb and over | 263 | 0.973 | 0.9677–0.9775 | 0.971 | 0.9656–0.9756 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 434 | 0 | 225 | 66 | 118 | 23 | 2 |
| donor | 392 | 0 | 221 | 15 | 114 | 35 | 7 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 434 | 121 | 118 | 195 | 23 |
| donor | 392 | 110 | 87 | 195 | 21 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9724 | 0.9879 (0.9859–0.9896) | 0.9695 | 0.9853 (0.9829–0.9874) |
