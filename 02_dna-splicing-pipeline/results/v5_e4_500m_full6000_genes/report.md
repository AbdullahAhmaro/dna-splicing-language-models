# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-07T18:01 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/e4_500m_full6000/head.pt`, epoch 7 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,408 | 0.9531 | 0.9507–0.9554 | 36,103 | 34,525 | 0.9563 | 0.954–0.9586 |
| chr20 + chr21 | 660 | 6,190 | 5,923 | 0.9569 | 0.9516–0.9617 | 6,190 | 5,902 | 0.9535 | 0.948–0.9588 |
| chr1 | 1,891 | 18,952 | 18,047 | 0.9522 | 0.9487–0.9556 | 18,952 | 18,141 | 0.9572 | 0.954–0.9603 |
| chr3 | 995 | 10,961 | 10,438 | 0.9523 | 0.9481–0.9565 | 10,961 | 10,482 | 0.9563 | 0.9522–0.9603 |
| chr20 | 502 | 4,433 | 4,250 | 0.9587 | 0.9527–0.9645 | 4,433 | 4,231 | 0.9544 | 0.9481–0.9606 |
| chr21 | 158 | 1,757 | 1,673 | 0.9522 | 0.9415–0.961 | 1,757 | 1,671 | 0.9511 | 0.94–0.9609 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9494 | 0.9313–0.9653 | 0.9589 | 0.9428–0.9729 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9529 | 0.9482–0.9576 | 0.954 | 0.9494–0.9583 |
| 25-100 kb | 1,302 | 0.9563 | 0.9528–0.9597 | 0.9602 | 0.9568–0.9632 |
| 100 kb and over | 537 | 0.9486 | 0.9442–0.9531 | 0.9524 | 0.9484–0.9565 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,578 | 1 | 758 | 188 | 488 | 129 | 14 |
| donor | 1,695 | 0 | 789 | 182 | 539 | 148 | 37 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,578 | 498 | 323 | 757 | 45 |
| donor | 1,695 | 428 | 369 | 898 | 61 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9531 | 0.9749 (0.9732–0.9766) | 0.9563 | 0.9772 (0.9755–0.9788) |
| chr20 + chr21 | 660 | 0.9569 | 0.9761 (0.9717–0.9802) | 0.9535 | 0.9759 (0.9717–0.9798) |
| chr1 | 1,891 | 0.9522 | 0.9746 (0.9719–0.9771) | 0.9572 | 0.9788 (0.9767–0.9809) |
| chr3 | 995 | 0.9523 | 0.9748 (0.9716–0.9779) | 0.9563 | 0.9752 (0.9719–0.978) |
| chr20 | 502 | 0.9587 | 0.9768 (0.9721–0.9813) | 0.9544 | 0.9779 (0.973–0.9825) |
| chr21 | 158 | 0.9522 | 0.9744 (0.9663–0.9816) | 0.9511 | 0.971 (0.9619–0.9791) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 4 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 8 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 12 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 6 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 11 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 5 | 5 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 10 | 12 | 10 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 15 | 16 | 15 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
