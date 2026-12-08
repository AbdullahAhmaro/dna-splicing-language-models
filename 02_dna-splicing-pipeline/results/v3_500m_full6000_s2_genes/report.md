# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-08T08:22 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_full6000_s2/head.pt`, epoch 10 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,571 | 0.9576 | 0.9553–0.9597 | 36,103 | 34,556 | 0.9572 | 0.9548–0.9594 |
| chr20 + chr21 | 660 | 6,190 | 5,955 | 0.962 | 0.9567–0.9667 | 6,190 | 5,931 | 0.9582 | 0.9528–0.9631 |
| chr1 | 1,891 | 18,952 | 18,136 | 0.9569 | 0.9538–0.9599 | 18,952 | 18,139 | 0.9571 | 0.954–0.9601 |
| chr3 | 995 | 10,961 | 10,480 | 0.9561 | 0.9518–0.9602 | 10,961 | 10,486 | 0.9567 | 0.9527–0.9608 |
| chr20 | 502 | 4,433 | 4,270 | 0.9632 | 0.9573–0.9688 | 4,433 | 4,247 | 0.958 | 0.9522–0.9639 |
| chr21 | 158 | 1,757 | 1,685 | 0.959 | 0.9492–0.9674 | 1,757 | 1,684 | 0.9585 | 0.9473–0.9686 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9494 | 0.9308–0.9664 | 0.9573 | 0.9406–0.972 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.96 | 0.9557–0.9644 | 0.9559 | 0.9515–0.9603 |
| 25-100 kb | 1,302 | 0.9602 | 0.9571–0.9633 | 0.9616 | 0.9583–0.9648 |
| 100 kb and over | 537 | 0.9522 | 0.9474–0.9568 | 0.9518 | 0.9472–0.9561 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,547 | 4 | 748 | 177 | 468 | 132 | 18 |
| donor | 1,532 | 1 | 751 | 157 | 427 | 152 | 44 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,547 | 408 | 241 | 898 | 46 |
| donor | 1,532 | 396 | 337 | 799 | 63 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9576 | 0.9783 (0.9766–0.98) | 0.9572 | 0.9778 (0.9762–0.9794) |
| chr20 + chr21 | 660 | 0.962 | 0.9785 (0.9747–0.982) | 0.9582 | 0.9782 (0.9744–0.9817) |
| chr1 | 1,891 | 0.9569 | 0.9783 (0.9755–0.9807) | 0.9571 | 0.9789 (0.9766–0.9812) |
| chr3 | 995 | 0.9561 | 0.9781 (0.9753–0.9809) | 0.9567 | 0.9756 (0.9725–0.9788) |
| chr20 | 502 | 0.9632 | 0.9799 (0.9754–0.9841) | 0.958 | 0.9792 (0.9751–0.9829) |
| chr21 | 158 | 0.959 | 0.975 (0.9682–0.9815) | 0.9585 | 0.9755 (0.967–0.9834) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 4 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 7 | 8 | 7 | 8 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 5 | 6 | 6 | 5 | 6 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 10 | 10 |
| CDC25B | yes | 15 | 14 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 15 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
