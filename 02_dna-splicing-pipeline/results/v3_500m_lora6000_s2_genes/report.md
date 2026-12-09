# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-09T01:50 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_lora6000_s2/head.pt`, epoch 8 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,716 | 0.9616 | 0.9594–0.9637 | 36,103 | 34,831 | 0.9648 | 0.9628–0.9669 |
| chr20 + chr21 | 660 | 6,190 | 5,971 | 0.9646 | 0.9594–0.9691 | 6,190 | 5,961 | 0.963 | 0.9578–0.9676 |
| chr1 | 1,891 | 18,952 | 18,218 | 0.9613 | 0.9582–0.9644 | 18,952 | 18,293 | 0.9652 | 0.9621–0.9679 |
| chr3 | 995 | 10,961 | 10,527 | 0.9604 | 0.9562–0.9644 | 10,961 | 10,577 | 0.965 | 0.961–0.9687 |
| chr20 | 502 | 4,433 | 4,279 | 0.9653 | 0.9592–0.9708 | 4,433 | 4,268 | 0.9628 | 0.9566–0.9688 |
| chr21 | 158 | 1,757 | 1,692 | 0.963 | 0.9537–0.9714 | 1,757 | 1,693 | 0.9636 | 0.9536–0.9723 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9558 | 0.9389–0.9714 | 0.9731 | 0.9602–0.9849 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.963 | 0.9586–0.9671 | 0.9613 | 0.9569–0.9658 |
| 25-100 kb | 1,302 | 0.9645 | 0.9612–0.9676 | 0.9679 | 0.9649–0.9708 |
| 100 kb and over | 537 | 0.9566 | 0.9519–0.9608 | 0.9626 | 0.9587–0.9663 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,272 | 3 | 666 | 122 | 359 | 107 | 15 |
| donor | 1,387 | 1 | 729 | 89 | 439 | 106 | 23 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,272 | 387 | 294 | 591 | 46 |
| donor | 1,387 | 382 | 242 | 763 | 53 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9616 | 0.9818 (0.9802–0.9833) | 0.9648 | 0.9831 (0.9817–0.9845) |
| chr20 + chr21 | 660 | 0.9646 | 0.9811 (0.9773–0.9845) | 0.963 | 0.9822 (0.9788–0.9856) |
| chr1 | 1,891 | 0.9613 | 0.9821 (0.98–0.9842) | 0.9652 | 0.984 (0.982–0.986) |
| chr3 | 995 | 0.9604 | 0.9816 (0.9788–0.9843) | 0.965 | 0.9821 (0.9792–0.9847) |
| chr20 | 502 | 0.9653 | 0.9815 (0.9772–0.9855) | 0.9628 | 0.9833 (0.9791–0.987) |
| chr21 | 158 | 0.963 | 0.9801 (0.9725–0.9868) | 0.9636 | 0.9795 (0.9723–0.9866) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 8 | 8 | 7 | 8 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 5 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 6 | 5 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 12 | 12 | 11 | 11 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
