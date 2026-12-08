# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-08T03:20 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v2_500m_lora6000/head.pt`, epoch 9 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,748 | 0.9625 | 0.9603–0.9646 | 36,103 | 34,759 | 0.9628 | 0.9606–0.9649 |
| chr20 + chr21 | 660 | 6,190 | 5,989 | 0.9675 | 0.9628–0.9719 | 6,190 | 5,963 | 0.9633 | 0.958–0.9682 |
| chr1 | 1,891 | 18,952 | 18,218 | 0.9613 | 0.9581–0.9644 | 18,952 | 18,239 | 0.9624 | 0.9594–0.9653 |
| chr3 | 995 | 10,961 | 10,541 | 0.9617 | 0.9579–0.9653 | 10,961 | 10,557 | 0.9631 | 0.9591–0.9669 |
| chr20 | 502 | 4,433 | 4,290 | 0.9677 | 0.9621–0.9727 | 4,433 | 4,265 | 0.9621 | 0.9558–0.9678 |
| chr21 | 158 | 1,757 | 1,699 | 0.967 | 0.9584–0.9748 | 1,757 | 1,698 | 0.9664 | 0.9572–0.975 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9526 | 0.9342–0.9686 | 0.9652 | 0.9507–0.9795 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9635 | 0.9593–0.9674 | 0.9613 | 0.9572–0.9653 |
| 25-100 kb | 1,302 | 0.9663 | 0.9631–0.9694 | 0.9658 | 0.9628–0.9688 |
| 100 kb and over | 537 | 0.9567 | 0.9524–0.9607 | 0.9594 | 0.9551–0.9634 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,344 | 0 | 682 | 107 | 399 | 140 | 16 |
| donor | 1,355 | 1 | 690 | 105 | 399 | 116 | 44 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,344 | 524 | 209 | 611 | 46 |
| donor | 1,355 | 475 | 318 | 562 | 48 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9625 | 0.9815 (0.98–0.9829) | 0.9628 | 0.9816 (0.9801–0.9831) |
| chr20 + chr21 | 660 | 0.9675 | 0.9822 (0.9783–0.9858) | 0.9633 | 0.9827 (0.9792–0.9862) |
| chr1 | 1,891 | 0.9613 | 0.9813 (0.9791–0.9833) | 0.9624 | 0.9819 (0.9798–0.9839) |
| chr3 | 995 | 0.9617 | 0.9815 (0.9789–0.984) | 0.9631 | 0.9805 (0.9775–0.9831) |
| chr20 | 502 | 0.9677 | 0.982 (0.9776–0.9863) | 0.9621 | 0.9826 (0.9784–0.9866) |
| chr21 | 158 | 0.967 | 0.9829 (0.9764–0.9892) | 0.9664 | 0.9829 (0.9763–0.9883) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 8 | 8 | 8 | 8 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 5 | 6 | 5 | 6 |
| ERGIC3 | yes | 12 | 11 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 6 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 12 | 11 | 12 | 11 | 11 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 15 | 16 | 16 | 16 | 15 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
