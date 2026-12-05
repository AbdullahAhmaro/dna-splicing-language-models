# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T05:05 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e3_check_bf16/head.pt`, epoch 0 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 31,072 | 0.8606 | 0.857–0.8644 | 36,103 | 31,141 | 0.8626 | 0.8585–0.8664 |
| chr20 + chr21 | 660 | 6,190 | 5,355 | 0.8651 | 0.857–0.8727 | 6,190 | 5,331 | 0.8612 | 0.8528–0.8689 |
| chr1 | 1,891 | 18,952 | 16,364 | 0.8634 | 0.8585–0.8684 | 18,952 | 16,379 | 0.8642 | 0.8586–0.8696 |
| chr3 | 995 | 10,961 | 9,353 | 0.8533 | 0.8458–0.8598 | 10,961 | 9,431 | 0.8604 | 0.8537–0.867 |
| chr20 | 502 | 4,433 | 3,866 | 0.8721 | 0.8632–0.8811 | 4,433 | 3,837 | 0.8656 | 0.8555–0.8754 |
| chr21 | 158 | 1,757 | 1,489 | 0.8475 | 0.8316–0.8619 | 1,757 | 1,494 | 0.8503 | 0.8355–0.8648 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.8009 | 0.7677–0.8314 | 0.8262 | 0.7974–0.853 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.8668 | 0.86–0.8736 | 0.8603 | 0.8532–0.8673 |
| 25-100 kb | 1,302 | 0.8703 | 0.8652–0.8753 | 0.8708 | 0.8653–0.876 |
| 100 kb and over | 537 | 0.8451 | 0.8377–0.8522 | 0.8546 | 0.8471–0.8623 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 4,962 | 2 | 1,275 | 834 | 2,021 | 733 | 97 |
| donor | 5,031 | 2 | 1,294 | 517 | 1,991 | 967 | 260 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 4,962 | 1,013 | 1,999 | 1,950 | 46 |
| donor | 5,031 | 863 | 1,787 | 2,381 | 145 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 11 | 11 | 12 | 11 | 11 |
| SOD1 | yes | 4 | 3 | 3 | 4 | 3 | 3 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 4 | 4 | 5 | 4 | 5 |
| BPIFA1 | yes | 8 | 7 | 7 | 8 | 6 | 6 |
| CPXM1 | yes | 13 | 12 | 12 | 13 | 12 | 13 |
| WFDC2 | yes | 3 | 2 | 2 | 3 | 2 | 2 |
| CFAP410 | yes | 6 | 6 | 5 | 6 | 5 | 5 |
| ERGIC3 | yes | 12 | 11 | 11 | 12 | 11 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 5 | 4 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 10 | 10 | 12 | 9 | 9 |
| CDC25B | yes | 15 | 13 | 13 | 15 | 14 | 14 |
| ZNF512B | yes | 16 | 14 | 15 | 16 | 13 | 16 |
| OGFR | yes | 6 | 6 | 5 | 6 | 6 | 6 |
