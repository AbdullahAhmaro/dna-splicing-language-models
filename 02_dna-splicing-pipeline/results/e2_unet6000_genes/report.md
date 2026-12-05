# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T02:39 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e2_unet6000/head.pt`, epoch 33 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 31,084 | 0.861 | 0.8574–0.8646 | 36,103 | 31,145 | 0.8627 | 0.8586–0.8665 |
| chr20 + chr21 | 660 | 6,190 | 5,362 | 0.8662 | 0.8584–0.8736 | 6,190 | 5,333 | 0.8616 | 0.8533–0.8692 |
| chr1 | 1,891 | 18,952 | 16,367 | 0.8636 | 0.8586–0.8686 | 18,952 | 16,385 | 0.8646 | 0.8588–0.87 |
| chr3 | 995 | 10,961 | 9,355 | 0.8535 | 0.846–0.8601 | 10,961 | 9,427 | 0.86 | 0.8532–0.8666 |
| chr20 | 502 | 4,433 | 3,867 | 0.8723 | 0.8633–0.8815 | 4,433 | 3,837 | 0.8656 | 0.8556–0.8754 |
| chr21 | 158 | 1,757 | 1,495 | 0.8509 | 0.8359–0.8649 | 1,757 | 1,496 | 0.8515 | 0.8374–0.8652 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.8009 | 0.7681–0.831 | 0.8246 | 0.7964–0.8507 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.8662 | 0.8593–0.873 | 0.8612 | 0.8542–0.8683 |
| 25-100 kb | 1,302 | 0.871 | 0.8659–0.876 | 0.8712 | 0.8658–0.8763 |
| 100 kb and over | 537 | 0.8457 | 0.8383–0.8529 | 0.8538 | 0.8463–0.8614 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 4,958 | 1 | 1,276 | 830 | 2,030 | 724 | 97 |
| donor | 5,019 | 3 | 1,288 | 509 | 2,002 | 958 | 259 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 4,958 | 1,004 | 1,962 | 1,992 | 46 |
| donor | 5,019 | 856 | 1,781 | 2,382 | 145 |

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
