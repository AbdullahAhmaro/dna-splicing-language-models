# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-04T02:07 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_80_20/per_position/head.pt`, epoch 10 (kept by step 21, not retrained). 3,546 genes scored, 753,935 windows of 600 bases. Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 18,352 | 0.5083 | 0.5012–0.5153 | 36,103 | 15,193 | 0.4208 | 0.414–0.4277 |
| chr20 + chr21 | 660 | 6,190 | 3,178 | 0.5134 | 0.4984–0.5271 | 6,190 | 2,551 | 0.4121 | 0.3986–0.4266 |
| chr1 | 1,891 | 18,952 | 9,866 | 0.5206 | 0.5109–0.5305 | 18,952 | 8,210 | 0.4332 | 0.4238–0.4426 |
| chr3 | 995 | 10,961 | 5,308 | 0.4843 | 0.4702–0.4991 | 10,961 | 4,432 | 0.4043 | 0.3916–0.4182 |
| chr20 | 502 | 4,433 | 2,266 | 0.5112 | 0.4939–0.5293 | 4,433 | 1,842 | 0.4155 | 0.3984–0.4317 |
| chr21 | 158 | 1,757 | 912 | 0.5191 | 0.4904–0.546 | 1,757 | 709 | 0.4035 | 0.3766–0.4306 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.6777 | 0.6417–0.713 | 0.5577 | 0.5212–0.5936 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.5882 | 0.5782–0.5977 | 0.4972 | 0.4872–0.5077 |
| 25-100 kb | 1,302 | 0.5179 | 0.5081–0.5288 | 0.431 | 0.4211–0.4408 |
| 100 kb and over | 537 | 0.4192 | 0.4042–0.4349 | 0.3355 | 0.3209–0.3497 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 20,910 | 79 | 1,455 | 820 | 16,664 | 1,865 | 27 |
| donor | 17,751 | 88 | 1,787 | 557 | 13,718 | 1,521 | 80 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 20,910 | 1,244 | 5,007 | 14,659 | 47 |
| donor | 17,751 | 932 | 3,346 | 13,473 | 295 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 8 | 6 | 12 | 8 | 8 |
| SOD1 | yes | 4 | 2 | 2 | 4 | 3 | 2 |
| PCNA | yes | 5 | 4 | 5 | 5 | 3 | 2 |
| HMGN1 | yes | 5 | 3 | 3 | 5 | 3 | 3 |
| BPIFA1 | yes | 8 | 5 | 5 | 8 | 3 | 3 |
| CPXM1 | yes | 13 | 7 | 8 | 13 | 7 | 9 |
| WFDC2 | yes | 3 | 2 | 2 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 4 | 5 | 6 | 2 | 3 |
| ERGIC3 | yes | 12 | 8 | 9 | 12 | 8 | 6 |
| YTHDF1 | yes | 4 | 2 | 2 | 4 | 2 | 2 |
| MTG2 | yes | 6 | 4 | 3 | 6 | 2 | 1 |
| TMPRSS3 | yes | 12 | 5 | 7 | 12 | 4 | 4 |
| CDC25B | yes | 15 | 10 | 8 | 15 | 8 | 9 |
| ZNF512B | yes | 16 | 8 | 6 | 16 | 11 | 8 |
| OGFR | yes | 6 | 3 | 5 | 6 | 4 | 3 |
