# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-06T19:36 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-2.5b-multi-species/per_position_tiled6000_80_20/e4_2b5_lora5994/head.pt`, epoch 5 (kept by step 21, not retrained). 3,546 genes scored, 74,012 windows of 5,994 bases (every 2,997 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,294 | 0.9499 | 0.9474–0.9523 | 36,103 | 34,192 | 0.9471 | 0.9445–0.9495 |
| chr20 + chr21 | 660 | 6,190 | 5,889 | 0.9514 | 0.9458–0.9566 | 6,190 | 5,861 | 0.9468 | 0.9407–0.9524 |
| chr1 | 1,891 | 18,952 | 18,014 | 0.9505 | 0.9472–0.9539 | 18,952 | 17,950 | 0.9471 | 0.9437–0.9504 |
| chr3 | 995 | 10,961 | 10,391 | 0.948 | 0.9434–0.9522 | 10,961 | 10,381 | 0.9471 | 0.9427–0.9513 |
| chr20 | 502 | 4,433 | 4,229 | 0.954 | 0.9474–0.9602 | 4,433 | 4,205 | 0.9486 | 0.9416–0.9551 |
| chr21 | 158 | 1,757 | 1,660 | 0.9448 | 0.9339–0.9546 | 1,757 | 1,656 | 0.9425 | 0.9299–0.9541 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9479 | 0.9302–0.964 | 0.9479 | 0.9304–0.9641 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9488 | 0.9437–0.9534 | 0.9392 | 0.9342–0.9444 |
| 25-100 kb | 1,302 | 0.9543 | 0.9508–0.9578 | 0.9524 | 0.9488–0.9559 |
| 100 kb and over | 537 | 0.9445 | 0.9397–0.9489 | 0.9457 | 0.9414–0.9501 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,911 | 2 | 847 | 243 | 619 | 159 | 41 |
| donor | 1,809 | 1 | 811 | 160 | 645 | 146 | 46 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,911 | 742 | 397 | 772 | 44 |
| donor | 1,809 | 478 | 488 | 843 | 77 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 8 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 6 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 11 | 12 | 12 | 11 | 11 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 5 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 10 | 11 | 12 | 9 | 9 |
| CDC25B | yes | 15 | 14 | 14 | 15 | 14 | 15 |
| ZNF512B | yes | 16 | 15 | 15 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
