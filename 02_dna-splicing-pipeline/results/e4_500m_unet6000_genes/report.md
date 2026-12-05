# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T16:43 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/e4_500m_unet6000/head.pt`, epoch 20 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,028 | 0.9425 | 0.9387–0.946 | 36,103 | 33,952 | 0.9404 | 0.9368–0.9438 |
| chr20 + chr21 | 660 | 6,190 | 5,863 | 0.9472 | 0.9408–0.953 | 6,190 | 5,827 | 0.9414 | 0.9344–0.9482 |
| chr1 | 1,891 | 18,952 | 17,853 | 0.942 | 0.9359–0.947 | 18,952 | 17,817 | 0.9401 | 0.9345–0.9453 |
| chr3 | 995 | 10,961 | 10,312 | 0.9408 | 0.9352–0.946 | 10,961 | 10,308 | 0.9404 | 0.9353–0.9457 |
| chr20 | 502 | 4,433 | 4,213 | 0.9504 | 0.9427–0.9573 | 4,433 | 4,188 | 0.9447 | 0.9368–0.952 |
| chr21 | 158 | 1,757 | 1,650 | 0.9391 | 0.9269–0.9506 | 1,757 | 1,639 | 0.9328 | 0.9173–0.947 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9463 | 0.9271–0.9638 | 0.9447 | 0.9266–0.9621 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.948 | 0.9428–0.953 | 0.9418 | 0.9363–0.947 |
| 25-100 kb | 1,302 | 0.9452 | 0.9395–0.9506 | 0.9449 | 0.9395–0.9499 |
| 100 kb and over | 537 | 0.934 | 0.9267–0.9403 | 0.9326 | 0.9253–0.9391 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,151 | 4 | 712 | 228 | 865 | 241 | 101 |
| donor | 2,075 | 1 | 741 | 108 | 880 | 236 | 109 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,151 | 1,059 | 471 | 621 | 42 |
| donor | 2,075 | 859 | 494 | 722 | 77 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 4 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 7 | 8 | 8 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 5 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 11 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 6 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 11 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
