# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-04T07:00 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e1_ctx600/head.pt`, epoch 55 (kept by step 21, not retrained). 3,546 genes scored, 753,935 windows of 600 bases (every 300 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 18,985 | 0.5259 | 0.5192–0.5323 | 36,103 | 15,371 | 0.4258 | 0.4197–0.4317 |
| chr20 + chr21 | 660 | 6,190 | 3,304 | 0.5338 | 0.5202–0.5471 | 6,190 | 2,618 | 0.4229 | 0.4096–0.4357 |
| chr1 | 1,891 | 18,952 | 10,174 | 0.5368 | 0.5279–0.5455 | 18,952 | 8,247 | 0.4352 | 0.4262–0.4434 |
| chr3 | 995 | 10,961 | 5,507 | 0.5024 | 0.4896–0.5157 | 10,961 | 4,506 | 0.4111 | 0.3991–0.4234 |
| chr20 | 502 | 4,433 | 2,372 | 0.5351 | 0.5186–0.552 | 4,433 | 1,901 | 0.4288 | 0.4132–0.4442 |
| chr21 | 158 | 1,757 | 932 | 0.5304 | 0.5032–0.5553 | 1,757 | 717 | 0.4081 | 0.3826–0.4351 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.6493 | 0.6155–0.6837 | 0.5071 | 0.4705–0.5422 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.5892 | 0.5794–0.5982 | 0.4811 | 0.471–0.4911 |
| 25-100 kb | 1,302 | 0.5353 | 0.5265–0.5446 | 0.4378 | 0.4292–0.4467 |
| 100 kb and over | 537 | 0.4531 | 0.4393–0.4666 | 0.3582 | 0.3454–0.3711 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 20,732 | 185 | 1,543 | 1,431 | 14,643 | 2,807 | 123 |
| donor | 17,118 | 155 | 1,859 | 1,042 | 11,568 | 2,245 | 249 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 20,732 | 6,064 | 11,742 | 2,926 | 47 |
| donor | 17,118 | 4,033 | 8,778 | 4,307 | 296 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 7 | 6 | 12 | 8 | 10 |
| SOD1 | yes | 4 | 2 | 2 | 4 | 3 | 2 |
| PCNA | yes | 5 | 5 | 3 | 5 | 3 | 3 |
| HMGN1 | yes | 5 | 3 | 3 | 5 | 3 | 2 |
| BPIFA1 | yes | 8 | 4 | 5 | 8 | 2 | 4 |
| CPXM1 | yes | 13 | 7 | 8 | 13 | 7 | 7 |
| WFDC2 | yes | 3 | 3 | 2 | 3 | 2 | 2 |
| CFAP410 | yes | 6 | 3 | 5 | 6 | 3 | 1 |
| ERGIC3 | yes | 12 | 9 | 8 | 12 | 9 | 8 |
| YTHDF1 | yes | 4 | 3 | 3 | 4 | 2 | 2 |
| MTG2 | yes | 6 | 4 | 3 | 6 | 2 | 2 |
| TMPRSS3 | yes | 12 | 6 | 6 | 12 | 5 | 4 |
| CDC25B | yes | 15 | 10 | 10 | 15 | 8 | 9 |
| ZNF512B | yes | 16 | 11 | 9 | 16 | 7 | 8 |
| OGFR | yes | 6 | 4 | 5 | 6 | 4 | 4 |
