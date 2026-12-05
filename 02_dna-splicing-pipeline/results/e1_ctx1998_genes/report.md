# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T00:18 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e1_ctx1998/head.pt`, epoch 39 (kept by step 21, not retrained). 3,546 genes scored, 225,158 windows of 1,998 bases (every 999 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 23,340 | 0.6465 | 0.641–0.6519 | 36,103 | 21,239 | 0.5883 | 0.5824–0.5943 |
| chr20 + chr21 | 660 | 6,190 | 4,077 | 0.6586 | 0.6448–0.6714 | 6,190 | 3,661 | 0.5914 | 0.577–0.6057 |
| chr1 | 1,891 | 18,952 | 12,423 | 0.6555 | 0.6478–0.663 | 18,952 | 11,343 | 0.5985 | 0.5907–0.6065 |
| chr3 | 995 | 10,961 | 6,840 | 0.624 | 0.613–0.6346 | 10,961 | 6,235 | 0.5688 | 0.5577–0.5814 |
| chr20 | 502 | 4,433 | 2,957 | 0.667 | 0.6514–0.6833 | 4,433 | 2,665 | 0.6012 | 0.5844–0.6173 |
| chr21 | 158 | 1,757 | 1,120 | 0.6375 | 0.6128–0.6604 | 1,757 | 996 | 0.5669 | 0.5384–0.5962 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.6856 | 0.6533–0.7194 | 0.6177 | 0.581–0.6538 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.7003 | 0.6912–0.7093 | 0.6383 | 0.629–0.6477 |
| 25-100 kb | 1,302 | 0.6531 | 0.6454–0.6612 | 0.6006 | 0.5922–0.6089 |
| 100 kb and over | 537 | 0.5905 | 0.5792–0.6023 | 0.5278 | 0.5151–0.5395 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 14,864 | 54 | 1,640 | 3,078 | 8,165 | 1,849 | 78 |
| donor | 12,763 | 47 | 1,671 | 2,017 | 7,170 | 1,615 | 243 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 14,864 | 4,058 | 7,238 | 3,568 | 47 |
| donor | 12,763 | 2,926 | 5,796 | 4,041 | 244 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 10 | 9 | 12 | 9 | 9 |
| SOD1 | yes | 4 | 3 | 2 | 4 | 2 | 3 |
| PCNA | yes | 5 | 3 | 4 | 5 | 4 | 2 |
| HMGN1 | yes | 5 | 4 | 4 | 5 | 3 | 4 |
| BPIFA1 | yes | 8 | 6 | 5 | 8 | 4 | 4 |
| CPXM1 | yes | 13 | 8 | 7 | 13 | 9 | 6 |
| WFDC2 | yes | 3 | 3 | 2 | 3 | 2 | 1 |
| CFAP410 | yes | 6 | 4 | 4 | 6 | 4 | 4 |
| ERGIC3 | yes | 12 | 11 | 8 | 12 | 8 | 9 |
| YTHDF1 | yes | 4 | 3 | 3 | 4 | 1 | 1 |
| MTG2 | yes | 6 | 3 | 4 | 6 | 4 | 3 |
| TMPRSS3 | yes | 12 | 8 | 7 | 12 | 6 | 6 |
| CDC25B | yes | 15 | 10 | 11 | 15 | 10 | 9 |
| ZNF512B | yes | 16 | 11 | 13 | 16 | 12 | 11 |
| OGFR | yes | 6 | 5 | 5 | 6 | 4 | 4 |
