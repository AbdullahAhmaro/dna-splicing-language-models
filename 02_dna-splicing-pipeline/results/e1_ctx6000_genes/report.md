# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-04T10:09 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e1_ctx6000/head.pt`, epoch 40 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 25,064 | 0.6942 | 0.689–0.6994 | 36,103 | 22,778 | 0.6309 | 0.6244–0.6374 |
| chr20 + chr21 | 660 | 6,190 | 4,360 | 0.7044 | 0.6917–0.7165 | 6,190 | 3,958 | 0.6394 | 0.6263–0.6526 |
| chr1 | 1,891 | 18,952 | 13,313 | 0.7025 | 0.6952–0.7103 | 18,952 | 12,048 | 0.6357 | 0.6255–0.6459 |
| chr3 | 995 | 10,961 | 7,391 | 0.6743 | 0.6633–0.6847 | 10,961 | 6,772 | 0.6178 | 0.6068–0.6286 |
| chr20 | 502 | 4,433 | 3,172 | 0.7155 | 0.7016–0.7297 | 4,433 | 2,886 | 0.651 | 0.6342–0.6664 |
| chr21 | 158 | 1,757 | 1,188 | 0.6762 | 0.6545–0.6971 | 1,757 | 1,072 | 0.6101 | 0.586–0.6345 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.7235 | 0.6903–0.757 | 0.654 | 0.6165–0.6913 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.7358 | 0.7278–0.7437 | 0.6792 | 0.6701–0.6883 |
| 25-100 kb | 1,302 | 0.7038 | 0.6963–0.7112 | 0.6374 | 0.627–0.647 |
| 100 kb and over | 537 | 0.6447 | 0.6339–0.6558 | 0.5805 | 0.5669–0.5934 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 13,325 | 47 | 1,614 | 3,021 | 6,917 | 1,680 | 46 |
| donor | 11,039 | 56 | 1,707 | 1,898 | 5,645 | 1,539 | 194 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 13,325 | 3,535 | 5,855 | 3,935 | 46 |
| donor | 11,039 | 2,542 | 4,627 | 3,870 | 228 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 11 | 9 | 12 | 11 | 11 |
| SOD1 | yes | 4 | 4 | 2 | 4 | 3 | 3 |
| PCNA | yes | 5 | 4 | 4 | 5 | 3 | 4 |
| HMGN1 | yes | 5 | 4 | 3 | 5 | 3 | 3 |
| BPIFA1 | yes | 8 | 6 | 5 | 8 | 4 | 5 |
| CPXM1 | yes | 13 | 9 | 11 | 13 | 9 | 9 |
| WFDC2 | yes | 3 | 2 | 2 | 3 | 2 | 2 |
| CFAP410 | yes | 6 | 4 | 4 | 6 | 5 | 3 |
| ERGIC3 | yes | 12 | 10 | 10 | 12 | 10 | 10 |
| YTHDF1 | yes | 4 | 3 | 3 | 4 | 1 | 1 |
| MTG2 | yes | 6 | 4 | 5 | 6 | 3 | 4 |
| TMPRSS3 | yes | 12 | 9 | 7 | 12 | 7 | 4 |
| CDC25B | yes | 15 | 11 | 12 | 15 | 12 | 10 |
| ZNF512B | yes | 16 | 12 | 13 | 16 | 13 | 9 |
| OGFR | yes | 6 | 5 | 5 | 6 | 4 | 5 |
