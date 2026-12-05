# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T09:34 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e3_lora6000/head.pt`, epoch 11 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 33,251 | 0.921 | 0.9182–0.9238 | 36,103 | 33,286 | 0.922 | 0.9189–0.9249 |
| chr20 + chr21 | 660 | 6,190 | 5,740 | 0.9273 | 0.9205–0.9335 | 6,190 | 5,684 | 0.9183 | 0.9112–0.9248 |
| chr1 | 1,891 | 18,952 | 17,488 | 0.9228 | 0.9188–0.9266 | 18,952 | 17,511 | 0.924 | 0.9201–0.9277 |
| chr3 | 995 | 10,961 | 10,023 | 0.9144 | 0.9088–0.9198 | 10,961 | 10,091 | 0.9206 | 0.9154–0.9259 |
| chr20 | 502 | 4,433 | 4,119 | 0.9292 | 0.9211–0.9365 | 4,433 | 4,077 | 0.9197 | 0.9108–0.928 |
| chr21 | 158 | 1,757 | 1,621 | 0.9226 | 0.9102–0.9336 | 1,757 | 1,607 | 0.9146 | 0.9014–0.9267 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.891 | 0.8658–0.9149 | 0.9005 | 0.8771–0.9228 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9183 | 0.9126–0.9238 | 0.9183 | 0.9125–0.9239 |
| 25-100 kb | 1,302 | 0.9262 | 0.9221–0.9303 | 0.928 | 0.924–0.932 |
| 100 kb and over | 537 | 0.9175 | 0.9116–0.9227 | 0.9175 | 0.9116–0.9229 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,817 | 2 | 970 | 364 | 1,124 | 346 | 11 |
| donor | 2,852 | 0 | 985 | 263 | 981 | 532 | 91 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,817 | 798 | 879 | 1,140 | 45 |
| donor | 2,852 | 702 | 813 | 1,337 | 95 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 4 | 5 | 4 | 5 |
| BPIFA1 | yes | 8 | 7 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 12 | 12 | 13 | 12 | 12 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 5 | 6 | 6 | 6 | 5 |
| ERGIC3 | yes | 12 | 12 | 11 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 5 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 12 | 12 | 10 | 10 |
| CDC25B | yes | 15 | 14 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 15 | 15 | 16 | 15 | 15 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
