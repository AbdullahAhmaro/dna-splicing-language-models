# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T15:40 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e2_mlp_big/head.pt`, epoch 25 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 24,779 | 0.6863 | 0.6809–0.6916 | 36,103 | 22,657 | 0.6276 | 0.6214–0.6336 |
| chr20 + chr21 | 660 | 6,190 | 4,310 | 0.6963 | 0.6839–0.7082 | 6,190 | 3,923 | 0.6338 | 0.62–0.6475 |
| chr1 | 1,891 | 18,952 | 13,165 | 0.6946 | 0.6867–0.7026 | 18,952 | 11,996 | 0.633 | 0.6235–0.6422 |
| chr3 | 995 | 10,961 | 7,304 | 0.6664 | 0.6551–0.6772 | 10,961 | 6,738 | 0.6147 | 0.6038–0.6251 |
| chr20 | 502 | 4,433 | 3,140 | 0.7083 | 0.6939–0.723 | 4,433 | 2,854 | 0.6438 | 0.6272–0.6595 |
| chr21 | 158 | 1,757 | 1,170 | 0.6659 | 0.643–0.6863 | 1,757 | 1,069 | 0.6084 | 0.5821–0.6347 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.6998 | 0.6672–0.7313 | 0.6556 | 0.62–0.6929 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.7293 | 0.7213–0.7373 | 0.6772 | 0.6682–0.686 |
| 25-100 kb | 1,302 | 0.6942 | 0.6863–0.7025 | 0.6325 | 0.6225–0.6416 |
| 100 kb and over | 537 | 0.639 | 0.6282–0.65 | 0.5781 | 0.5662–0.5896 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 13,446 | 47 | 1,659 | 3,147 | 6,932 | 1,582 | 79 |
| donor | 11,324 | 47 | 1,670 | 1,952 | 5,960 | 1,476 | 219 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 13,446 | 4,117 | 5,855 | 3,474 | 47 |
| donor | 11,324 | 2,924 | 4,848 | 3,552 | 236 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 11 | 11 | 12 | 10 | 11 |
| SOD1 | yes | 4 | 3 | 2 | 4 | 3 | 3 |
| PCNA | yes | 5 | 3 | 4 | 5 | 3 | 4 |
| HMGN1 | yes | 5 | 3 | 3 | 5 | 3 | 4 |
| BPIFA1 | yes | 8 | 6 | 6 | 8 | 4 | 6 |
| CPXM1 | yes | 13 | 10 | 10 | 13 | 8 | 11 |
| WFDC2 | yes | 3 | 2 | 3 | 3 | 2 | 2 |
| CFAP410 | yes | 6 | 4 | 4 | 6 | 5 | 4 |
| ERGIC3 | yes | 12 | 11 | 9 | 12 | 9 | 11 |
| YTHDF1 | yes | 4 | 3 | 3 | 4 | 1 | 1 |
| MTG2 | yes | 6 | 4 | 4 | 6 | 5 | 4 |
| TMPRSS3 | yes | 12 | 8 | 8 | 12 | 6 | 4 |
| CDC25B | yes | 15 | 10 | 12 | 15 | 10 | 10 |
| ZNF512B | yes | 16 | 11 | 13 | 16 | 12 | 11 |
| OGFR | yes | 6 | 6 | 6 | 6 | 4 | 5 |
