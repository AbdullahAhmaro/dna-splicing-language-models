# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-05T09:21 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-50m-multi-species/per_position_tiled6000_80_20/e3_full6000/head.pt`, epoch 11 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 33,390 | 0.9249 | 0.9221–0.9277 | 36,103 | 33,372 | 0.9244 | 0.9214–0.9272 |
| chr20 + chr21 | 660 | 6,190 | 5,737 | 0.9268 | 0.9202–0.933 | 6,190 | 5,738 | 0.927 | 0.9201–0.9338 |
| chr1 | 1,891 | 18,952 | 17,542 | 0.9256 | 0.9215–0.9295 | 18,952 | 17,513 | 0.9241 | 0.9198–0.928 |
| chr3 | 995 | 10,961 | 10,111 | 0.9225 | 0.9173–0.9277 | 10,961 | 10,121 | 0.9234 | 0.9182–0.9285 |
| chr20 | 502 | 4,433 | 4,116 | 0.9285 | 0.9206–0.9362 | 4,433 | 4,117 | 0.9287 | 0.9209–0.9363 |
| chr21 | 158 | 1,757 | 1,621 | 0.9226 | 0.9112–0.9335 | 1,757 | 1,621 | 0.9226 | 0.9093–0.9348 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.8973 | 0.8722–0.9201 | 0.9163 | 0.8946–0.9373 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9223 | 0.9164–0.9278 | 0.9234 | 0.9181–0.9286 |
| 25-100 kb | 1,302 | 0.9311 | 0.9272–0.935 | 0.9294 | 0.9251–0.9334 |
| 100 kb and over | 537 | 0.9195 | 0.9138–0.9247 | 0.9183 | 0.9128–0.9239 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,731 | 1 | 959 | 339 | 1,116 | 275 | 41 |
| donor | 2,713 | 2 | 1,001 | 295 | 992 | 361 | 62 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,731 | 718 | 751 | 1,262 | 45 |
| donor | 2,713 | 698 | 622 | 1,393 | 106 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 4 | 4 | 5 | 4 | 4 |
| BPIFA1 | yes | 8 | 7 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 12 | 13 | 12 | 12 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 5 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 11 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 4 | 4 | 6 | 5 | 4 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 9 | 9 |
| CDC25B | yes | 15 | 15 | 14 | 15 | 15 | 14 |
| ZNF512B | yes | 16 | 15 | 16 | 16 | 15 | 15 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
