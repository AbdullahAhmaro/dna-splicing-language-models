# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-06T05:51 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-2.5b-multi-species/per_position_tiled6000_80_20/e4_2b5_unet5994/head.pt`, epoch 12 (kept by step 21, not retrained). 3,546 genes scored, 74,012 windows of 5,994 bases (every 2,997 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 33,798 | 0.9362 | 0.9334–0.9389 | 36,103 | 33,632 | 0.9316 | 0.9287–0.9343 |
| chr20 + chr21 | 660 | 6,190 | 5,801 | 0.9372 | 0.9308–0.9432 | 6,190 | 5,775 | 0.933 | 0.9268–0.9391 |
| chr1 | 1,891 | 18,952 | 17,758 | 0.937 | 0.9331–0.9407 | 18,952 | 17,656 | 0.9316 | 0.9276–0.9354 |
| chr3 | 995 | 10,961 | 10,239 | 0.9341 | 0.9286–0.9392 | 10,961 | 10,201 | 0.9307 | 0.9256–0.9355 |
| chr20 | 502 | 4,433 | 4,168 | 0.9402 | 0.9325–0.9476 | 4,433 | 4,140 | 0.9339 | 0.9264–0.9413 |
| chr21 | 158 | 1,757 | 1,633 | 0.9294 | 0.9171–0.9403 | 1,757 | 1,635 | 0.9306 | 0.9186–0.9422 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9021 | 0.8786–0.9245 | 0.9273 | 0.9045–0.948 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9365 | 0.9311–0.9416 | 0.9295 | 0.9238–0.9353 |
| 25-100 kb | 1,302 | 0.94 | 0.9358–0.9441 | 0.9358 | 0.9316–0.9397 |
| 100 kb and over | 537 | 0.9323 | 0.927–0.9378 | 0.9274 | 0.9217–0.9325 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,471 | 0 | 814 | 331 | 971 | 275 | 80 |
| donor | 2,305 | 2 | 846 | 221 | 752 | 345 | 139 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,471 | 930 | 705 | 836 | 44 |
| donor | 2,305 | 723 | 667 | 915 | 92 |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 4 | 5 | 4 | 4 |
| BPIFA1 | yes | 8 | 8 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 12 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 6 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 5 | 5 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 10 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 14 | 15 |
| ZNF512B | yes | 16 | 15 | 15 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
