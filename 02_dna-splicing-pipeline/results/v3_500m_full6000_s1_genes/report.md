# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-08T17:03 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_full6000_s1/head.pt`, epoch 3 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,407 | 0.953 | 0.9506–0.9553 | 36,103 | 34,402 | 0.9529 | 0.9506–0.9552 |
| chr20 + chr21 | 660 | 6,190 | 5,934 | 0.9586 | 0.9536–0.9634 | 6,190 | 5,896 | 0.9525 | 0.9467–0.958 |
| chr1 | 1,891 | 18,952 | 18,064 | 0.9531 | 0.9498–0.9563 | 18,952 | 18,072 | 0.9536 | 0.9503–0.9568 |
| chr3 | 995 | 10,961 | 10,409 | 0.9496 | 0.9451–0.9537 | 10,961 | 10,434 | 0.9519 | 0.9474–0.9562 |
| chr20 | 502 | 4,433 | 4,265 | 0.9621 | 0.9563–0.9679 | 4,433 | 4,229 | 0.954 | 0.9475–0.9606 |
| chr21 | 158 | 1,757 | 1,669 | 0.9499 | 0.9391–0.9595 | 1,757 | 1,667 | 0.9488 | 0.9363–0.9603 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9384 | 0.9192–0.9554 | 0.9573 | 0.9416–0.9726 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9538 | 0.9493–0.9582 | 0.9496 | 0.9447–0.954 |
| 25-100 kb | 1,302 | 0.9555 | 0.952–0.9589 | 0.9559 | 0.9521–0.9595 |
| 100 kb and over | 537 | 0.9496 | 0.9452–0.9538 | 0.951 | 0.9469–0.9554 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,701 | 0 | 756 | 196 | 569 | 140 | 40 |
| donor | 1,696 | 1 | 779 | 138 | 537 | 204 | 37 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,701 | 577 | 361 | 763 | 46 |
| donor | 1,696 | 470 | 414 | 812 | 59 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.953 | 0.9746 (0.9728–0.9762) | 0.9529 | 0.9738 (0.972–0.9756) |
| chr20 + chr21 | 660 | 0.9586 | 0.9753 (0.9712–0.9794) | 0.9525 | 0.9737 (0.9692–0.9782) |
| chr1 | 1,891 | 0.9531 | 0.9752 (0.9727–0.9774) | 0.9536 | 0.9753 (0.9728–0.9775) |
| chr3 | 995 | 0.9496 | 0.9731 (0.9699–0.9761) | 0.9519 | 0.9714 (0.9679–0.9747) |
| chr20 | 502 | 0.9621 | 0.9783 (0.974–0.9824) | 0.954 | 0.9765 (0.9718–0.981) |
| chr21 | 158 | 0.9499 | 0.9676 (0.9579–0.9755) | 0.9488 | 0.9664 (0.956–0.9759) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 6 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 11 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 5 | 6 | 6 | 5 | 6 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 11 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
