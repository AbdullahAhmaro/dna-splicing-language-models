# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-09T01:35 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_lora6000_s1/head.pt`, epoch 5 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,698 | 0.9611 | 0.9589–0.9631 | 36,103 | 34,830 | 0.9647 | 0.9627–0.9668 |
| chr20 + chr21 | 660 | 6,190 | 5,974 | 0.9651 | 0.9604–0.9697 | 6,190 | 5,960 | 0.9628 | 0.9578–0.9676 |
| chr1 | 1,891 | 18,952 | 18,207 | 0.9607 | 0.9577–0.9636 | 18,952 | 18,298 | 0.9655 | 0.9627–0.9682 |
| chr3 | 995 | 10,961 | 10,517 | 0.9595 | 0.9555–0.9633 | 10,961 | 10,572 | 0.9645 | 0.9606–0.9681 |
| chr20 | 502 | 4,433 | 4,288 | 0.9673 | 0.9613–0.9726 | 4,433 | 4,267 | 0.9626 | 0.9564–0.9684 |
| chr21 | 158 | 1,757 | 1,686 | 0.9596 | 0.9498–0.968 | 1,757 | 1,693 | 0.9636 | 0.9538–0.9725 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9589 | 0.9427–0.9734 | 0.9668 | 0.9521–0.9807 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9623 | 0.958–0.966 | 0.9613 | 0.9569–0.9653 |
| 25-100 kb | 1,302 | 0.9646 | 0.9615–0.9676 | 0.9686 | 0.9656–0.9716 |
| 100 kb and over | 537 | 0.9551 | 0.9512–0.9592 | 0.9619 | 0.9582–0.9655 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 1,273 | 2 | 630 | 113 | 434 | 83 | 11 |
| donor | 1,405 | 0 | 741 | 87 | 416 | 139 | 22 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 1,273 | 389 | 357 | 527 | 46 |
| donor | 1,405 | 294 | 354 | 757 | 61 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9611 | 0.9816 (0.9801–0.983) | 0.9647 | 0.9822 (0.9807–0.9836) |
| chr20 + chr21 | 660 | 0.9651 | 0.9832 (0.9798–0.9865) | 0.9628 | 0.9816 (0.9779–0.9849) |
| chr1 | 1,891 | 0.9607 | 0.9815 (0.9793–0.9836) | 0.9655 | 0.9832 (0.9812–0.9851) |
| chr3 | 995 | 0.9595 | 0.9809 (0.9781–0.9836) | 0.9645 | 0.9807 (0.9779–0.9834) |
| chr20 | 502 | 0.9673 | 0.9835 (0.9796–0.987) | 0.9626 | 0.982 (0.9778–0.9857) |
| chr21 | 158 | 0.9596 | 0.9824 (0.9758–0.9879) | 0.9636 | 0.9806 (0.9736–0.9869) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 8 | 8 | 8 | 8 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 12 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 6 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| MTG2 | yes | 6 | 5 | 5 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 11 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 16 | 15 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
