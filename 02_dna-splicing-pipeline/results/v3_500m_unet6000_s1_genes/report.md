# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-08T10:25 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_unet6000_s1/head.pt`, epoch 20 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 34,204 | 0.9474 | 0.9442–0.9505 | 36,103 | 33,922 | 0.9396 | 0.9355–0.9434 |
| chr20 + chr21 | 660 | 6,190 | 5,884 | 0.9506 | 0.9447–0.9563 | 6,190 | 5,820 | 0.9402 | 0.9337–0.9469 |
| chr1 | 1,891 | 18,952 | 17,940 | 0.9466 | 0.9418–0.9511 | 18,952 | 17,791 | 0.9387 | 0.9321–0.945 |
| chr3 | 995 | 10,961 | 10,380 | 0.947 | 0.9418–0.9519 | 10,961 | 10,311 | 0.9407 | 0.9349–0.946 |
| chr20 | 502 | 4,433 | 4,227 | 0.9535 | 0.9468–0.9603 | 4,433 | 4,180 | 0.9429 | 0.9354–0.9503 |
| chr21 | 158 | 1,757 | 1,657 | 0.9431 | 0.9311–0.9536 | 1,757 | 1,640 | 0.9334 | 0.9197–0.9467 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9494 | 0.9313–0.9655 | 0.9368 | 0.917–0.9552 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9498 | 0.9448–0.9547 | 0.9429 | 0.9374–0.9477 |
| 25-100 kb | 1,302 | 0.9506 | 0.9455–0.9553 | 0.9437 | 0.9374–0.9497 |
| 100 kb and over | 537 | 0.9407 | 0.9349–0.9465 | 0.9311 | 0.9214–0.9389 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,181 | 12 | 728 | 241 | 795 | 288 | 117 |
| donor | 1,899 | 0 | 732 | 119 | 725 | 217 | 106 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,181 | 1,096 | 471 | 614 | 44 |
| donor | 1,899 | 722 | 530 | 647 | 70 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.9474 | 0.9676 (0.9649–0.9702) | 0.9396 | 0.9597 (0.9556–0.9632) |
| chr20 + chr21 | 660 | 0.9506 | 0.9691 (0.9643–0.974) | 0.9402 | 0.9624 (0.9571–0.9675) |
| chr1 | 1,891 | 0.9466 | 0.9669 (0.9628–0.9709) | 0.9387 | 0.959 (0.9522–0.9646) |
| chr3 | 995 | 0.947 | 0.9682 (0.9639–0.972) | 0.9407 | 0.9595 (0.9546–0.964) |
| chr20 | 502 | 0.9535 | 0.9714 (0.9655–0.9767) | 0.9429 | 0.9653 (0.9592–0.9711) |
| chr21 | 158 | 0.9431 | 0.9636 (0.9536–0.9728) | 0.9334 | 0.955 (0.9435–0.9661) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 7 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 13 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 6 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 11 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 6 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 10 | 12 | 11 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 15 | 16 | 16 | 16 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
