# Per-position model on all MANE genes of the test chromosomes

_Made by `scripts/22_per_position_genes.py` on 2026-12-07T21:55 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/v3_500m_unet6000_s2/head.pt`, epoch 3 (kept by step 21, not retrained). 3,546 genes scored, 73,949 windows of 6,000 bases (every 3,000 bases; each base from the window where it is most central). Skipped: 7 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 33,791 | 0.936 | 0.9294–0.9417 | 36,103 | 33,519 | 0.9284 | 0.9237–0.9324 |
| chr20 + chr21 | 660 | 6,190 | 5,838 | 0.9431 | 0.936–0.9494 | 6,190 | 5,759 | 0.9304 | 0.9231–0.9374 |
| chr1 | 1,891 | 18,952 | 17,649 | 0.9312 | 0.9196–0.9408 | 18,952 | 17,569 | 0.927 | 0.9188–0.9342 |
| chr3 | 995 | 10,961 | 10,304 | 0.9401 | 0.9345–0.9455 | 10,961 | 10,191 | 0.9298 | 0.9237–0.9356 |
| chr20 | 502 | 4,433 | 4,202 | 0.9479 | 0.94–0.9553 | 4,433 | 4,136 | 0.933 | 0.9251–0.9409 |
| chr21 | 158 | 1,757 | 1,636 | 0.9311 | 0.9174–0.9431 | 1,757 | 1,623 | 0.9237 | 0.9081–0.9375 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 271 | 0.9352 | 0.9127–0.954 | 0.9305 | 0.9078–0.9498 |
| 4-25 kb (as the 15 genes) | 1,436 | 0.9452 | 0.94–0.9505 | 0.9355 | 0.9303–0.9411 |
| 25-100 kb | 1,302 | 0.9374 | 0.9267–0.9462 | 0.9318 | 0.9245–0.9386 |
| 100 kb and over | 537 | 0.9264 | 0.9113–0.9371 | 0.9177 | 0.9074–0.9263 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,584 | 14 | 743 | 211 | 942 | 175 | 499 |
| donor | 2,312 | 27 | 727 | 169 | 838 | 250 | 301 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 2,584 | 1,396 | 445 | 743 | 42 |
| donor | 2,312 | 1,310 | 347 | 655 | 75 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all test genes | 3,546 | 0.936 | 0.956 (0.9496–0.9616) | 0.9284 | 0.9489 (0.9443–0.953) |
| chr20 + chr21 | 660 | 0.9431 | 0.9614 (0.9557–0.967) | 0.9304 | 0.9519 (0.9456–0.9579) |
| chr1 | 1,891 | 0.9312 | 0.9524 (0.9412–0.9621) | 0.927 | 0.9484 (0.9403–0.9551) |
| chr3 | 995 | 0.9401 | 0.9591 (0.9546–0.9634) | 0.9298 | 0.9482 (0.9429–0.9534) |
| chr20 | 502 | 0.9479 | 0.965 (0.9585–0.971) | 0.933 | 0.9562 (0.949–0.9627) |
| chr21 | 158 | 0.9311 | 0.9522 (0.9398–0.9632) | 0.9237 | 0.9408 (0.9272–0.9538) |

## The earlier 15 genes, scored here with their MANE transcript

| gene | same transcript as before | donors k | now | step 21 | acceptors k | now | step 21 |
|---|:-:|---:|---:|---:|---:|---:|---:|
| MMP9 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| SOD1 | yes | 4 | 4 | 4 | 4 | 4 | 4 |
| PCNA | yes | 5 | 5 | 5 | 5 | 5 | 5 |
| HMGN1 | yes | 5 | 5 | 4 | 5 | 5 | 5 |
| BPIFA1 | yes | 8 | 8 | 7 | 8 | 7 | 7 |
| CPXM1 | yes | 13 | 13 | 13 | 13 | 12 | 13 |
| WFDC2 | yes | 3 | 3 | 3 | 3 | 3 | 3 |
| CFAP410 | yes | 6 | 5 | 5 | 6 | 6 | 6 |
| ERGIC3 | yes | 12 | 12 | 12 | 12 | 12 | 12 |
| YTHDF1 | yes | 4 | 4 | 4 | 4 | 3 | 3 |
| MTG2 | yes | 6 | 6 | 6 | 6 | 5 | 5 |
| TMPRSS3 | yes | 12 | 11 | 11 | 12 | 11 | 10 |
| CDC25B | yes | 15 | 15 | 15 | 15 | 15 | 15 |
| ZNF512B | yes | 16 | 16 | 16 | 16 | 16 | 15 |
| OGFR | yes | 6 | 6 | 6 | 6 | 6 | 6 |
