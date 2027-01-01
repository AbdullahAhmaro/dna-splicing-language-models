# Leak check of V4, scored again for 3 runs

_Made by `scripts/35_leak_rescore.py` on 2027-01-01T09:35 UTC; every number is in `leak_rescore.json`. No alignment was made again: the flagged genes are read from `results/v4_leak/leak.json` (step 27, strict rule: identity ≥ 0.8, coverage ≥ 0.8)._

The 12 flagged test genes: DHFR2, FRG2C, GGTLC1, HNRNPCL1, HNRNPCL2, HNRNPCL3, OR4F5, POTED, RPSA, TMA7, TPTE, ZC3H11B.

Top-k from each run's saved gene report (`results/<run>_genes/genes.json`), with step 22's `pooled()` (95% interval over genes):

| run | genes | donors: all | not flagged | flagged alone | change | acceptors: all | not flagged | flagged alone | change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_500m_lora6000` | 3,534 + 12 | 0.9625 | 0.9625 (0.9604–0.9646) | 54/57 = 0.9474 | +0.0000 | 0.9628 | 0.9627 (0.9605–0.9648) | 56/57 = 0.9825 | -0.0001 |
| `v3_500m_lora6000_s1` | 3,534 + 12 | 0.9611 | 0.9611 (0.959–0.9632) | 53/57 = 0.9298 | +0.0000 | 0.9647 | 0.9647 (0.9626–0.9667) | 56/57 = 0.9825 | +0.0000 |
| `v3_500m_lora6000_s2` | 3,534 + 12 | 0.9616 | 0.9616 (0.9594–0.9637) | 55/57 = 0.9649 | +0.0000 | 0.9648 | 0.9647 (0.9626–0.9667) | 56/57 = 0.9825 | -0.0001 |
| **mean of the runs** | 3,534 + 12 | 0.9617 | 0.9617 (0.9598–0.9637) | 54/57 = 0.9474 | +0.0000 | 0.9641 | 0.9641 (0.962–0.9659) | 56/57 = 0.9825 | +0.0000 |

"Change" = top-k without the flagged genes minus top-k on all test genes. The mean of the runs averages, for every gene, the runs' hits (as step 24 does for `a+b+c`).
