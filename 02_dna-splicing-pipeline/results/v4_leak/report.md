# V4: test genes that are near-copies of training genes

_Made by `scripts/27_leak_check.py` on 2026-12-07T17:06 UTC; every number is in `leak.json`, the genes in `flagged_genes.tsv`._

minimap2 2.31-r1302 (map-ont, -c (base-level alignment)), MMseqs2 20.ae60e on the mRNAs. 3,546 test transcripts against 13,419 training transcripts (MANE, chromosomes chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr22, chrX, chrY). Flagged: one alignment covers at least 80% of the test sequence at 80% identity or more.

| rule | mRNA, minimap2 (paralogs) | mRNA, MMseqs2 | region with introns (near-duplicates) | any |
|---|---:|---:|---:|---:|
| identity ≥ 0.8, coverage ≥ 0.8 | 12 | 12 | 7 | 12 |
| identity ≥ 0.8, coverage ≥ 0.5 | 23 | 22 | 15 | 30 |

Top-k without the flagged genes (strict rule, any of the three):

| run | genes | donors: all | not flagged | flagged | acceptors: all | not flagged | flagged |
|---|---|---:|---:|---:|---:|---:|---:|
| `e4_500m_full6000` | 3,534 + 12 | 0.9531 | 0.9531 (0.9507–0.9554) | 0.9474 | 0.9563 | 0.9563 (0.9541–0.9585) | 0.9649 |
| `e4_500m_unet6000` | 3,534 + 12 | 0.9425 | 0.9426 (0.9391–0.9461) | 0.8772 | 0.9404 | 0.9406 (0.9371–0.9438) | 0.8421 |
| `e3_full6000` | 3,534 + 12 | 0.9249 | 0.925 (0.9222–0.9278) | 0.8596 | 0.9244 | 0.9243 (0.9214–0.9272) | 0.9649 |
| `e3_lora6000` | 3,534 + 12 | 0.921 | 0.9211 (0.9183–0.9239) | 0.8772 | 0.922 | 0.922 (0.9191–0.9249) | 0.9298 |
| `e2_unet6000` | 3,534 + 12 | 0.861 | 0.8611 (0.8576–0.865) | 0.7719 | 0.8627 | 0.8627 (0.8588–0.8666) | 0.8421 |
| `per_position` | 3,534 + 12 | 0.5083 | 0.5083 (0.5015–0.5157) | 0.5439 | 0.4208 | 0.4209 (0.4139–0.4279) | 0.3684 |
