# V3: three training seeds per recipe

_Made by `scripts/28_seed_summary.py` on 2026-12-09T20:03 UTC; every number is in `seeds.json`. Top-k on all 3,546 test genes; seed 0 = the original run._

| recipe | score | seed 0 | seed 1 | seed 2 | mean | SD | range |
|---|---|---:|---:|---:|---:|---:|---|
| NT-v2-500M, full fine-tuning | MANE sites, donors | 0.9531 | 0.953 | 0.9576 | **0.9545** | 0.0026 | 0.953–0.9576 |
| NT-v2-500M, full fine-tuning | MANE sites, acceptors | 0.9563 | 0.9529 | 0.9572 | **0.9554** | 0.0023 | 0.9529–0.9572 |
| NT-v2-500M, full fine-tuning | any GENCODE transcript, donors | 0.9749 | 0.9746 | 0.9783 | **0.9759** | 0.002 | 0.9746–0.9783 |
| NT-v2-500M, full fine-tuning | any GENCODE transcript, acceptors | 0.9772 | 0.9738 | 0.9778 | **0.9763** | 0.0021 | 0.9738–0.9778 |
| NT-v2-500M, LoRA | MANE sites, donors | 0.9625 | 0.9611 | 0.9616 | **0.9617** | 0.0007 | 0.9611–0.9625 |
| NT-v2-500M, LoRA | MANE sites, acceptors | 0.9628 | 0.9647 | 0.9648 | **0.9641** | 0.0011 | 0.9628–0.9648 |
| NT-v2-500M, LoRA | any GENCODE transcript, donors | 0.9815 | 0.9816 | 0.9818 | **0.9816** | 0.0001 | 0.9815–0.9818 |
| NT-v2-500M, LoRA | any GENCODE transcript, acceptors | 0.9816 | 0.9822 | 0.9831 | **0.9823** | 0.0008 | 0.9816–0.9831 |
| NT-v2-500M frozen + U-Net (stage 1) | MANE sites, donors | 0.9425 | 0.9474 | 0.936 | **0.942** | 0.0057 | 0.936–0.9474 |
| NT-v2-500M frozen + U-Net (stage 1) | MANE sites, acceptors | 0.9404 | 0.9396 | 0.9284 | **0.9361** | 0.0067 | 0.9284–0.9404 |

Comparisons with the seed mean (per gene, the hits of the three seeds averaged; 95% interval from 2,000 paired bootstrap samples of genes):

| B − A | score | genes | donors | 95% | acceptors | 95% |
|---|---|---|---:|---|---:|---|
| LoRA (3-seed mean) − full fine-tuning (3-seed mean) | MANE sites | all test genes (3,546) | +0.0072 | +0.0061 to +0.0083 | +0.0087 | +0.0077 to +0.0097 |
| LoRA (3-seed mean) − full fine-tuning (3-seed mean) | MANE sites | chr1 + chr3 (2,886) | +0.0073 | +0.0061 to +0.0085 | +0.0087 | +0.0076 to +0.0099 |
| LoRA (3-seed mean) − full fine-tuning (3-seed mean) | any GENCODE transcript | all test genes (3,546) | +0.0057 | +0.0048 to +0.0067 | +0.0060 | +0.0052 to +0.0069 |
| LoRA (3-seed mean) − full fine-tuning (3-seed mean) | any GENCODE transcript | chr1 + chr3 (2,886) | +0.0058 | +0.0047 to +0.0068 | +0.0060 | +0.0050 to +0.0069 |
| LoRA (3-seed mean) − SpliceAI | MANE sites | all test genes (3,546) | +0.0333 | +0.0311 to +0.0357 | +0.0346 | +0.0322 to +0.0370 |
| LoRA (3-seed mean) − SpliceAI | MANE sites | chr1 + chr3 (2,886) | +0.0342 | +0.0314 to +0.0369 | +0.0355 | +0.0330 to +0.0382 |
| LoRA (3-seed mean) − SpliceAI | any GENCODE transcript | all test genes (3,546) | +0.0202 | +0.0183 to +0.0222 | +0.0157 | +0.0136 to +0.0177 |
| LoRA (3-seed mean) − SpliceAI | any GENCODE transcript | chr1 + chr3 (2,886) | +0.0216 | +0.0192 to +0.0239 | +0.0168 | +0.0146 to +0.0191 |
| full fine-tuning (3-seed mean) − SpliceAI | MANE sites | all test genes (3,546) | +0.0261 | +0.0238 to +0.0286 | +0.0260 | +0.0237 to +0.0283 |
| full fine-tuning (3-seed mean) − SpliceAI | MANE sites | chr1 + chr3 (2,886) | +0.0269 | +0.0241 to +0.0296 | +0.0268 | +0.0244 to +0.0294 |
| full fine-tuning (3-seed mean) − SpliceAI | any GENCODE transcript | all test genes (3,546) | +0.0144 | +0.0125 to +0.0166 | +0.0097 | +0.0077 to +0.0116 |
| full fine-tuning (3-seed mean) − SpliceAI | any GENCODE transcript | chr1 + chr3 (2,886) | +0.0158 | +0.0133 to +0.0183 | +0.0108 | +0.0087 to +0.0130 |
