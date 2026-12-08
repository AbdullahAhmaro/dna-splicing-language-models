# Can the results be trusted? Five checks (week of 7 Dec 2026)

_Draft of 8 Dec: V3 is still running (seed 1's fine-tuning). Every number comes from the file
named next to it; how each check was made is in `docs/EXPERIMENTS.md`, "Verification"._

The result being checked: **E4, NT-v2-500M fine-tuned** (`e4_500m_full6000`) finds **95.3% of
donors and 95.6% of acceptors** (top-k) on all 3,546 MANE test genes of chr1, 3, 20 and 21.

| check | question | answer | source |
|---|---|---|---|
| V1 | How does the published SpliceAI do on the same genes, with the same scoring? | SpliceAI 0.928 / 0.930. Our best is ahead by **+0.025 / +0.027** (paired, 95% interval +0.022 to +0.027 / +0.024 to +0.029), and by +0.026 / +0.028 on chr1 + chr3, which SpliceAI never saw. | `v1_spliceai_genes/`, `compare/` |
| V2 | LoRA instead of full fine-tuning on NT-v2-500M? | LoRA is **better**: **0.9625 / 0.9628**, +0.009 / +0.007 over the best run (paired, +0.0075 to +0.0113 / +0.0048 to +0.0082), +0.005 / +0.006 over full fine-tuning with seed 2. One LoRA run so far. | `v2_500m_lora6000_genes/`, `compare/` |
| V3 | Is the best result stable over training seeds? | Full fine-tuning with seed 2: 0.9576 / 0.9572, +0.0045 / +0.0009 against seed 0. So two runs of one recipe differ by about **0.005**. Seed 1 still running. One stage-1 run (seed 2) broke down for a while and stopped early. | `v3_500m_*`, `compare/` |
| V4 | Are some test genes near-copies of training genes? | **12 of 3,546** (known paralog pairs). Without them: 0.9531 / 0.9563, unchanged. They are not easier for the model. | `v4_leak/` |
| V5 | How many wrong picks are real sites of another transcript? | **47% / 48%** of them (789 / 755). Counting those: **0.975 / 0.977**. SpliceAI the same way: 0.962 / 0.967, so we are still ahead by +0.013 / +0.011. A new scan of the saved model gives the saved report exactly. | `v5_e4_500m_full6000_genes/` |

What each check shows:

- **V1.** Our best model beats SpliceAI on these genes, also on the chromosomes SpliceAI never
  trained on. Part of the gap comes from the labels: the test asks for the MANE transcript's
  sites, which our model learned and SpliceAI did not (see V5).
- **V2.** On the 500M, LoRA (1% of the weights train) beats full fine-tuning, so the advisor's
  preference is also the better choice here; it is the highest score so far.
- **V3.** Training randomness moves a result by about 0.005, more than the gene intervals show;
  the big steps of the ladder are far larger, but differences under about 0.005 need more than
  one run to be trusted.
- **V4.** Almost no test gene copies a training gene, and removing those that do changes nothing,
  so the score is not memory.
- **V5.** About half of the remaining "mistakes" are real splice sites of another transcript; the
  stricter MANE-only score stays the main number. Re-scanning the saved model reproduces the
  saved report value for value.

## Things to be careful about

These do not make the results wrong, but they matter when the numbers are shown to others.

1. **The best run was picked on the test genes.** The ladder compared 12 runs on the same test
   set and kept the best. Picking the best of several on the test set makes its score a little
   optimistic. The big steps of the ladder (+0.17 for the U-Net head, +0.06 for fine-tuning) are
   far larger than this; the small ones are not (see the next point).
2. **The 95% intervals cover the choice of genes, not training randomness.** Each ladder run was
   trained once. V3 shows that the same recipe with another seed moves top-k by about 0.005
   (donors +0.0045, outside the gene interval). So small differences between runs, e.g. full
   against LoRA on 50M (+0.004 / +0.002) or the 500M against the 2.5B with LoRA (+0.003 donors),
   cannot be called real. One of them already turned around: on the 500M, LoRA beats full (V2).
3. **A fine-tuning run cannot be repeated bit for bit** on the GPU without `--deterministic`
   (found while checking the config files, 7 Dec): two runs of the same command give slightly
   different numbers. Fine for the conclusions, but a rerun will not match to the last digit.
4. **The frozen stage can break down.** With seed 2, stage 1 had a sudden loss spike at epoch 4
   (training loss 0.0003 → 0.061) and early stopping kept epoch 3. It trains without gradient
   clipping (fine-tuning has it). Not changed here; worth adding before more runs.
5. **SpliceAI was trained on two of our test chromosomes** (chr20, chr21) and on other labels
   (GENCODE canonical transcripts, GRCh37). The fair comparisons are chr1 + chr3 and the
   any-transcript score (V5); both still favour our best model.
