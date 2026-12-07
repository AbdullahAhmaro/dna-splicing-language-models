# Can the results be trusted? Five checks (week of 7 Dec 2026)

_Draft: V2 and V3 are still running on the cluster. Every number comes from the file named next
to it; how each check was made is in `docs/EXPERIMENTS.md`, "Verification"._

The result being checked: **E4, NT-v2-500M fine-tuned** (`e4_500m_full6000`) finds **95.3% of
donors and 95.6% of acceptors** (top-k) on all 3,546 MANE test genes of chr1, 3, 20 and 21.

| check | question | answer | source |
|---|---|---|---|
| V1 | How does the published SpliceAI do on the same genes, with the same scoring? | SpliceAI 0.928 / 0.930. Our best is ahead by **+0.025 / +0.027** (paired, 95% interval +0.022 to +0.027 / +0.024 to +0.029), and by +0.026 / +0.028 on chr1 + chr3, which SpliceAI never saw. | `v1_spliceai_genes/`, `compare/` |
| V2 | LoRA instead of full fine-tuning on NT-v2-500M? | _running_ | |
| V3 | Is the best result stable over training seeds? | _running_ | |
| V4 | Are some test genes near-copies of training genes? | **12 of 3,546** (known paralog pairs). Without them: 0.9531 / 0.9563, unchanged. They are not easier for the model. | `v4_leak/` |
| V5 | How many wrong picks are real sites of another transcript? | **47% / 48%** of them (789 / 755). Counting those: **0.975 / 0.977**. SpliceAI the same way: 0.962 / 0.967, so we are still ahead by +0.013 / +0.011. A new scan of the saved model gives the saved report exactly. | `v5_e4_500m_full6000_genes/` |

What each check shows:

- **V1.** Our best model beats SpliceAI on these genes, also on the chromosomes SpliceAI never
  trained on. Part of the gap comes from the labels: the test asks for the MANE transcript's
  sites, which our model learned and SpliceAI did not (see V5).
- **V2.** _running._
- **V3.** _running._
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
2. **The 95% intervals cover the choice of genes, not training randomness.** Each run was trained
   once. Small differences between runs, e.g. full against LoRA fine-tuning on 50M (+0.004 /
   +0.002) or the 500M against the 2.5B with LoRA (+0.003 / +0.009), may be inside the seed-to-seed
   spread. V3 measures that spread.
3. **A fine-tuning run cannot be repeated bit for bit** on the GPU without `--deterministic`
   (found while checking the config files, 7 Dec): two runs of the same command give slightly
   different numbers. Fine for the conclusions, but a rerun will not match to the last digit.
4. **SpliceAI was trained on two of our test chromosomes** (chr20, chr21) and on other labels
   (GENCODE canonical transcripts, GRCh37). The fair comparisons are chr1 + chr3 and the
   any-transcript score (V5); both still favour our best model.
