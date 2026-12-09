# Can the results be trusted? Five checks (7–9 Dec 2026)

_Every number comes from the file named next to it (in `results/`); how each check was made is in
`docs/EXPERIMENTS.md`, "Verification". Top-k on all 3,546 MANE test genes of chr1, 3, 20 and 21,
donors / acceptors._

**Final model: NT-v2-500M with LoRA** (6,000-letter windows, U-Net head). Over three training
seeds it finds **96.2% of donors and 96.4% of acceptors** (mean; the seeds differ by at most 0.14
and 0.20 points). The result shown on 7 Dec (full fine-tuning, one run: 95.3% / 95.6%) holds up
and is beaten by LoRA.

| check | question | result | source |
|---|---|---|---|
| V1 | How does the published SpliceAI do on the same genes, with the same scoring? | SpliceAI **0.928 / 0.930** (on chr1 + chr3, which it never trained on: 0.927 / 0.929). Our final model is ahead by **+0.033 / +0.035** (3-seed mean, paired 95% interval +0.031 to +0.036 / +0.032 to +0.037), and by +0.034 / +0.036 on chr1 + chr3. | `v1_spliceai_genes/`, `v3_seeds/` |
| V2 | LoRA instead of full fine-tuning on NT-v2-500M? | LoRA **0.9625 / 0.9628** against 0.9531 / 0.9563: **+0.009 / +0.007** (paired, +0.008 to +0.011 / +0.005 to +0.008). Better for every seed (below). | `v2_500m_lora6000_genes/`, `compare/` |
| V3 | Do the results hold over training seeds? | Full fine-tuning, 3 seeds: **0.9545 / 0.9554** (SD 0.0026 / 0.0023). LoRA, 3 seeds: **0.9617 / 0.9641** (SD 0.0007 / 0.0011). LoRA beats full in each seed (+0.0040 to +0.0094 donors, +0.0065 to +0.0119 acceptors, every paired interval above 0), +0.007 / +0.009 on the means. | `v3_seeds/`, `compare/` |
| V4 | Are some test genes near-copies of training genes? | **12 of 3,546** (known paralog pairs, e.g. POTED / POTEC). Without them: 0.9531 / 0.9563, unchanged. The model does not score higher on them. | `v4_leak/` |
| V5 | How many wrong picks are real sites of another transcript? | About **half** (789 of 1,695 donors, 755 of 1,578 acceptors, seed 0 full). If they count as correct: final model **0.982 / 0.982** (3 seeds), SpliceAI 0.962 / 0.967, still +0.020 / +0.016. Scanning the saved best model again gives its saved report exactly. | `v5_e4_500m_full6000_genes/`, `v3_seeds/` |

What each check shows:

- **V1.** Our model beats the standard splice-site model on these genes, also on the chromosomes
  SpliceAI never saw; about half of the gap comes from the labels (we test on MANE sites, which
  our model learned and SpliceAI did not), the other half remains (V5).
- **V2.** On the 500M, LoRA (1% of the weights train) beats full fine-tuning, so the advisor's
  preference is also the better choice.
- **V3.** Repeating a run with another seed moves its score by up to about 0.005, so only
  differences larger than that count; LoRA's lead is larger and holds in every seed, and LoRA
  varies least.
- **V4.** Almost no test gene copies a training gene, and removing those that do changes nothing,
  so the score is not memory.
- **V5.** Half of the remaining "mistakes" are real splice sites of another transcript, and the
  saved model reproduces its saved report value for value; the stricter MANE-only score stays the
  main number.

## Things to be careful about

These do not make the results wrong, but they matter when the numbers are shown to others.

1. **The models were chosen on the test genes.** The ladder kept the best of 12 runs by their test
   score, and LoRA (V2) was also judged on the test genes, so the best numbers are a little
   optimistic. LoRA's lead is the same on chr1 + chr3 alone (+0.007 / +0.009) and in all three
   seeds, so it is not a lucky pick.
2. **The 95% intervals cover the choice of genes, not training randomness.** Two runs of one recipe
   can differ by about 0.005 (V3), more than these intervals show. Small differences between
   single runs in the ladder cannot be called real: e.g. on 50M the ladder kept full fine-tuning
   over LoRA for +0.004 / +0.002, and on the 500M three seeds show the opposite.
3. **A fine-tuning run cannot be repeated bit for bit** on the GPU without `--deterministic`
   (found on 7 Dec): a rerun gives slightly different numbers, within the seed spread.
4. **The frozen stage can break down.** With seed 2, stage 1 had a sudden loss spike at epoch 4
   (training loss 0.0003 → 0.061), and early stopping kept epoch 3. It trains without gradient
   clipping (fine-tuning has it). Both stage-2 runs from that head still reached normal scores.
   Worth adding clipping before more runs.
5. **SpliceAI was trained on two of our test chromosomes** (chr20, chr21) and on other labels
   (GENCODE canonical transcripts, GRCh37). The fair comparisons are chr1 + chr3 and the
   any-transcript score (V5); both still favour our model. (SpliceAI's training chromosomes are
   taken from OpenSpliceAI's code, which follows SpliceAI; we could not read the paper itself.)
