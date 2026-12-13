# Improving the final model: what helped (from 11 Dec 2026)

_Draft: I3 again, I5 and I6 are running. Every variant is chosen on the **validation genes**
(chr2, 1,175 genes); the test genes are scored only for the final pick. Details:
`docs/EXPERIMENTS.md`, "Improvements"._

Starting point: NT-v2-500M + LoRA + U-Net head, 6,000-letter windows (0.962 / 0.964 on the test
genes, mean of 3 seeds). A change **helped** only if its paired gain on chr2 is at least 0.005
(the seed noise) with both 95% intervals above 0; **worse** if both intervals are below 0;
otherwise **no change**. Top-k donors / acceptors on chr2.

| item | change | chr2 top-k | paired difference (95%) | verdict |
|---|---|---|---|---|
| I1 | ensemble: the 3 seeds' probabilities averaged | 0.9681 / 0.9705 | +0.0062 (+0.0050 to +0.0076) / +0.0050 (+0.0039 to +0.0062), against the mean of 3 seeds | **helped** |
| I2 | token shifts: each gene read 6 times, shifted 1–5 letters, averaged | 0.9691 / 0.9710 (mean of 3 seeds) | +0.0072 (+0.0059 to +0.0085) / +0.0056 (+0.0043 to +0.0067) | **helped** |
| I2 | window offsets 0 and 1,500 | 0.9626 / 0.9666 (mean of 3 seeds) | +0.0007 / +0.0011 | no change |
| I1 + I2 | ensemble + both shifts | **0.9729 / 0.9740** | +0.0109 (+0.0093 to +0.0126) / +0.0085 (+0.0070 to +0.0101) | **helped** |
| I3 | 12,282-letter windows, first run | 0.9650 / 0.9655 | +0.0011 / +0.0001 | **confounded** (its stage 1 collapsed); running again |
| I4 | recipe: clipping in stage 1, warm-up + cosine, stage 1 up to 40 epochs | **0.9714 / 0.9712** | +0.0075 (+0.0052 to +0.0096) / +0.0059 (+0.0039 to +0.0080), against seed 0 | **helped**, now the default |
| I3 | 12,282-letter windows, on the I4 recipe | _running_ | | |
| I5 | head sees single letters, on the I4 recipe | _running_ | | |
| I6 | focal loss / class weights 1, 5, 5, on the I4 recipe | _running_ | | |

- **I1.** Averaging three trained models helps (+0.006 / +0.005), just above the bar.
- **I2.** Reading each gene with the tokens shifted by 1–5 letters helps as much as the ensemble,
  with no training; moving the windows by 1,500 letters does not help.
- **I1 + I2.** Together +0.011 / +0.009, the largest gain so far, at 18 reads per gene.
- **I3 (first run).** Its stage 1 broke down, so it says nothing about long windows yet.
- **I4.** The new training recipe helps (+0.008 / +0.006) and stage 1 no longer breaks down; it is
  the default from now on (one seed so far).
