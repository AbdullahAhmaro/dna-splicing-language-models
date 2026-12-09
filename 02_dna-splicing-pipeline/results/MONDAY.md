# Per-position splice-site model: what changed this week

_Final: every run of the ladder finished by Sunday 6 Dec, 21:36. Every number comes from the
file named next to it; the full record of each run (settings, commands, jobs) is in
`docs/EXPERIMENTS.md`._

## After the checks (9 Dec 2026): the final numbers

The advisor asked to check the results before showing them to others. Five checks were made
(SpliceAI on the same genes, LoRA on the 500M, three training seeds, a leak check, every
GENCODE transcript); the summary is `results/VERIFICATION.md`, the details are in
`docs/EXPERIMENTS.md`, "Verification".

| model, all 3,546 test genes (top-k) | donors | acceptors | source |
|---|---:|---:|---|
| **NT-v2-500M + LoRA, mean of 3 seeds (final model)** | **0.962** (seeds 0.9611–0.9625) | **0.964** (seeds 0.9628–0.9648) | `v3_seeds/` |
| NT-v2-500M, all weights fine-tuned, mean of 3 seeds | 0.955 (0.9530–0.9576) | 0.955 (0.9529–0.9572) | `v3_seeds/` |
| the best run shown on 7 Dec (all weights fine-tuned, seed 0) | 0.953 | 0.956 | `e4_500m_full6000_genes/` |
| SpliceAI (published, 10,000-letter context), same genes and scoring | 0.928 | 0.930 | `v1_spliceai_genes/` |
| final model, when sites of any GENCODE transcript count | 0.982 | 0.982 | `v3_seeds/` |

- **LoRA beats full fine-tuning in every seed** (+0.007 / +0.009 on the means), with 1% of the
  weights training. So the final model is LoRA, the advisor's preference.
- **Ahead of SpliceAI by +0.033 / +0.035** (paired, interval above 0), also on chr1 + chr3, which
  SpliceAI never trained on (+0.034 / +0.036). About half of that gap is the labels: counting
  sites of any transcript, the lead is +0.020 / +0.016.
- **No leak**: only 12 of 3,546 test genes are near-copies of training genes; without them the
  score does not change.
- **Seeds**: two runs of one recipe differ by up to about 0.005, so differences between single
  runs below that are not reliable. The big steps of the ladder below are much larger.

## The best result (7 Dec; see the final numbers above)

**E4: NT-v2-500M fine-tuned (all its weights), 6,000-letter windows, U-Net head.**
On all 3,546 MANE test genes (chr1, 3, 20, 21) it finds **95.3% of donors and 95.6% of
acceptors** (top-k), up from 51% and 42% at the start of the week.
Source: `results/e4_500m_full6000_genes/report.md`. Both NT 2.5B runs scored lower (see the
ladder), so this stays the best. Every step of this model, with its shapes on one real window:
`docs/INPUT_OUTPUT.md`, section 4b.

## The ladder: one change per step

Top-k on all 3,546 test genes (k = the gene's true sites, 2-letter tolerance), with the 95%
interval from 2,000 bootstrap samples of genes; and hits on the earlier 15 genes (127 donors,
127 acceptors).

| step | what changed | donors | 95% | acceptors | 95% | 15 genes | verdict | source |
|---|---|---:|---|---:|---|---:|---|---|
| E0 | start: 600-letter windows, frozen NT-v2-50M, per-token MLP | 0.508 | 0.501–0.515 | 0.421 | 0.414–0.428 | 76 / 66 | baseline | `per_position_genes/` |
| E1 control | new data (whole genes, tiled), still 600 letters | 0.526 | 0.519–0.532 | 0.426 | 0.420–0.432 | 78 / 68 | small gain | `e1_ctx600_genes/` |
| E1b | 2,000 letters (1,998) | 0.647 | 0.641–0.652 | 0.588 | 0.582–0.594 | 88 / 76 | gain | `e1_ctx1998_genes/` |
| E1 | **6,000 letters** | 0.694 | 0.689–0.699 | 0.631 | 0.624–0.637 | 95 / 83 | big gain, kept | `e1_ctx6000_genes/` |
| E2 | **U-Net head** (sees ±250 letters of neighbours) | 0.861 | 0.857–0.865 | 0.863 | 0.859–0.867 | 111 / 115 | big gain, kept | `e2_unet6000_genes/` |
| E2 control | per-token MLP as big as the U-Net (no neighbours) | 0.686 | 0.681–0.692 | 0.628 | 0.621–0.634 | 98 / 91 | no gain over E1 | `e2_mlp_big_genes/` |
| E3 LoRA | fine-tune NT-v2-50M with LoRA, from E2 | 0.921 | 0.918–0.924 | 0.922 | 0.919–0.925 | 122 / 120 | gain | `e3_lora6000_genes/` |
| E3 full | **fine-tune all of NT-v2-50M**, from E2 | 0.925 | 0.922–0.928 | 0.924 | 0.921–0.927 | 118 / 117 | gain, kept | `e3_full6000_genes/` |
| E4 500M frozen | **NT-v2-500M** instead of 50M, frozen, E2's head and recipe | 0.943 | 0.939–0.946 | 0.940 | 0.937–0.944 | 123 / 122 | big gain, kept | `e4_500m_unet6000_genes/` |
| E4 500M fine-tuned | **fine-tune all of NT-v2-500M**, from E4 500M frozen | **0.953** | 0.951–0.955 | **0.956** | 0.954–0.959 | 122 / 123 | gain, kept (best) | `e4_500m_full6000_genes/` |
| E4 2.5B frozen | **NT 2.5B** instead of 50M, frozen, E2's head and recipe | 0.936 | 0.933–0.939 | 0.932 | 0.929–0.934 | 122 / 121 | worse than 500M frozen, not kept | `e4_2b5_unet5994_genes/` |
| E4 2.5B LoRA | fine-tune NT 2.5B with LoRA, from E4 2.5B frozen | 0.950 | 0.947–0.952 | 0.947 | 0.945–0.950 | 124 / 120 | worse than 500M fine-tuned, not kept | `e4_2b5_lora5994_genes/` |

Paired comparisons (both runs on the same genes, 95% interval of the difference; source
`results/compare/README.md`):
- **E2 control:** the big per-token MLP is no better than E1's small one (−0.008 donors, −0.003
  acceptors), while the U-Net beats the big MLP by +0.175 donors (+0.170 to +0.179) and +0.235
  acceptors (+0.230 to +0.241). So E2's gain comes from seeing the neighbours, not from size.
- **E3:** E3 full beats E2 by +0.064 donors (+0.061 to +0.067) and +0.062 acceptors (+0.059 to
  +0.065), and beats E3 LoRA by +0.0039 (+0.0017 to +0.0061) and +0.0024 (+0.0004 to +0.0046).
- **E4 500M frozen:** beats E2 by +0.0815 donors (+0.0773 to +0.0853) and +0.0777 acceptors
  (+0.0734 to +0.0817), and beats E3 full by +0.0177 (+0.0140 to +0.0209) and +0.0161 (+0.0118
  to +0.0193).
- **E4 500M fine-tuned:** beats the frozen 500M by +0.0105 donors (+0.0078 to +0.0134) and
  +0.0159 acceptors (+0.0129 to +0.0194), and beats E3 full by +0.0282 (+0.0258 to +0.0306) and
  +0.0319 (+0.0295 to +0.0342).
- **E4 2.5B frozen:** beats E2 by +0.0752 donors (+0.0721 to +0.0782) and +0.0689 acceptors
  (+0.0658 to +0.0721), but is below the frozen 500M by −0.0064 (−0.0093 to −0.0033) and
  −0.0089 (−0.0117 to −0.0057).
- **E4 2.5B LoRA:** beats the frozen 2.5B by +0.0137 donors (+0.0118 to +0.0158) and +0.0155
  acceptors (+0.0135 to +0.0175), but is below the fine-tuned 500M by −0.0032 (−0.0052 to
  −0.0011) and −0.0092 (−0.0112 to −0.0072).

## One example

![ZNF512B scored by E0, E2, E3 and E4](figures/gene_ZNF512B.png)

ZNF512B, a test gene on chr20 (13,227 letters, transcript start to end) with 16 donors and 16 acceptors
(`figures/gene_ZNF512B.png`, numbers in `figures/gene_ZNF512B.json`; made by
`scripts/23_gene_figure.py`). Each panel is one model's probability of "donor" (blue) and
"acceptor" (orange) at every letter. Triangles mark the true sites; crosses mark the model's
top-k picks that hit no true site.
- **E0** (start of the week) gives many medium peaks, most of them in the wrong places: it finds
  6 of 16 donors and 8 of 16 acceptors.
- **E2** (6,000 letters + U-Net) gives sharp peaks on almost every true site: 15 and 16.
- **E3** (50M fine-tuned) is sharper still, near 1.0 on the true sites and near 0 elsewhere:
  16 and 15.
- **E4** (500M fine-tuned) looks much like E3 on this gene: 15 and 16. Its one wrong donor pick
  is about 10 letters from a true donor (near 3.8 thousand letters), which E3 finds. On one gene the two are equal; the
  difference shows over all 3,546 genes (+0.03, see the ladder).

The figure was made on the L40S (job 76261), the GPU that made the reports, so every count in it
equals that run's report on the 15 genes.

## What each step taught us

- **E1, context.** The model needs to see far. With 6,000 letters instead of 600 it stops
  picking GT/AG letters deep inside introns (59% fewer of those mistakes), and the longest genes
  gain most. The new training data alone (E1 control) adds almost nothing.
- **E1b, the trend.** More context helps every time, but less each step: 2,000 letters already
  gives three quarters of the gain of 6,000.
- **E2, the head.** A head that compares neighbouring positions is worth as much as the extra
  context: +0.17 donors, +0.23 acceptors. Mistakes fall by more than half, and genes of
  100,000 letters and more are now almost as easy as short ones (0.85).
- **E2 control, size or neighbours?** A per-token head with as many weights as the U-Net
  (1.37 million, ten times E1's) scores the same as E1's small head (0.69 / 0.63). So all of
  E2's gain comes from letting each position see its neighbours, not from a bigger head.
- **E3, fine-tuning.** Letting the DNA model itself learn the task is the third big step:
  0.86 → 0.92 for both site types, and wrong picks fall by almost half. Fine-tuning all
  weights is a little better than LoRA (by 0.2–0.4 points); both cost about 3.7 h on top of E2.
  Every gene length is now at 0.90–0.93.
- **E4, bigger DNA models.** A ten times bigger DNA model (NT-v2-500M), left frozen, beats the
  fine-tuned small one: 0.94 for both site types, +0.08 over E2 and +0.02 over E3. Fine-tuning
  it adds a little more (0.95 / 0.96), less than fine-tuning gave the small model: the big
  model's vectors already hold most of it. Every gene length is now at 0.95. Almost half of the
  wrong picks left are real splice sites of another transcript of the gene, which top-k
  against the MANE transcript counts as wrong.
  Bigger is not always better: the 2.5B model (older NT generation), left frozen, is a little
  worse than the frozen 500M (0.936 / 0.932 against 0.943 / 0.940) and takes more than twice as
  long per epoch. Fine-tuning the 2.5B with LoRA lifts it about as much as fine-tuning lifted
  the 500M (to 0.950 / 0.947), but it started lower and stays below the fine-tuned 500M
  (−0.003 / −0.009), at 1.6 h per epoch against 44 min. For this task NT-v2-500M is the better
  choice.
