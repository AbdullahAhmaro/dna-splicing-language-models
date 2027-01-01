# Finding splice sites with a DNA language model: project report

_Final project, software engineering, JCE. Written on 1 Jan 2027, for the advisor's request of
28 Dec 2026. No experiment was run for this report; the learning-curve runs of section 11 had
been submitted on 23 Dec._

**In four lines**

- **Task.** For every letter of a gene, say if it is a donor site, an acceptor site, or neither.
- **Final model.** NT-v2-500M with LoRA and a U-Net head, 6,000-letter windows. On 3,546 test
  genes it finds **96.2% of donors and 96.4% of acceptors** (top-k, mean of 3 training seeds).
- **Where it started.** 52.6% and 42.6%. Four changes gave the gain: longer windows, a head that
  sees its neighbours, LoRA, and a larger DNA model (section 6).
- **Against the standard.** The published SpliceAI, on the same genes with the same scoring:
  92.8% and 93.0%. The cautions are in section 8, the limits in section 12.

**How to read the numbers.** A score is top-k on the test genes, written "donors / acceptors". A
"paired" difference compares two models on the same genes, with its 95% interval in brackets.
Each table names its source files; appendix A lists them all. Paths are inside
`02_dna-splicing-pipeline/`.

## 1. The problem

**DNA is a text of four letters:** A, C, G and T. A **gene** is a stretch of this text that the
cell copies to make a product, most often a protein.

**Exons and introns.** A gene is not used in one piece. It is made of **exons**, the parts that
are kept, and **introns**, the parts between them that are cut out. The cell first copies the
whole gene into a message. Then it cuts out every intron and joins the exons. This cutting and
joining is called **splicing**. The joined message (mRNA) is what the cell reads to build the
protein [1].

**A splice site** is a place where the cell cuts. Every intron has two:

- the **donor**, where the intron starts. We mark the last letter of the exon before the intron.
  The intron then starts with GT.
- the **acceptor**, where the intron ends. We mark the first letter of the exon after the
  intron. The intron ends with AG.

![Figure 1: a gene, its exons and introns, and the two splice sites of one intron](figures/report_fig1_splice_site.png)

_Figure 1. Top: a gene with three exons. Middle: the real letters around intron 1 of the gene
MAP1LC3A. Bottom: the gene after splicing. Made by `scripts/33_report_figures.py`._

**Why it is hard.** Almost every intron starts with GT and ends with AG. But GT and AG are also
found all over a gene, in places where nothing is cut. The cell reads more of the text around
them to pick the real ones. A model has to learn this too.

**Why predicting splice sites matters.**

- **To read a genome.** The splice sites give the exons, and the exons give the protein.
- **To understand changes in the DNA.** One changed letter near a splice site can make the cell
  cut in the wrong place, and then the protein is wrong. Many inherited diseases start this way
  [2]. A model that finds splice sites from the letters can be asked what a change does. The
  best-known such model is SpliceAI [3].

**Our task in one sentence.** Given the letters of a gene, give three probabilities for every
letter: "none", "acceptor", "donor".

## 2. The data

- **Genes.** MANE Select: one agreed main transcript for each human gene (genome GRCh38). We take
  every gene with at least one intron, from its first to its last letter, plus 1,000 letters on
  each side.
- **Split by chromosome.** Whole chromosomes go to train, validation or test. So no gene is in
  two splits.
- **Windows.** Each gene is cut into pieces of 6,000 letters, one after the other. One window is
  one training example.

| split | chromosomes | genes | 6,000-letter windows | donor sites | acceptor sites | letters that are "none" |
|---|---|---:|---:|---:|---:|---:|
| train | chr4–19, 22, X, Y | 13,419 | 153,657 | 133,465 | 133,322 | 99.836% |
| validation | chr2 | 1,178 | 17,242 | 14,337 | 14,311 | 99.856% |
| test (cut the same way; counted, not saved) | chr1, 3, 20, 21 | 3,553 | 41,417 | 36,418 | 36,370 | 99.839% |

_Source: `docs/DATASET.md`, table 1; every number is in `results/dataset_sizes/sizes.json`._

- **The model trains on windows and is scored on genes.** It learns from the 153,657 train
  windows. Its score is counted over whole genes: 1,175 validation genes and 3,546 test genes
  (36,103 donors and 36,103 acceptors). 3 validation genes and 7 test genes are skipped, because
  they hold a letter other than A, C, G, T.
- **What the splits are for.** Train: learning. Validation (chr2): choosing when to stop
  training (3,200 of its windows) and, since 11 Dec 2026, choosing between variants. Test: the
  reported scores.
- **One example.** X is 6,000 letters. Y is 6,000 labels, one for each letter: **0 = none,
  1 = acceptor, 2 = donor**. The first train window (gene TOP2A, chr17) has 5,979 zeros, 8 ones
  and 8 twos. Its other 5 letters are marked "ignore" (−100): they are splice sites of other
  transcripts, or within 2 letters of one, and are left out of the loss.
- **99.8% of the letters are "none".** In train, 1 letter in 3,456 is a splice site, and 85,207
  of the 153,657 windows (55.5%) have no site at all.

## 3. The metric: top-k

**Why plain accuracy is useless here.** In the test genes, 99.967% of the scored letters are
"none". A model that answers "none" for every letter is right 99.97% of the time and finds no
splice site. Accuracy cannot tell that model from a good one.

**Top-k, in words.** Take one gene and one site type, for example donors. The gene has k true
donors. The model gets exactly k picks: the k letters with the highest donor probability. The
score is the share of picks that hit a true donor. There is no threshold to choose, and only
the order of the probabilities matters.

**The ±2 rule.** A pick is a hit if a true site is at most 2 letters away. Each true site can
be hit once. A letter within 2 letters of an earlier pick is skipped, so one peak is not picked
twice.

**Worked example: the donors of MAP1LC3A** (a test gene on chr20; model: NT-v2-50M + U-Net +
LoRA). Places are letters inside the gene's 6,000-letter window.

| | MAP1LC3A, donors |
|---|---|
| true donors (k = 3) | letters 2376, 2731 and 2921 |
| the model's 3 picks | 2946 (P = 0.998), 2731 (P = 0.997), 2376 (P = 0.85) |
| hits | 2731 and 2376: **2 of 3 = 0.667** |
| the wrong pick | 2946 is 25 letters after the true donor 2921. It is a donor of another transcript of the gene. |
| the missed donor | 2921 got P = 0.06. It is 7th in the model's order. |

_Source: `results/e3_lora6000_genes/genes.json`, row MAP1LC3A (k = 3, 2 hits, the wrong pick's
group, the missed site's probability 0.0561); the letters and probabilities are from the run of
`scripts/debug_one_example.py` written down in `docs/DEBUG_WALKTHROUGH.md`._

For acceptors the same gene gives 3 of 3.

**Pooled over genes.** The reported number adds up all genes:

> top-k = (hits in all genes) ÷ (true sites in all genes)

For the model of the example, donors: 33,251 ÷ 36,103 = **0.921**. Every true site counts once,
so a gene with 30 sites weighs more than a gene with 1. **The 95% interval** comes from 2,000
bootstrap samples of genes. _Source: `results/e3_lora6000_genes/genes.json`; the code is
`scripts/11_scan_report.py` (`top_k`) and `scripts/22_per_position_genes.py` (`pooled`)._

## 4. The model

![Figure 2: letters, tokens, DNA model, head, probabilities, with the shapes](figures/report_fig2_model.png)

_Figure 2. One window through the model. The shapes are read from `results/e3_lora6000/runs.json`
and `results/v2_500m_lora6000/runs.json` (`shapes`)._

1. **Tokens.** The 6,000 letters are cut into 1,000 tokens of 6 letters, with one start token
   (`<cls>`) in front: 1,001 token ids.
2. **DNA model.** Nucleotide Transformer v2 (NT-v2) [4], a language model trained on genomes to
   fill in hidden letters. It gives one vector for each token: 512 numbers (NT-v2-50M) or 1,024
   (NT-v2-500M).
3. **Head.** A small network that we train. It turns the vectors into 3 scores for each letter:
   each token gives 18 numbers, which are 6 letters × 3 classes.
    - **MLP head:** looks at one token at a time.
    - **U-Net head:** a small 1-D U-Net over the 1,000 tokens. Each letter's score also uses
      about 42 tokens (250 letters) on each side.
4. **Probabilities.** Softmax turns the 3 scores of a letter into P(none), P(acceptor), P(donor).
5. **Training.** Cross-entropy between the scores and the true label, at every letter.
6. **Scoring a whole gene.** The gene is read in 6,000-letter windows that start every 3,000
   letters. Each letter is taken from the window where it is nearest the middle.

## 5. The training options, on NT-v2-50M

Same data, same 6,000-letter windows, one run each (seed 0). Top-k on the 3,546 test genes.

| option | what is trained | weights trained | donors | acceptors | run |
|---|---|---:|---:|---:|---|
| MLP head, DNA model frozen | the head | 135,954 | 0.694 | 0.631 | `e1_ctx6000` |
| U-Net head, DNA model frozen | the head | 1,367,058 | 0.861 | 0.863 | `e2_unet6000` |
| U-Net head + LoRA | the head + small added matrices inside the DNA model | 1,367,058 + 1,081,344 | 0.921 | 0.922 | `e3_lora6000` |
| U-Net head + full fine-tuning | the head + every weight of the DNA model | 1,367,058 + 55,904,972 | 0.925 | 0.924 | `e3_full6000` |

_Source: weights in `results/<run>/runs.json` (`head_parameters`, `backbone_trained_weights`);
scores in `results/<run>_genes/genes.json`._

**The U-Net is the head. LoRA and full fine-tuning are two ways to train the DNA model under
it.** Rows 2, 3 and 4 have the same U-Net head.

- **MLP head, frozen.** The DNA model never changes. Only the head learns: 135,954 weights, one
  token at a time.
- **U-Net head, frozen.** The DNA model still never changes. The head is now the U-Net:
  1,367,058 weights.
- **U-Net + LoRA.** The head is the same U-Net and goes on training. The DNA model's own weights
  stay fixed. LoRA adds small matrices (rank 8) to 72 of its layers, and only these 1,081,344
  added weights learn. That is about 2% of the DNA model's 55,904,972 weights.
- **U-Net + full fine-tuning.** The head is the same U-Net. Now every one of the DNA model's
  55,904,972 weights learns, with a small learning rate (0.00002).

Both fine-tuning runs start from the trained head of row 2.

**LoRA or full?** On 50M, full is ahead by +0.0039 / +0.0024, less than the 0.005 that two runs
of one recipe can differ by. On 500M, with 3 seeds each, LoRA is ahead by +0.0072 (+0.0061 to
+0.0083) / +0.0087 (+0.0077 to +0.0097), and it trains 5,226,496 weights, about 1% of the
model. So the final model uses LoRA. _Source: `results/compare/e3_full6000_vs_e3_lora6000.json`,
`results/v3_seeds/report.md`, `results/v2_500m_lora6000/runs.json`._

## 6. The jumps: four steps

Each step keeps everything from the step before and changes one thing. Top-k on the 3,546 test
genes.

| step | model | donors | acceptors | gain over the step before, paired (95%): donors / acceptors |
|---|---|---:|---:|---|
| start | 600 letters, MLP head, NT-v2-50M frozen | 0.5259 | 0.4258 | |
| 1 | + 6,000 letters | 0.6942 | 0.6309 | +0.1684 (+0.1627 to +0.1736) / +0.2052 (+0.1973 to +0.2119) |
| 2 | + U-Net head | 0.8610 | 0.8627 | +0.1667 (+0.1625 to +0.1708) / +0.2318 (+0.2255 to +0.2385) |
| 3 | + LoRA | 0.9210 | 0.9220 | +0.0600 (+0.0570 to +0.0629) / +0.0593 (+0.0564 to +0.0624) |
| 4 | + larger model: NT-v2-500M (mean of 3 seeds) | 0.9617 | 0.9641 | +0.0407 (+0.0385 to +0.0431) / +0.0421 (+0.0400 to +0.0442) |

_Source: `results/<run>_genes/genes.json` for `e1_ctx600`, `e1_ctx6000`, `e2_unet6000`,
`e3_lora6000`; `results/v3_seeds/seeds.json`; the gains are in `results/compare/` (appendix A)._

![Figure 3: the four jumps as bars, donors and acceptors](figures/report_fig3_jumps.png)

_Figure 3. The same numbers as bars. Made by `scripts/33_report_figures.py`, which reads them
from the files above._

Why each jump helped, and the control that shows it:

1. **6,000 letters.** _Why:_ with 600 letters the model often cannot see the nearest exon. With
   6,000 it sees whole exons and introns. Wrong picks at a GT or AG deep inside an intron fall
   from 11,568 to 5,645 (donors) and from 14,643 to 6,917 (acceptors). _Control:_ the start run
   uses the same training windows cut into 600-letter pieces, with the same settings. Only the
   context differs.
2. **U-Net head.** _Why:_ the MLP scores each token alone. The U-Net sees the neighbours, so it
   can compare a site with a look-alike next to it. Wrong picks within 50 letters of a real site
   fall from 1,898 to 509 (donors) and from 3,021 to 830 (acceptors). _Control:_ an MLP with as
   many weights as the U-Net (1,367,343), still one token at a time, is no better than the small
   MLP: −0.0079 / −0.0034. So the gain comes from seeing the neighbours, not from size.
3. **LoRA.** _Why:_ the frozen DNA model was trained to fill in hidden letters, not to find
   splice sites. LoRA lets it adapt to the task. All wrong picks fall from 5,019 to 2,852
   (donors) and from 4,958 to 2,817 (acceptors). _Control:_ the run starts from step 2's trained
   head, so only the DNA model's part is new. Full fine-tuning gives a gain of the same size
   (+0.0639 / +0.0617).
4. **Larger model.** _Why:_ NT-v2-500M has 498,345,436 weights against 55,904,972, and gives
   1,024 numbers for each token instead of 512. _Control:_ with both DNA models frozen and the
   same U-Net head, the 500M is ahead by +0.0815 / +0.0777. Its three seeds differ little (SD
   0.0007 / 0.0011).

Two notes. The very first model (600-letter windows cut around single sites) scored 0.508 /
0.421; the start row above is the same model on the new windows. Steps 1 to 3 are one run each.

## 7. Small against large model

The same U-Net head and the same kind of training, on the two NT-v2 models.

| | NT-v2-50M | NT-v2-500M | paired difference (95%): donors / acceptors |
|---|---:|---:|---|
| weights of the DNA model | 55,904,972 | 498,345,436 | |
| numbers for each token | 512 | 1,024 | |
| frozen + U-Net head (seed 0) | 0.8610 / 0.8627 | 0.9425 / 0.9404 | +0.0815 (+0.0773 to +0.0853) / +0.0777 (+0.0734 to +0.0817) |
| LoRA + U-Net head | 0.9210 / 0.9220 (one run) | 0.9617 / 0.9641 (mean of 3 seeds) | +0.0407 (+0.0385 to +0.0431) / +0.0421 (+0.0400 to +0.0442) |
| LoRA weights trained | 1,081,344 | 5,226,496 | |

_Source: `results/<run>/runs.json` and `results/<run>_genes/genes.json` for `e2_unet6000`,
`e3_lora6000`, `e4_500m_unet6000`, `v2_500m_lora6000`; `results/v3_seeds/seeds.json`;
`results/compare/` (appendix A)._

- The larger model is better frozen and better with LoRA. LoRA adds less to it: donors go from
  0.9425 to 0.9625 (seed 0), against 0.8610 to 0.9210 on the 50M. Its frozen vectors already
  hold more.
- The 500M had the shorter training: at most 20 epochs in the frozen stage (50M: 100) and 12
  with LoRA (50M: 20). This was forced by time.
- **NT 2.5B.** The largest model we tried is of the older NT generation. With the same head it
  is below NT-v2-500M: frozen 0.9362 / 0.9316 (−0.0064 / −0.0089), LoRA 0.9499 / 0.9471
  (−0.0126 / −0.0157), all four intervals below 0. Its LoRA run had at most 6 epochs. So larger
  is not always better. _Source: `results/e4_2b5_unet5994_genes/`, `results/e4_2b5_lora5994_genes/`,
  `results/compare/`._

## 8. Comparison with SpliceAI

SpliceAI (Jaganathan et al., 2019) [3] is the standard splice-site model. We ran its five published
models ourselves (SpliceAI-10k: 10,000 letters of context, averaged) on our 3,546 test genes and
scored them with our own code. Only the probabilities differ.

| top-k, donors / acceptors | SpliceAI | our final model (mean of 3 seeds) | paired difference (95%) |
|---|---:|---:|---|
| all 3,546 test genes | 0.9284 / 0.9295 | 0.9617 / 0.9641 | +0.0333 (+0.0311 to +0.0357) / +0.0346 (+0.0322 to +0.0370) |
| chr1 + chr3 only (2,886 genes), new to SpliceAI | 0.9267 / 0.9288 | | +0.0342 (+0.0314 to +0.0369) / +0.0355 (+0.0330 to +0.0382) |
| all genes, a site of any GENCODE transcript counts | 0.9615 / 0.9666 | 0.9816 / 0.9823 | +0.0202 (+0.0183 to +0.0222) / +0.0157 (+0.0136 to +0.0177) |

_Source: `results/v1_spliceai_genes/genes.json`, `results/v3_seeds/report.md` and `seeds.json`._

**Cautions** (from `results/VERIFICATION.md`):

1. **SpliceAI trained on two of our four test chromosomes** (chr20, chr21). The fair row is
   chr1 + chr3. The gap is the same there.
2. **Different labels.** Our test asks for the MANE transcript's sites. Our model learned those.
   SpliceAI learned GENCODE canonical transcripts on the older genome GRCh37. About half of its
   wrong picks are real sites of another transcript (1,197 of 2,585 donors, 1,343 of 2,547
   acceptors). When such picks count as correct (row 3), the gap falls from +0.033 / +0.035 to
   +0.020 / +0.016. So **roughly half of the gap is the labels**, and the rest remains.
3. **Our models were chosen on these test genes** in the first rounds (section 12). SpliceAI was
   not tuned on them. This favours us a little.
4. **The intervals cover the choice of genes, not the training seed.** Two runs of one recipe
   differ by up to about 0.005. The gap is several times that.
5. **SpliceAI's training chromosomes** are taken from OpenSpliceAI's code, which follows
   SpliceAI. We could not read the paper itself.
6. **Where SpliceAI is better:** it leaves fewer true sites near zero. True sites given a
   probability below 0.01: 93 donors and 107 acceptors for SpliceAI, 475 and 524 for our model
   (seed 0).

## 9. Training curves

Each figure shows one run. Left: the loss for each epoch, train and validation. Right:
validation top-k for each epoch. The dashed line is the epoch whose weights were kept, the one
with the lowest validation loss.

![Training curves of the frozen stage, e4_500m_unet6000](../results/figures/curves/e4_500m_unet6000.png)

_Figure 4. Frozen stage of the final model (`e4_500m_unet6000`): NT-v2-500M frozen, only the
U-Net head learns._

![Training curves of the final model, v2_500m_lora6000](../results/figures/curves/v2_500m_lora6000.png)

_Figure 5. The final model, seed 0 (`v2_500m_lora6000`): LoRA, starting from the head of
figure 4. Both figures are made by `scripts/30_training_curves.py` from `results/<run>/runs.json`
(`history`)._

| run | epochs run | kept epoch | train loss (kept) | validation loss (kept) | validation top-k (kept) |
|---|---:|---:|---:|---:|---|
| frozen stage, `e4_500m_unet6000` | 20 | 20 | 0.00017 | 0.00016 | 0.9349 / 0.9221 |
| final model, `v2_500m_lora6000` | 12 | 9 | 0.00009 | 0.00010 | 0.9572 / 0.9605 |

_Source: `results/figures/curves/README.md`._

**We plot validation, not test.** Validation here is 3,200 windows of chr2, read after every
epoch. The test genes are read once, after training, and only for the kept epoch. This is on
purpose. If we looked at the test score after every epoch, we would use it to choose when to
stop, and it would no longer be a fair test. So no test number for each epoch exists.

**Train top-k was not logged in these runs.** Runs before 22 Dec 2026 saved only the train loss,
the validation loss and the validation top-k for each epoch. It cannot be made now: only the
kept epoch's weights were saved. Since 22 Dec the training script also scores a fixed sample of
train windows after every epoch. The learning-curve runs of section 11 are the first with it.

What the curves show:

- **Frozen stage.** From epoch 3 on, train and validation loss stay together, and both are
  still falling slowly at epoch 20. The run stopped at its 20-epoch limit, not because it was
  done.
- **Final model.** The train loss keeps falling (0.00013 to 0.00007). The validation loss does
  not follow, and it rises at the end (0.00014 at epoch 12). This is the start of overfitting.
  The kept epoch is 9. One pass over the train windows is 5.2 epochs, so from epoch 6 the model
  sees windows for the second time.
- **Two things to keep in mind.** This top-k is over validation windows, so it differs a little
  from the gene scores. Losses were saved with 5 decimals, so low losses move in steps.

## 10. The improvement round: what helped and what did not

Goal: improve the final model without changing the DNA model. From this round on, every choice
is made on the **validation genes** (chr2, 1,175 genes). The test genes are not scored.

**The rule, set before the results.** Two runs of one recipe differ by up to about 0.005. So a
change **helped** only if its paired gain is at least 0.005 (mean of donors and acceptors) with
both 95% intervals above 0. It is **worse** if both intervals are below 0. Otherwise **no
change**. The rule was committed on 11 Dec 2026 (commit `9751314`), before the first result of
the round (commit `e848fd7`).

| change | what it is | chr2 top-k | paired difference (95%): donors / acceptors | verdict |
|---|---|---|---|---|
| I1 ensemble | the 3 seeds' probabilities averaged | 0.9681 / 0.9705 | +0.0062 (+0.0050 to +0.0076) / +0.0050 (+0.0039 to +0.0062) | **helped** |
| I2 token shifts | each gene read 6 times, moved by 0 to 5 letters, averaged | 0.9691 / 0.9710 | +0.0072 (+0.0059 to +0.0085) / +0.0056 (+0.0043 to +0.0067) | **helped** |
| I2 window offsets | each gene read twice, windows moved by 1,500 letters | 0.9626 / 0.9666 | +0.0007 (+0.0001 to +0.0013) / +0.0011 (+0.0005 to +0.0017) | no change |
| I1 + I2 together | ensemble and both shifts | 0.9729 / 0.9740 | +0.0109 (+0.0093 to +0.0126) / +0.0085 (+0.0070 to +0.0101) | **helped** |
| I4 training recipe | gradient clipping also in the frozen stage, warm-up + cosine learning rate, frozen stage up to 40 epochs | 0.9714 / 0.9712 | +0.0075 (+0.0052 to +0.0096) / +0.0059 (+0.0039 to +0.0080) | **helped**, now the default |
| I3 longer windows | 12,282 letters instead of 6,000 | 0.9759 / 0.9745 | +0.0045 (+0.0025 to +0.0064) / +0.0033 (+0.0014 to +0.0051) | no change by the rule |
| I5 letter-level head | the head also sees the single letters | 0.9724 / 0.9695 | +0.0011 (−0.0006 to +0.0026) / −0.0018 (−0.0035 to −0.0002) | no change |
| I6 focal loss | focal loss (gamma 2) instead of cross-entropy | 0.9710 / 0.9700 | −0.0004 (−0.0019 to +0.0011) / −0.0012 (−0.0028 to +0.0004) | no change |
| I6 class weights | sites weigh 5 times more in the loss | 0.9699 / 0.9688 | −0.0015 (−0.0032 to +0.0002) / −0.0024 (−0.0041 to −0.0007) | no change |

_Source: `results/IMPROVEMENTS.md`; scores in `results/<run>_valgenes/genes.json`, differences in
`results/compare/*_val.json` (appendix A)._

- **Baselines.** I1 and I2 are compared with the mean of the final model's 3 seeds on chr2
  (0.9619 / 0.9655). I4 is compared with its seed 0 (0.9639 / 0.9653). I3, I5 and I6 are
  compared with I4.
- **I3** is clear (both intervals above 0) but its mean, +0.0039, is under the bar. It also
  costs more: 14.5 h and 32.1 GB for the LoRA stage, against 9.2 h and 19.9 GB.
- **I6 focal loss** changes the probabilities, not the order. Top-k does not move.
- A first I3 run is not in the table. Its frozen stage broke down, so it says nothing about
  long windows.
- **One seed.** I3 to I6 are one run each. The 0.005 bar is there for that reason.
- **Not yet on the test genes.** I4, the ensemble and the token shifts have chr2 scores only.

Changes that did not help in the earlier rounds are in sections 5 to 7: a bigger MLP head, full
fine-tuning in place of LoRA on the 500M, and the 2.5B model.

## 11. The learning-curve test

**Question.** Does the final recipe still get better with more train genes?

**Design, committed before any run.** The I4 recipe trained on 25% and 50% of the train genes,
drawn as whole genes, and scored on chr2. The 100% point is I4 itself. One seed for each point.

| share of the train genes | genes | windows | chr2 top-k | kept epoch (of epochs run) |
|---|---:|---:|---|---:|
| 25% | 3,356 | 37,828 | 0.9589 / 0.9582 | 2 (6) |
| 50% | 6,710 | 75,200 | 0.9661 / 0.9655 | 5 (9) |
| 100% (I4) | 13,419 | 153,657 | 0.9714 / 0.9712 | 10 (12) |

![Figure 6: chr2 top-k against the share of the train genes, donors and acceptors](figures/report_fig6_learning_curve.png)

_Figure 6. Chr2 top-k of the final recipe against the share of the train genes. Made by
`scripts/33_report_figures.py` from the files below._

| step | paired gain (95%): donors / acceptors | mean of the two |
|---|---|---:|
| B: from 25% to 50% of the genes | +0.0072 (+0.0046 to +0.0098) / +0.0072 (+0.0048 to +0.0099) | +0.0072 |
| A: from 50% to 100% of the genes | +0.0053 (+0.0032 to +0.0073) / +0.0058 (+0.0037 to +0.0079) | +0.0055 |

_Source: `results/<run>_valgenes/genes.json` and `results/<run>/runs.json` for `lc25_500m_lora6000`,
`lc50_500m_lora6000`, `i4_500m_lora6000`; `results/lc_gene_shares/report.md`; the two steps are in
`results/compare/` (appendix A)._

**The verdict, by the rule committed on 23 Dec 2026** (`docs/EXPERIMENTS.md`):

1. **More data still helps.** Step A is at least 0.005 (+0.0055), and both its intervals are
   above zero. It is only just over the bar.
2. **The shape is as expected.** Step B (+0.0072) is larger than step A. The curve flattens: each
   doubling gives less.
3. **No run broke down.** The check between the two stages found no collapse.
4. **What the rule asks next:** the three points again with seeds 1 and 2, before any bigger
   training set is built. Each point is one seed, and two seeds can differ by 0.005.
5. **What a 10 times bigger set could give, by the rule:** between +0.0055 (the curve goes flat
   after one more doubling) and 3.3 × 0.0055 = +0.018 (every doubling gives as much as the last
   one, which a flattening curve does not). No more is claimed.

Also measured:

- **The frozen stage** shows the same picture: 0.9354 / 0.9273 at 25%, 0.9414 / 0.9337 at 50%,
  0.9445 / 0.9395 at 100%.
- **With fewer genes the model overfits sooner.** The kept epoch is 2, 5 and 10. These runs are
  the first with train top-k. At its last epoch the 25% run scores 0.9928 / 0.9927 on a sample of
  its train windows and 0.9572 / 0.9546 on the validation windows.
- **Limits, said in advance.** One seed for each point. The shares are 24.6% and 48.9% of the
  windows. The genes left out are human genes of the same chromosomes, so this measures more
  genes of the same kind.

## 12. Limits

1. **One benchmark.** Human genes, one main transcript for each gene (MANE), four test
   chromosomes. No other species and no other dataset. The task is only "where are the sites",
   not how often each site is used.
2. **Our own scoring.** Top-k with the ±2 rule is computed by our code, also for SpliceAI. The
   model is told k, the number of true sites in each gene. It does not have to decide how many
   sites there are.
3. **A site of another transcript counts as wrong.** That is about half of the final model's
   wrong picks: 690 of 1,355 donors and 682 of 1,344 acceptors (seed 0). When they count as
   correct, the score is 0.9816 / 0.9823 (mean of 3 seeds).
4. **Models were chosen while looking at the test genes, in the first rounds.** The best of the
   12 ladder runs was kept by its test score, and LoRA against full fine-tuning was also judged
   on the test genes. So 0.962 / 0.964 is a little optimistic. Since 11 Dec 2026 every choice is
   made on chr2.
5. **Single-seed results.** Only three recipes have 3 seeds: NT-v2-500M frozen, fully
   fine-tuned, and with LoRA. Every 50M run, both 2.5B runs and I3 to I6 are one run each. The
   95% intervals cover the choice of genes, not the seed. Differences under about 0.005 between
   single runs are not reliable.
6. **Not every model had the same training length** (section 7). This was forced by time.
7. **The frozen stage can break down.** Two frozen-stage runs without gradient clipping had a
   sudden loss spike (seed 2 of the 500M, and the first I3 run). The I4 recipe adds clipping.
8. **Near-copies of train genes.** 12 of the 3,546 test genes are near-copies of train genes.
   Without them the final model's score is the same, 0.9617 / 0.9641 (mean of 3 seeds; no seed
   moves by more than 0.0001). On the 12 genes alone the seeds find 53 to 55 of the 57 donors and
   56 of the 57 acceptors.
9. **The DNA model has read our test chromosomes, without labels.** NT-v2 was pre-trained on 850
   whole genomes by filling in hidden letters. No labels were used [4, 5]. The published list of
   these genomes includes the human reference genome GRCh38, the genome our genes come from [5].
   So the model has very likely read the letters of chr1, 3, 20 and 21 before, but never their
   splice-site labels. This is normal for DNA language models. We cannot rule out that it helps
   on these chromosomes.
10. **Scores are rounded before they are ranked.** Probabilities are stored with about 3 digits,
    and equal scores are ranked by their place in the gene. The effect is being measured
    (`docs/EXPERIMENTS.md`, "R1"); it is likely small.

_Source: `results/VERIFICATION.md`, `results/v2_500m_lora6000_genes/genes.json`,
`results/v3_seeds/report.md`, `results/v4_leak/report.md`, `results/v4_leak_lora/report.md`,
`docs/EXPERIMENTS.md`, `docs/REVIEW_2027-01.md` (W1); references 4 and 5._

## 13. Next steps

**A. Join our per-letter probabilities with a probabilistic splicing model.**

- Today every letter is scored by itself, and top-k is told how many sites a gene has.
- A real gene has a structure. Exons and introns take turns. Every donor is followed by an
  acceptor. Exons and introns have typical lengths.
- A probabilistic model of the whole gene, for example a hidden Markov model with exon and
  intron states, can take our 6,000 × 3 probabilities as its input and return the most likely
  chain of exons and introns. It decides the number of sites itself, so k is no longer given.
- What to measure then: whole exons and whole transcripts found, not only single sites.
- Sites of other transcripts are half of today's wrong picks. Such a model could keep them as
  a second path in place of counting them as mistakes.
- First step: save the probabilities of the chr2 genes, write the decoder, and score it on chr2.

**B. A new task with the same code.**

- A run is one config file: the DNA model, the data, the window, the head, the training. A new
  model or a new dataset needs a new file, not new code.
- The data format is one label for each letter. Any task in that format fits: another species,
  or another kind of label along the DNA.
- What is needed: the new labels in this format, and a split by chromosome.

**Before either:** close the open items under "Missing".

## Missing

What was asked for and is not in the repo.

| what | state | what it needs |
|---|---|---|
| Seeds 1 and 2 of the three learning-curve points (section 11) | One seed for each point. The rule asks for the other two before any bigger training set is built. | Six two-stage runs on the cluster, then the same two comparisons on the seed means. |
| Train top-k for each epoch in the curves (section 9) | The runs of figures 4 and 5 did not log it, and it cannot be rebuilt. The four learning-curve runs have it in `runs.json` (`history`). | Curve figures of the new runs: `scripts/30_training_curves.py`. |
| A test-gene score for the improved model (section 10) | I4, the ensemble and the token shifts are scored on chr2 only, by design. | The final combined run with 3 seeds, then one scoring on the test genes. |
| A saved output file of the worked example (section 3) | The positions and probabilities are written in `docs/DEBUG_WALKTHROUGH.md`. The results file holds k, the hits and the missed site's probability. | Save the printout of `scripts/debug_one_example.py` under `results/`. |
| More seeds for the 50M runs (sections 5 to 7) | One run each. | Seeds 1 and 2 of `e2_unet6000` and `e3_lora6000`, if these numbers are shown as final. |

## References

1. Wilkinson ME, Charenton C, Nagai K. RNA Splicing by the Spliceosome. _Annu Rev Biochem._
   2020;89:359–388. doi:10.1146/annurev-biochem-091719-064225. A review of how the cell cuts out
   introns.
2. Scotti MM, Swanson MS. RNA mis-splicing in disease. _Nat Rev Genet._ 2016;17(1):19–32.
   doi:10.1038/nrg.2015.3. A review of diseases caused by wrong splicing.
3. Jaganathan K, et al. Predicting Splicing from Primary Sequence with Deep Learning. _Cell._
   2019;176(3):535–548.e24. doi:10.1016/j.cell.2018.12.015. The SpliceAI paper.
4. Dalla-Torre H, et al. Nucleotide Transformer: building and evaluating robust foundation models
   for human genomics. _Nat Methods._ 2025;22(2):287–297. doi:10.1038/s41592-024-02523-z.
5. InstaDeepAI, on Hugging Face (read on 1 Jan 2027): the model card of
   `nucleotide-transformer-v2-500m-multi-species`, "Training data"; and the dataset
   `multi_species_genomes`, whose genome lists (`urls.txt`, `original_urls.csv`) name the
   assembly GCF_000001405.40 (human, GRCh38.p14).

## Appendix A: where each number comes from

All paths are inside `02_dna-splicing-pipeline/`. `<run>_genes` is the score on the test genes,
`<run>_valgenes` the score on the chr2 genes.

| section | numbers | file |
|---|---|---|
| top, 6, 7, 8 | final model 0.9617 / 0.9641, seeds, SD, any-transcript 0.9816 / 0.9823 | `results/v3_seeds/seeds.json`, `results/v3_seeds/report.md` |
| 2 | genes, windows, sites, share "none", 1 in 3,456, 55.5%, skipped genes, 99.967% | `docs/DATASET.md` (from `results/dataset_sizes/sizes.json`) |
| 2 | the first train window: 5,979 / 8 / 8 / 5 | `docs/INPUT_OUTPUT.md`, section 4b |
| 3 | MAP1LC3A: k, hits, wrong pick's group, 0.0561; 33,251 ÷ 36,103 = 0.921 | `results/e3_lora6000_genes/genes.json` |
| 3 | MAP1LC3A: letters 2376, 2731, 2921, 2946 and the probabilities | `docs/DEBUG_WALKTHROUGH.md` |
| 4 | shapes; ±42 tokens (±250 letters) | `results/e3_lora6000/runs.json`, `results/v2_500m_lora6000/runs.json`; `docs/EXPERIMENTS.md`, E2 |
| 5, 7 | weights trained, LoRA rank and layers, learning rate, epoch limits | `results/<run>/runs.json` |
| 5, 6, 7 | top-k of each 50M and 500M run; wrong picks by group | `results/<run>_genes/genes.json` |
| 5 | full − LoRA on 50M: +0.0039 / +0.0024 | `results/compare/e3_full6000_vs_e3_lora6000.json` |
| 5 | LoRA − full on 500M, 3 seeds; seed spread 0.005 | `results/v3_seeds/report.md`, `results/VERIFICATION.md` |
| 6 | gains of steps 1 to 3; big MLP control; full fine-tuning +0.0639 / +0.0617 | `results/compare/e1_ctx6000_vs_e1_ctx600.json`, `e2_unet6000_vs_e1_ctx6000.json`, `e2_mlp_big_vs_e1_ctx6000.json`, `e3_lora6000_vs_e2_unet6000.json`, `e3_full6000_vs_e2_unet6000.json` |
| 6, 7 | step 4 gain (3-seed mean against 50M LoRA) | `results/compare/v2_500m_lora6000__v3_500m_lora6000_s1__v3_500m_lora6000_s2_vs_e3_lora6000.json` |
| 6, 7 | frozen 500M − frozen 50M | `results/compare/e4_500m_unet6000_vs_e2_unet6000.json` |
| 6 | the first model 0.508 / 0.421 | `results/per_position_genes/genes.json` |
| 7 | NT 2.5B scores and differences | `results/e4_2b5_unet5994_genes/genes.json`, `results/e4_2b5_lora5994_genes/genes.json`, `results/compare/e4_2b5_unet5994_vs_e4_500m_unet6000.json`, `e4_2b5_lora5994_vs_v2_500m_lora6000.json` |
| 8 | SpliceAI scores, wrong picks, sites below 0.01 | `results/v1_spliceai_genes/genes.json`, `report.md` |
| 8 | final model − SpliceAI (three rows) | `results/v3_seeds/seeds.json` |
| 8, 12 | our sites below 0.01; wrong picks 1,355 / 1,344, other transcript 690 / 682 | `results/v2_500m_lora6000_genes/genes.json` |
| 9 | epochs, kept epoch, losses, validation top-k | `results/figures/curves/README.md`, `results/<run>/runs.json` (`history`) |
| 9 | 3,200 windows; one pass = 5.2 epochs; train top-k not logged | `docs/DATASET.md`; `docs/EXPERIMENTS.md`, "Training curves" |
| 10 | chr2 scores | `results/<run>_valgenes/genes.json` |
| 10 | chr2 differences and baselines | `results/compare/*_val.json`, `results/IMPROVEMENTS.md` |
| 10 | I3 time and memory | `docs/EXPERIMENTS.md`, "I3 again, I5 and I6" |
| 11 | genes and windows of each share; chr2 top-k; kept epochs; train-sample top-k | `results/lc_gene_shares/report.md`; `results/<run>_valgenes/genes.json` and `results/<run>/runs.json` for `lc25_*`, `lc50_*`, `i4_*` |
| 11 | steps A and B | `results/compare/i4_500m_lora6000_vs_lc50_500m_lora6000_val.json`, `lc50_500m_lora6000_vs_lc25_500m_lora6000_val.json` |
| 12 | leak check: the 12 genes; the final model without them | `results/v4_leak/report.md`; `results/v4_leak_lora/report.md` |
| 12 | what NT-v2 was pre-trained on | references 4 and 5 (not a results file) |

Made on 1 Jan 2027 from saved gene reports, with no model run: the comparisons for step 4, the
2.5B LoRA row and section 11 (`scripts/24_compare_runs.py`), and the leak rescoring
(`scripts/35_leak_rescore.py`).
