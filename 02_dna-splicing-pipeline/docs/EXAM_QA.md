# Exam questions and answers

_The 40 questions three examiners are most likely to ask about this project, each with a short
answer and the file that backs it. Written on 1 Jan 2027, from `docs/REPORT.md` and
`docs/REPORT_CLAIMS.md`. Scores are top-k, written "donors / acceptors". Paths are inside
`02_dna-splicing-pipeline/`. Words are explained in `docs/GLOSSARY.md`._

**The 10 that matter most** are marked ★: questions 1, 5, 10, 13, 15, 19, 24, 27, 33 and 35.
Questions marked "(hard)" are the attacks listed in `docs/REPORT_CLAIMS.md`.

## A. The problem and the biology

**1. ★ What exactly does the model predict?**
For every letter of a gene it gives three probabilities: "none", "acceptor", "donor". A splice
site is a place where the cell cuts an intron out of the gene's message. So the model says where
the cuts are.
_File: `docs/REPORT.md`, section 1; `docs/INPUT_OUTPUT.md`, section 4b._

**2. What is a donor and what is an acceptor in your labels?**
The donor is the last letter of an exon, just before an intron. The intron then starts with GT.
The acceptor is the first letter of the next exon. The intron before it ends with AG. The labels
are 0 none, 1 acceptor, 2 donor.
_File: `scripts/10_scan_gene.py` (`gene_frame`); `scripts/16_genome_dataset.py` (`pp_labels`)._

**3. Almost every intron starts with GT and ends with AG. Why is the task hard?**
GT and AG are found all over a gene, also where nothing is cut. The model must tell the real
ones from the look-alikes by the text around them. Our first model's main mistake was a GT deep
inside an intron: 11,568 wrong donor picks of that kind, and 5,645 after the longer windows.
_File: `results/e1_ctx600_genes/genes.json`, `results/e1_ctx6000_genes/genes.json` (`mistakes`)._

**4. Why does predicting splice sites matter?**
The splice sites give the exons, and the exons give the protein. So they are needed to read a
genome. One changed letter near a site can make the cell cut in the wrong place, and many
inherited diseases start this way. A model that finds sites from the letters can be asked what
a change does.
_File: `docs/REPORT.md`, section 1 and references 1 to 3._

## B. The data

**5. ★ What data did you use, and how is it split?**
MANE Select: one agreed main transcript for each human gene (genome GRCh38). We take every gene
with at least one intron. The split is by whole chromosomes. Train: chr4–19, 22, X, Y (13,419
genes, 153,657 windows of 6,000 letters). Validation: chr2 (1,178 genes). Test: chr1, 3, 20, 21
(3,553 genes, 3,546 scored).
_File: `docs/DATASET.md`; `results/dataset_sizes/sizes.json`._

**6. What does one training example look like?**
X is 6,000 letters. Y is 6,000 labels, one for each letter: 0 none, 1 acceptor, 2 donor. The
first train window has 5,979 zeros, 8 ones, 8 twos and 5 ignored letters.
_File: `docs/INPUT_OUTPUT.md`, section 4b._

**7. Why split by chromosome and not at random?**
The windows of one gene belong together, and close genes share letters. A random split would
put pieces of one gene in train and in test, and the score would be memory. With whole
chromosomes no gene is in two splits. We also looked for near-copies on other chromosomes: 12 of
the 3,546 test genes, and the score is the same without them.
_File: `docs/DATASET.md`; `results/v4_leak/report.md`; `results/v4_leak_lora/report.md`._

**8. What are the "ignored" letters?**
They are splice sites of other transcripts (or of the other strand), and the letters within 2 of
them. They are real sites, only not of the MANE transcript. Calling them "none" in training
would teach the model something false, so they are left out of the loss: 1,246,237 of the
921,942,000 train letters. In the reported score nothing is ignored: a pick on such a site
counts as wrong.
_File: `docs/DATASET.md`, tables 1 and 2; `scripts/16_genome_dataset.py` (`pp_labels`)._

**9. 99.8% of the letters are "none". How do you deal with that?**
We do not re-balance the data or the loss. The loss is plain cross-entropy at every letter. We
tried class weights (sites count 5 times more) and focal loss, and neither helped on chr2. The
imbalance is handled in the score: top-k looks only at the order of the probabilities.
_File: `results/IMPROVEMENTS.md` (I6); `docs/DATASET.md`._

## C. The metric: top-k

**10. ★ What is top-k? Give an example.**
A gene has k true donors. The model gets exactly k picks: its k highest donor letters. Top-k is
the share of picks that hit a true donor. Example, the gene MAP1LC3A: true donors at letters
2376, 2731 and 2921; the model picks 2946, 2731 and 2376; that is 2 of 3. Over all genes we
divide all hits by all true sites.
_File: `docs/DEBUG_WALKTHROUGH.md`; `results/e3_lora6000_genes/genes.json`;
`scripts/11_scan_report.py` (`top_k`)._

**11. Why not accuracy, or F1?**
In the test genes 99.967% of the scored letters are "none". A model that always says "none" is
right 99.97% of the time and finds no site. F1 needs a threshold on the probability, and that
threshold would have to be chosen. Top-k needs none.
_File: `docs/DATASET.md`, table 2; `docs/REPORT.md`, section 3._

**12. What is the ±2 rule? Does it make the score look better?**
A pick is a hit if a true site is at most 2 letters away. Each true site can be hit once, and a
letter within 2 of an earlier pick is skipped. It changes little. On test windows with one site,
the final model's top letter is exactly the site in 98.76% of them and within 2 letters in
98.85%.
_File: `results/v2_500m_lora6000/runs.json` (`test_windows`, `one_site_windows`)._

**13. ★ The model is told k, the number of true sites. Is that not unfair? (hard)**
It is a limit, and we say so. Top-k tests the order of the probabilities, not the decision how
many sites a gene has. Without k the order is still good: PR-AUC on the test windows, where no k
is given, is 0.9943 / 0.9917. Next step A (a model of the whole gene) would choose the number of
sites itself.
_File: `results/v2_500m_lora6000/runs.json` (`test_windows`, `pr_auc`); `docs/REPORT.md`,
sections 12 and 13._

**14. What do the 95% interval and a "paired" difference mean?**
The interval: we draw the 3,546 genes again 2,000 times, with replacement, and take the middle
95% of the scores. It covers the choice of genes, not the training seed. Paired: both models are
scored on the same drawn genes, so easy and hard genes cancel out, and the interval of the
difference is much narrower.
_File: `scripts/22_per_position_genes.py` (`pooled`); `scripts/24_compare_runs.py`;
`results/compare/README.md`._

## D. The model and the shapes

**15. ★ Walk us through the model, with the shapes.**
6,000 letters become 1,001 token ids: one start token and 1,000 tokens of 6 letters. The DNA
model gives one vector for each token: 1,001 × 512 numbers (NT-v2-50M) or 1,001 × 1,024
(NT-v2-500M). The head turns them into 6,000 × 3 scores. Softmax makes 6,000 × 3 probabilities:
none, acceptor, donor. Training compares them with the 6,000 labels.
_File: `results/v2_500m_lora6000/runs.json` (`shapes`); `docs/INPUT_OUTPUT.md`, section 4b;
`docs/REPORT.md`, figure 2._

**16. The DNA model reads tokens of 6 letters. How do you get an answer for every letter?**
The head gives 18 numbers for each token: 6 letters × 3 classes. Token t gives the scores of
letters 6t to 6t+5. So 1,000 tokens give 6,000 × 3 scores.
_File: `scripts/21_per_position.py` (`UNetHead.forward`)._

**17. What is the DNA model, and what was it trained on?**
Nucleotide Transformer v2, a transformer trained to fill in hidden tokens of DNA, with no
labels. Its pre-training data is 850 genomes, and the published list includes the human genome
GRCh38. So it has very likely read the letters of our test chromosomes, but never their
splice-site labels.
_File: `docs/REPORT.md`, section 12 (limit 9) and references 4 and 5._

**18. Genes are longer than 6,000 letters. How is a whole gene scored?**
The gene, with 1,000 letters added on each side, is read in 6,000-letter windows that start
every 3,000 letters. So each letter is read twice, and it is taken from the window where it is
nearest the middle. Only the letters of the transcript are scored.
_File: `scripts/21_per_position.py` (`scan_gene`); `docs/DATASET.md`, table 2._

## E. Head, LoRA and full fine-tuning

**19. ★ What is the difference between the head, LoRA and full fine-tuning?**
The head is our small network on top. It always trains. The DNA model under it can be frozen
(nothing in it changes), trained with LoRA (its own weights stay fixed and small added matrices
learn), or fully fine-tuned (every weight changes). The U-Net is a head. LoRA and full
fine-tuning are two ways to train the DNA model.
_File: `docs/REPORT.md`, section 5._

**20. How many weights train in each option?**
On NT-v2-50M: the MLP head has 135,954; the U-Net head 1,367,058; with LoRA 1,081,344 more
(about 2% of the DNA model); with full fine-tuning 55,904,972 more. On NT-v2-500M, LoRA trains
5,226,496 weights, about 1% of its 498,345,436.
_File: `results/<run>/runs.json` (`head_parameters`, `backbone_trained_weights`)._

**21. What does LoRA do, exactly?**
A layer computes y = W x. LoRA adds (alpha ÷ rank) · B A x to it. W stays frozen. A starts
random and B starts at zero, so at the start the model is unchanged. We use rank 8 and alpha 16
on every Linear layer of the encoder: 72 layers in the 50M, 174 in the 500M.
_File: `scripts/21_per_position.py` (`add_lora`); `results/v2_500m_lora6000/runs.json`
(`backbone`)._

**22. Why LoRA and not full fine-tuning? (hard)**
On the 500M, with 3 seeds each, LoRA is ahead by +0.0072 / +0.0087, and ahead in every seed. It
trains 1% of the weights, needs less memory (19.9 GB against 25.4 GB), and its seeds differ less
(SD 0.0007 / 0.0011 against 0.0026 / 0.0023). The weak point: each method got one learning rate
(0.0002 and 0.00002), with no search. On the 50M the two are within seed noise.
_File: `results/v3_seeds/report.md`; `docs/EXPERIMENTS.md`, "V2" and "V3"._

**23. Why two stages: first frozen, then fine-tuning?**
Stage 1 trains only the head, on the frozen DNA model. Stage 2 starts from that trained head and
lets the DNA model learn too. A new head starts with random errors. Starting stage 2 from a
trained head keeps those errors from being pushed into the DNA model.
_File: `docs/EXPERIMENTS.md`, "E3"; `configs/v2_500m_lora6000.yaml` (`init_head`)._

## F. The U-Net

**24. ★ What is the U-Net head, and why does it help?**
The MLP scores each token alone. The U-Net slides small filters over the 1,000 tokens, halves
them twice and builds them up again. Each letter's score then uses about 42 tokens (250 letters)
on each side, so the head can compare a site with a look-alike next to it. On the same frozen
DNA model the score goes from 0.694 / 0.631 to 0.861 / 0.863.
_File: `results/e2_unet6000_genes/genes.json`; `scripts/21_per_position.py` (`UNetHead`)._

**25. How do you know the gain is from the neighbours and not from more weights? (hard)**
A control run: an MLP with as many weights as the U-Net (1,367,343 against 1,367,058), still one
token at a time. It is no better than the small MLP (−0.0079 / −0.0034). The U-Net beats it by
+0.1746 / +0.2351.
_File: `results/compare/e2_mlp_big_vs_e1_ctx6000.json`, `e2_unet6000_vs_e2_mlp_big.json`._

**26. The DNA model already sees the whole window. Why must the head see neighbours too?**
The DNA model's vectors were learned for filling in hidden letters, not for splice sites. While
it is frozen they cannot adapt. A head that reads one token's vector cannot compare two
candidates that lie close together; the U-Net can. Our limit here: we tried an MLP, a big MLP, a
U-Net and a U-Net with a letter part, and no other kind of head.
_File: `docs/EXPERIMENTS.md`, "E2"; `results/IMPROVEMENTS.md` (I5)._

## G. The results and the controls

**27. ★ What are the main results?**
Top-k on the 3,546 test genes. Start (600 letters, MLP head, NT-v2-50M frozen): 0.526 / 0.426.
With 6,000 letters: 0.694 / 0.631. With the U-Net head: 0.861 / 0.863. With LoRA: 0.921 / 0.922.
With NT-v2-500M and LoRA: **0.962 / 0.964** (mean of 3 seeds). SpliceAI on the same genes:
0.928 / 0.930.
_File: `docs/REPORT.md`, section 6; `results/v3_seeds/seeds.json`._

**28. How do you know each step is the cause of its gain? (hard)**
Each step changes one thing and has a control. Context: the same windows cut into 600-letter
pieces. Head: an MLP of the same size. LoRA: it starts from the trained head, so only the DNA
model's part is new. Larger model: both models frozen with the same head, +0.0815 / +0.0777.
Steps 1 to 3 are one run each.
_File: `results/compare/README.md`; `docs/REPORT.md`, section 6._

**29. Is a bigger DNA model always better?**
No. NT-v2-500M beats NT-v2-50M, frozen and with LoRA. But NT 2.5B, a model of the older
generation, is below NT-v2-500M: −0.0064 / −0.0089 frozen and −0.0126 / −0.0157 with LoRA. Its
LoRA run had only 6 epochs, so that last comparison is not equal.
_File: `results/compare/e4_2b5_unet5994_vs_e4_500m_unet6000.json`,
`e4_2b5_lora5994_vs_v2_500m_lora6000.json`._

**30. How much do results change from run to run? Which results are one run only?**
The three seeds of the final model give 0.9611 to 0.9625 for donors and 0.9628 to 0.9648 for
acceptors (SD 0.0007 / 0.0011). Two runs of one recipe can differ by up to about 0.005, so a
smaller difference between two single runs is not reliable. One run only: every 50M run, both
2.5B runs, and I3 to I6.
_File: `results/v3_seeds/report.md`; `docs/REPORT.md`, section 12._

**31. What did the improvement round show, and how did you avoid fooling yourselves? (hard)**
The rule was in git before the results (commit `9751314`, then the first results in `e848fd7`).
A change helps only with a paired gain of at least 0.005 and both intervals above 0, on chr2,
not on the test genes. Helped: the ensemble of 3 seeds, token shifts, the new training recipe
(I4). No change: 12,282-letter windows, the letter-level head, focal loss, class weights. I4 is
one seed so far.
_File: `results/IMPROVEMENTS.md`; `docs/EXPERIMENTS.md`, "Improvements"._

**32. Would more training data help? (hard)**
The final recipe on 25%, 50% and 100% of the train genes scores 0.959 / 0.958, 0.966 / 0.966 and
0.971 / 0.971 on chr2. The step from 50% to 100% is +0.0053 / +0.0058. By the rule written
before the runs, more data still helps, but only just, and each doubling gives less. Each point
is one seed; seeds 1 and 2 were submitted on 1 Jan 2027.
_File: `docs/REPORT.md`, section 11; `results/compare/i4_500m_lora6000_vs_lc50_500m_lora6000_val.json`._

## H. The comparison with SpliceAI

**33. ★ How do you compare with SpliceAI, and is the comparison fair? (hard)**
We ran the five published SpliceAI models on our 3,546 test genes and scored them with our
code: 0.928 / 0.930 against our 0.962 / 0.964 (+0.033 / +0.035, paired). It is not fully fair.
SpliceAI trained on chr20 and chr21, so the fair row is chr1 + chr3; the gap is the same there.
It learned other labels (GENCODE canonical transcripts, GRCh37). Our models were chosen on
these genes. When a site of any transcript counts, the gap is +0.020 / +0.016.
_File: `results/v1_spliceai_genes/report.md`; `results/v3_seeds/report.md`;
`results/VERIFICATION.md`._

**34. Where is SpliceAI better than your model?**
It leaves fewer true sites near zero. True sites with a probability below 0.01: 93 donors and
107 acceptors for SpliceAI, 475 and 524 for our model. In all, our model makes fewer wrong picks:
1,355 / 1,344 against 2,585 / 2,547.
_File: `results/v1_spliceai_genes/genes.json`; `results/v2_500m_lora6000_genes/genes.json`
(`mistakes`)._

## I. The limits

**35. ★ Did you choose your model on the test set? (hard)**
In the first rounds, yes. The best of the 12 ladder runs was kept by its test score, and LoRA
against full fine-tuning was also judged on the test genes. So 0.962 / 0.964 is a little
optimistic. The four steps (about 0.17, 0.17, 0.06 and 0.04) are far larger than such an effect.
Since 11 Dec 2026 every choice is made on chr2, and the test genes are kept for the final pick.
_File: `results/VERIFICATION.md` (caution 1); `docs/EXPERIMENTS.md`, "Improvements"._

**36. Could the model have seen the test genes? (hard)**
Three answers. The split is by chromosome, so no test gene is in training. Near-copies: 12 of
3,546 test genes, and without them the score is the same, 0.9617 / 0.9641. Pre-training: NT-v2
read whole genomes without labels, very likely with the letters of our test chromosomes. It
never saw their labels, but we cannot rule out that this helps.
_File: `results/v4_leak_lora/report.md`; `docs/REPORT.md`, section 12._

**37. What do the training curves show? Why validation and not test?**
In the frozen stage, train and validation loss fall together. In the LoRA stage the train loss
keeps falling while the validation loss stops and rises at the end: the start of overfitting. We
keep the epoch with the lowest validation loss. The test genes are read once, after training.
Looking at them after every epoch would make them part of choosing when to stop.
_File: `results/figures/curves/README.md`; `docs/REPORT.md`, section 9._

**38. What are the main limits of the work?**
One benchmark: human MANE genes, four test chromosomes. Our own scoring, in which the model is
told k. A site of another transcript counts as wrong, and that is about half of the wrong picks
that remain. Outside the 500M models every result is one seed. The improved recipe (I4) has no
score on the test genes yet.
_File: `docs/REPORT.md`, section 12; `docs/REPORT_CLAIMS.md`._

## J. Next steps

**39. What would you do next?**
A: give our per-letter probabilities to a probabilistic model of the whole gene, for example a
hidden Markov model with exon and intron states. It returns one chain of exons and introns and
decides the number of sites itself. B: a new task with the same code, such as another species
or another label along the DNA.
_File: `docs/REPORT.md`, section 13._

**40. What is still open, and in what order would you close it?**
First the seeds 1 and 2 of the learning curve, which are running. Then the final run of the
improved recipe with 3 seeds and one scoring on the test genes. Then the fixes of the code
review, after they are approved. Only after that a bigger training set or the gene-level model.
_File: `docs/REPORT.md`, "Missing"; `docs/EXPERIMENTS.md`, "Learning-curve test: seeds 1 and 2";
`docs/REVIEW_2027-01.md`._
