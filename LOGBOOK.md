# Logbook: advisor meetings

Final project of Abdullah Ahmaro and Tala Harbawi, advisor Dr. Yehuda Hassin (JCE).
One entry per meeting, newest first, at most three lines: what we presented, what the
advisor said, the tasks for next week. Add each new meeting at the top.

From 8 Dec 2026 there is also one short entry for each working day, marked "Work". These come
from the git history and `02_dna-splicing-pipeline/docs/EXPERIMENTS.md`. Scores are top-k,
donors / acceptors; chr2 is the validation chromosome.

---

**1 Jan 2027** — Work. Wrote the project report asked for on 28 Dec (`docs/REPORT.md`, `REPORT.pdf`, `REPORT_CLAIMS.md`), a glossary, 40 exam questions and a read-only code review (`docs/REVIEW_2027-01.md`).
Fetched the learning-curve runs and read them by the rule of 23 Dec: chr2 top-k 0.959 / 0.958 with 25% of the train genes, 0.966 / 0.966 with 50%, 0.971 / 0.971 with all; the step from 50% to 100% is +0.0053 / +0.0058, just over the 0.005 bar. The leak check was repeated for the final model: without the 12 near-copy genes its score is the same.
Submitted seeds 1 and 2 of the three points (jobs 158998 to 159029); they were running when this was written.

**28 Dec 2026** — The advisor asked for a written project report: the problem, the data, the metric, the model, the training options, the jumps, SpliceAI, the curves, the improvement round, the learning curve, the limits and next steps.
No other notes of this day are in the repo.

**23 Dec 2026** — Work. I3 again (12,282-letter windows), I5 (letter-level head) and I6 (focal loss, class weights) judged on chr2 against I4: no change by the rule, so the model stays as it is.
Learning-curve test prepared before any run: 25% and 50% of the train genes, drawn as whole genes, with the rule for reading it; the gene shares counted on the cluster (job 134427).
Job files fixed for the login node's new memory limit; a collapse check added between the two stages; the runs submitted (jobs 138508 to 138514).

**22 Dec 2026** — Work, on the tasks of the 21 Dec meeting. Training curves of all 29 runs from the saved history; train top-k had never been logged, so the training step now scores a train sample after every epoch.
Dataset sizes counted from the data on the cluster (`docs/DATASET.md`, job 132037): 13,419 train genes in 153,657 windows of 6,000 letters; 99.8% of the letters are "none".
The editor's debug button now runs in the project's Python.

**21 Dec 2026** — Meeting. Tasks, as written in `docs/EXPERIMENTS.md`: training curves of every run, and the dataset sizes. The debug example did not start in the meeting, because the editor ran another Python (`docs/DEBUG_WALKTHROUGH.md`).
No other notes of this meeting are in the repo.

**13 Dec 2026** — Work. I4, the new training recipe (gradient clipping also in the frozen stage, warm-up and cosine learning rate, frozen stage up to 40 epochs; runs of 11 and 12 Dec), helped on chr2: +0.0075 / +0.0059. It became the default.
The first I3 run says nothing about long windows: its frozen stage broke down.

**11 Dec 2026** — Work. Improvements round started on the final model, without changing the DNA model. The rule was committed before any result: choose on the validation genes (chr2) only; a gain counts from 0.005.
I1 and I2, no training: the ensemble of the 3 seeds and token shifts helped, window offsets did not. Configs for I3 to I6.

**9 Dec 2026** — Work. Verification finished with three seeds for each recipe on NT-v2-500M. Final model: LoRA, 0.962 / 0.964 (mean of 3 seeds), ahead of full fine-tuning (0.955 / 0.955) in every seed.
`results/VERIFICATION.md` and `results/MONDAY.md` final.

**8 Dec 2026** — Work. First results of the checks V2 and V3: LoRA on NT-v2-500M (0.9625 / 0.9628) beats full fine-tuning (0.9531 / 0.9563), and two runs of one recipe differ by up to about 0.005.
Configs for LoRA with seeds 1 and 2.


**7 Dec 2026** — Presented the per-position ladder E0→E4: top-k 0.51 / 0.42 → 0.953 / 0.956 (donors / acceptors) on 3,546 test genes.
Advisor: the results are very good (he may show them to others once he has checked them); he prefers LoRA, since it matches full fine-tuning; stay with this model for now.
Tasks: debug ONE example end to end in the debugger with him (the data, the output probabilities, top-k, every variable); refactor so the model is chosen in a config file.

**30 Nov 2026** — Presented the bigger dataset (8k → 120k → 529k windows), the MLP-size results and NT 2.5B.
Advisor: use an ~80/20 split; know exactly the input and output (X, Y, shapes); show loss curves; explain fine-tuning precisely; one model (NT-v2 50M) for experiments; move to the harder task, a probability for every letter (where the cut is), scored with top-k.
Tasks: 80/20 split, INPUT_OUTPUT doc, loss curves, per-position plan, run on the college cluster.

**23 Nov 2026** — Presented a frozen NT-v2-50M with a small MLP classifier for 3-class splice-site prediction (donor / acceptor / none): 94% accuracy reading the centre tokens vs 54% averaging the whole window; DNABERT-2 reached 83%; a first fine-tuning test reached 96.7%.
Advisor: report F1 and a confusion matrix for every result, keep the stronger model, and understand the code ourselves; ~8k examples is far too few, especially for fine-tuning.
Tasks: find or build a splicing dataset of 70k–100k+ examples; try other MLP sizes and depths; run on the college GPU server once access is granted; open the repo and logbook.

**16 Nov 2026** — Showed four DNA language models (NT-v2 50M and 100M, DNABERT-1, DNABERT-2) running locally on CPU, with their embedding outputs and how each tokenises the same sequence.
Advisor defined the task: splice-site prediction — given a DNA sequence, find where the cuts are — as a classifier on top of a frozen DNA model.
Tasks: find a splicing dataset, build and train the classifier on top of the model, and write the project proposal.

**9 Nov 2026 (date approximate)** — Reported that our Google Colab GPU credits ran out within about 15 minutes.
Advisor: the project is confirmed as DNA. Take a small DNA language model that runs on our own PC (about 1B parameters or less, e.g. DNABERT-2) and train a classifier on top of it for splicing: given a DNA sequence, say where it is cut.
Tasks: find a small DNA language model and run it locally, without Colab or a GPU; email Effi from our college addresses for GPU-cluster access; then add the splicing task on top of the chosen model.

**2 Nov 2026 (date approximate)** — Second meeting.
Tasks: email our names and addresses for GPU-cluster access.

**Late Oct 2026 (date approximate)** — First meeting, nothing to present yet.
Advisor: explained Transformers and language models, DNA as a four-letter language, and the design we still use: take a pre-trained model, freeze it, and train only a small network on its feature vectors. Weekly meeting set for Mondays at 11:30.
Tasks: spend the first two weeks learning the basics of DNA and DNA language models, with self-tests; the proposal is due on the 18th.

---

## Notes on the dates

The first seven meetings run to 7 Dec 2026. Only meeting 5 (23 Nov 2026) has a dated recording. The
entry for meeting 4 (16 Nov 2026) was written by us from memory; the folders hold no notes
or recording of that meeting. The three earlier entries were reconstructed from the meeting transcripts (kept on the laptop, not in this
repo), and no file states their dates, so they are marked approximate. What the files do
show:

- **Meeting 3 (about 9 Nov):** the material for it was prepared for Monday 9 Nov and saved
  on 15 Nov, and the transcript reports that material.
- **Meeting 2 (about 2 Nov):** its transcript was saved on 8 Nov, and it ended with
  "next week, Monday at 11:30".
- **Meeting 1 (late Oct):** the DNA cheat sheet written for its study task is dated 29 Oct,
  so the meeting was on or before that day.
- **21 Dec and 28 Dec 2026:** no notes or recording of these days are in the repo. Their
  entries hold only what other files say: the tasks of 21 Dec in
  `02_dna-splicing-pipeline/docs/EXPERIMENTS.md` and `docs/DEBUG_WALKTHROUGH.md`, and the
  request of 28 Dec in `docs/REPORT.md`.
- **The "Work" entries** (8 Dec 2026 to 1 Jan 2027) are dated by the commits of that day. Days
  without a commit have no entry; the cluster also ran jobs on 12 and 24 Dec.
