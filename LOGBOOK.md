# Logbook: advisor meetings

Final project of Abdullah Ahmaro and Tala Harbawi, advisor Dr. Yehuda Hassin (JCE).
One entry per meeting, newest first, at most three lines: what we presented, what the
advisor said, the tasks for next week. Add each new meeting at the top.

---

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

There have been seven meetings. Only meeting 5 (23 Nov 2026) has a dated recording. The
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
