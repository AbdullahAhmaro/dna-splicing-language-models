# Claims in the report that a reviewer could attack

_For `docs/REPORT.md` (1 Jan 2027). Files are inside `02_dna-splicing-pipeline/results/` unless
they start with `docs/` or `scripts/`. Rows 4, 8, 10 and 15 use files made for the report from
saved gene reports (`scripts/24_compare_runs.py`, `scripts/35_leak_rescore.py`); no model ran.
The letters of the worked example (section 3) are from a laptop run written down in
`docs/DEBUG_WALKTHROUGH.md`; no results file holds them._

| # | claim (section) | the attack | what backs it | state |
|---|---|---|---|---|
| 1 | The final model finds 96.2% / 96.4% (top, 6) | "You picked the model on the test genes." | `v3_seeds/seeds.json`; admitted in `VERIFICATION.md`, caution 1 | True for the first rounds. Since 11 Dec choices are made on chr2 |
| 2 | Top-k is a fair score (3) | "The model is told k." | PR-AUC on test windows, no k given: 0.9943 / 0.9917 (`v2_500m_lora6000/runs.json`) | A ranking score. It does not choose the number of sites |
| 3 | The ±2 rule does not inflate it (3) | "Two letters off is a miss." | One-site test windows: exact 98.76%, within 2 letters 98.85% (`v2_500m_lora6000/runs.json`) | Strong |
| 4 | Test genes are not copies of train genes (12) | "Near-copies on other chromosomes." | `v4_leak_lora/report.md`: without the 12 near-copies the final model stays at 0.9617 / 0.9641 | Strong for the rule used (80% identity over 80% of the gene) |
| 5 | The model never saw the labels of the test chromosomes (12) | "NT-v2 read those chromosomes in pre-training." | True: its genome list names human GRCh38. No labels were used (references 4 and 5) | Said in the limits. We cannot rule out that it helps |
| 6 | Steps 1 and 2: one change each (6) | "The data changed too. The U-Net is bigger." | `compare/e1_ctx6000_vs_e1_ctx600.json`; `compare/e2_mlp_big_vs_e1_ctx6000.json` | Strong controls, one seed |
| 7 | Step 3: the gain is from LoRA (6) | "The head also trained longer." | The frozen run had stopped getting better: 53 epochs, best at 33 (`e2_unet6000/runs.json`) | One seed |
| 8 | Step 4: the larger model gives +0.041 / +0.042 (6, 7) | "Other schedule, one 50M seed." | The step 4 file of appendix A; frozen control `compare/e4_500m_unet6000_vs_e2_unet6000.json` | The 500M had the shorter schedule |
| 9 | LoRA beats full fine-tuning on the 500M (5) | "Full fine-tuning's learning rate was not tuned." | `v3_seeds/report.md`: 3 seeds each, LoRA ahead in every seed | True: one learning rate each, no search |
| 10 | NT 2.5B is worse than NT-v2-500M (7) | "Older model, 6 epochs." | `compare/e4_2b5_unet5994_vs_e4_500m_unet6000.json`, `compare/e4_2b5_lora5994_vs_v2_500m_lora6000.json` | Frozen: fair. LoRA: not equal in epochs |
| 11 | We beat SpliceAI by +0.033 / +0.035 (8) | "Your labels, your scoring." | `v1_spliceai_genes/genes.json`, `v3_seeds/seeds.json`: chr1 + chr3 row, any-transcript row | Half of the gap is the labels. Its training chromosomes are not from the paper |
| 12 | Half of our wrong picks are sites of other transcripts (12) | "Then the labels are wrong." | `v2_500m_lora6000_genes/genes.json` | Strong. The MANE score stays the main one |
| 13 | Two runs of one recipe differ by up to 0.005 (5, 10) | "Three seeds, one model." | `v3_seeds/report.md` | Measured on the 500M only |
| 14 | The rules were set before the results (10, 11) | "Prove it." | Commits `9751314` (11 Dec) and `9c917e1` (23 Dec), each before its results | Git shows the order, not who looked |
| 15 | More train genes still help (11) | "One seed, and +0.0055 is just over a 0.005 bar." | `compare/i4_500m_lora6000_vs_lc50_500m_lora6000_val.json` | Yes by the rule. Seeds 1 and 2 are still to run |
| 16 | The new recipe (I4) helped (10) | "One seed, and chr2 also chose the epoch." | `compare/i4_500m_lora6000_vs_v2_500m_lora6000_val.json` | Weak until 3 seeds and a test score exist |
| 17 | The curves show the start of overfitting (9) | "The validation loss is noisy." | `v2_500m_lora6000/runs.json`; kept epochs 9, 5, 8 over the seeds | The kept epoch is partly luck. Train top-k only in the new runs |
