# Final project: predicting splice sites with a DNA language model

JCE Software Engineering final project (תשפ"ו). We take a pre-trained DNA language model,
**freeze it**, and train only a small MLP head on its feature vectors to say whether a
position in human DNA is a splice **donor** (exon→intron), an **acceptor** (intron→exon),
or neither.

- **Students:** Abdullah Ahmaro and Tala Harbawi.
- **Advisor:** Dr. Yehuda Hassin. Weekly meeting: Mondays 11:30.
  GPU-cluster access goes through Effi.
- **Logbook:** [LOGBOOK.md](LOGBOOK.md) has one entry per advisor meeting, newest first:
  what we presented, what the advisor said, and the tasks for the next week.

## Current state (phase 1 done, last full run 2026-11-22)

Numbers are from `02_dna-splicing-pipeline/results/`.

- **Window benchmark** (InstaDeepAI `splice_sites_all`, 8,000 train / 2,000 test windows,
  test windows only from chr20/21): NT-v2-50M with a centre + previous-token head reaches
  **0.941** accuracy, against **0.888** for a strand-aware GT/AG motif rule. DNABERT-2-117M
  reaches 0.827. Averaging the whole window instead gives only 0.535 / 0.549.
- **Whole genes** (15 genes on chr20/21, 127 donors + 127 acceptors): NT-v2 *ranks*
  sites well (donor AUROC **0.994**) but *picks* them badly (donor top-k **0.39**,
  acceptor 0.19).
- **Hard negatives** (exon/intron interiors and GT/AG decoys from training chromosomes):
  acceptor top-k rose by +0.06 [+0.01, +0.10] on the 12 scan genes that were picked by a fixed,
  seeded rule (18/106 → 24/106), and exonic false positives fell by a quarter to a third.
  On all 15 genes the gain is +0.08 [+0.03, +0.13] (24/127 → 34/127), but that figure includes
  the three genes picked by hand in the first scan round (MMP9, SOD1, PCNA: 6/21 → 10/21), whose
  scans led to the idea. So the 12-gene figure is the one to quote
  (`02_dna-splicing-pipeline/docs/REVIEW_2027-01.md`, P1).
- NT 2.5B on the genome dataset (120k train): macro-F1 0.979 vs 0.956 for NT-v2 50M,
  +0.022 [+0.019, +0.026] (genes resampled). Beats NT-v2 50M trained on all 529k windows (0.966).
- **~80/20 split by chromosome** (run on the college GPU cluster, 2026-11-30): test = chr1, chr3,
  chr20, chr21 (108,458 windows, 19.8%), validation = chr2 (42,670), train = the other 19
  chromosomes (396,711). Frozen NT-v2-50M + MLP head: test macro-F1 **0.9655 ± 0.0001** (3 seeds),
  with loss curves and confusion matrix in `results/split_80_20/`.
- **Per-position model** (a probability for every letter, scored with top-k on all 3,546 MANE
  genes of the test chromosomes; college cluster, 4–9 Dec 2026): the ladder E0 → E4 lifts top-k
  from 0.51 / 0.42 to 0.953 / 0.956 (donors / acceptors) with NT-v2-500M fine-tuned,
  6,000-letter windows and a U-Net head; with LoRA instead (mean of 3 seeds) **0.962 / 0.964**,
  ahead of the published SpliceAI (0.928 / 0.930) on the same genes. Checks (SpliceAI, seeds,
  leaks, other transcripts): `results/VERIFICATION.md`. Summary: `results/MONDAY.md`; every run:
  `docs/EXPERIMENTS.md`; each run's settings: `configs/<run>.yaml`.
- **Project report** (1 Jan 2027): `02_dna-splicing-pipeline/docs/REPORT.md` and `REPORT.pdf`:
  the problem, the data, the metric, the model, the four jumps, SpliceAI, the training curves,
  the improvement round, the limits and what is still missing. Every number names its results
  file. `docs/REPORT_CLAIMS.md` lists the claims a reviewer could attack.
- **Learning-curve test** (runs of 24 Dec, read on 1 Jan 2027): the final recipe trained on 25%,
  50% and 100% of the train genes scores 0.959 / 0.958, 0.966 / 0.966 and 0.971 / 0.971 on the
  chr2 genes. By the rule committed before the runs, more data still helps (50% → 100%:
  +0.0053 / +0.0058, just over the 0.005 bar); seeds 1 and 2 were submitted on 1 Jan 2027. Section 11 of
  the report; `docs/EXPERIMENTS.md`, "Learning-curve test: results".
- **Open (late Nov):** which phase-2 direction to take (fine-tuning, longer context, per-position
  labels; see `03_meetings/2026-11-23/00_results_summary.pdf`). Also open: the proposal due
  date.

## Folders

| Folder | What is in it |
|---|---|
| `01_proposal/` | The current Hebrew proposal `.docx` (saved 17 Nov) and the department's blank template |
| `02_dna-splicing-pipeline/` | The live work: `scripts/` (numbered steps 01–24 plus `run_all.sh`), `configs/` (one YAML per run of the per-position ladder: DNA model, data, window, head, fine-tuning, training settings), `docs/` (plain-words notes: what goes in and out of each step, plans, `DEBUG_WALKTHROUGH.md` for debugging one example on the laptop), `hpc/` (jobs for the college GPU cluster), `kaggle/` (notebooks run on a Kaggle GPU: the two fine-tuning ones and `compare_models.ipynb`, which compares frozen models of different sizes), `results/` (reports, figures, JSON, logs), and `requirements-frozen.txt` (exact package versions). On the laptop it also holds `data/` (dataset and embedding caches, about 2 GB) and `dna-venv/`; these are not in the repo. |
| `03_meetings/` | Material shown at advisor meetings, one dated folder per meeting. `2026-11-23/` has copies of what was shown on Mon 23 Nov, in showing order; start with its `INDEX.md`. |

## How to reproduce

Build one virtual environment, `dna-venv`, then run one command:

```bash
cd 02_dna-splicing-pipeline
bash scripts/setup_local_env.sh   # builds dna-venv/ (needed once after cloning): CPU torch + transformers 4.49.0
bash scripts/run_all.sh           # the one command: reruns every step; log in results/run.log
```

- **Per-position runs** (the ladder of `docs/EXPERIMENTS.md`) run on the college cluster, one
  config file per run: `hpc/submit.sh hpc/pp_experiment.sbatch configs/e3_lora6000.yaml`
  (add `--smoke` for a quick test). A new DNA model or run is a new YAML in `configs/`, no code
  change. `python scripts/check_configs.py` checks that every config gives its run's settings.
- **Debug one example on the laptop:** `docs/DEBUG_WALKTHROUGH.md` (F5 in VS Code).
- **Environment:** `02_dna-splicing-pipeline/dna-venv/` (Python 3.14.4, torch 2.15.0+cpu,
  transformers 4.49.0). It runs on a CPU and needs no GPU. `run_all.sh` activates the venv
  itself, so you don't have to source anything first. The venv is not in the repo;
  `setup_local_env.sh` builds it, and `requirements-frozen.txt` lists the exact versions
  of the working one. On the Windows laptop (ARM) the venv has the cluster's versions instead:
  Python 3.11 (x64), torch 2.14.1+cpu, `hpc/requirements-hpc.txt`; how to build it is at the
  end of `docs/DEBUG_WALKTHROUGH.md`.
- **After cloning:** `data/` is not in the repo, so the first run starts from an empty
  cache: it downloads the dataset, the two models and the Ensembl gene records, and
  recomputes every embedding (see **Time**). A run from a fresh clone has not been tried
  yet; every run so far was on the laptop that already had the caches.
- **Fine-tuned track:** `run_all.sh` covers the frozen-model pipeline only. The fine-tuned
  NT-v2 scan is made on a Kaggle GPU by `kaggle/finetune_scan_genes.ipynb` and brought in
  with `python scripts/14_import_finetuned_tracks.py <finetuned_scan_tracks.zip>` after
  `run_all.sh` has finished. Its files live under `data/scan/`, so they are not in the
  repo either; `results/finetuned_scan_manifest.json` records the run.
- **Time:** about 10 minutes on the laptop CPU (9m 35s on 2026-11-22, 8m 39s on 2026-11-20),
  with the cached embeddings in `data/emb/` and `data/scan/`.
  From an empty cache, the embedding passes alone took about an hour (8m 49s + 25m 35s
  + 7m 19s + 19m 45s, per `results/phase1_summary.md`). The NT-v2 window scan adds about
  2 h the first time (comment in `run_all.sh`). The dataset and the Ensembl gene records
  are downloaded once, the first time, and read from `data/` after that.
- **Defaults:** 8,000 train / 2,000 test windows. Use
  `MAX_TRAIN=-1 MAX_TEST=-1 bash scripts/run_all.sh` for the full dataset.
- **Outputs:** the reports (`phase1_summary.md`, `position_scan_summary.md`,
  `motif_analysis.md`, `dataset_format.md`) and figures are regenerated in place.
  `results/run_steps.tsv` has the time of each step.

## What is not in this repo

`.gitignore` keeps these on the laptop only:

- `02_dna-splicing-pipeline/dna-venv/` (1.8 GB) and `02_dna-splicing-pipeline/data/`
  (2.3 GB: dataset, embedding caches, gene scans, trained heads). Both are rebuilt by the
  two commands above.
- Model weights and saved tensors (`.pt`, `.bin`, `.safetensors`, `.ckpt`), including the
  small embedding files `results/dnabert1_embeddings.pt` and `results/nt50_embeddings.pt`.
- Meeting recordings, transcripts and email drafts (`meetings/` folders, `*transcript*.md`,
  `email_to_*.md`). `LOGBOOK.md` is the record of the meetings.
- The proposal `.docx` files in `01_proposal/` (they carry personal details).
- Python caches (`__pycache__/`), and any single file over 5 MB.
