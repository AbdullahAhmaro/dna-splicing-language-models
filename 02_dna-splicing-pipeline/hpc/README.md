# Running the pipeline on the college HPC cluster (SLURM)

The cluster is reached through the college VPN. Its address and our username are not in this repo:
they live in `hpc/config.local` (git-ignored; copy `config.local.example`) and in a `jce-hpc` entry
in `~/.ssh/config` on the laptop. The same file holds the email address for job emails.

## How the code gets there: git

The cluster's `~/dna-splicing/` is a **git clone of this repo** (the repo is public and the cluster
has internet, so it pulls from GitHub). Next to the code, outside git, are the cluster's own folders:

```
~/dna-splicing/                      git clone of the repo
├── 02_dna-splicing-pipeline/        the code; run jobs from here
│   └── data -> ../data              link, so the scripts find data/ where they expect it
├── data/      (not in git)          datasets and embedding caches (~1.3 GB)
├── results/   (not in git)          job results; the jobs write here (DNA_RESULTS_DIR)
└── logs/      (not in git)          SLURM logs, job-<id>.out
```

The jobs write results to `~/dna-splicing/results/`, not into the clone, so a run never changes a file
that git tracks and `git pull` always works. Never edit code on the cluster: change it on the laptop.

**Sync** (laptop, Git Bash, from `02_dna-splicing-pipeline/`):

```bash
git push                        # 1. code to GitHub
bash hpc/sync_to_hpc.sh         # 2. git pull on the cluster + copy config.local (-n = only list new commits)
```

**Results back** (laptop): `bash hpc/fetch_results.sh split_80_20` copies
`~/dna-splicing/results/split_80_20/` into `results/split_80_20/`; then commit it here.

**New data:** `data/` is not in git. Build it on the cluster (e.g. `scripts/16_genome_dataset.py`
in a job), or copy it with `scp -r <folder> jce-hpc:dna-splicing/data/...`.

**Set up from scratch** (once; already done on 2026-12-03):

```bash
ssh jce-hpc
git clone https://github.com/AbdullahAhmaro/dna-splicing-language-models.git ~/dna-splicing
cd ~/dna-splicing && mkdir -p data results logs && ln -s ../data 02_dna-splicing-pipeline/data
printf '/data/\n/results/\n/logs/\n/02_dna-splicing-pipeline/data\n' >> .git/info/exclude
bash 02_dna-splicing-pipeline/hpc/setup_env.sh     # the conda env "dna"
```

then run `bash hpc/sync_to_hpc.sh` on the laptop to copy `config.local`.

## The files

| file | what it does | where it runs |
|---|---|---|
| `sync_to_hpc.sh` | checks the laptop has nothing unpushed, runs `git pull` in `~/dna-splicing/`, copies `config.local` (`-n` = dry run) | laptop |
| `fetch_results.sh` | copies one folder of `~/dna-splicing/results/` back into the laptop's `results/` (`scp`; `-n` = list only) | laptop |
| `setup_env.sh` | builds the conda env `dna` (Python 3.11, torch 2.14.1 CUDA 12.6, `requirements-hpc.txt`) | cluster login node, once |
| `submit.sh` | `sbatch` plus an email when the job ends or fails (address: `HPC_MAIL` in `config.local`) | cluster |
| `gpu_test.sbatch` | 5-minute job: `nvidia-smi`, `torch.cuda.is_available()`, a GPU calculation, Hugging Face reachable? | GPU node |
| `genome_nt2500m.py` | `kaggle/genome_nt2500m.ipynb` as a plain script; `--smoke` or `--full` | GPU node |
| `genome_nt2500m.sbatch` | the SLURM job around it | GPU node |
| `split_head.sbatch` | `scripts/20_split_head.py`: frozen NT-v2-50M + MLP head on the ~80/20 chromosome split (`--smoke` for a quick test) | GPU node |
| `pp_experiment.sbatch` | one per-position experiment of `docs/EXPERIMENTS.md`: step 21 (train, score) then step 22 (all test genes); `configs/<run>.yaml [--smoke] [step 21 arguments]` (the run's config file), or the older `<run> <data> [--smoke] [step 21 arguments]`; L40S | GPU node |
| `gene_figure.sbatch` | one gene scored by several trained per-position runs, one figure (`scripts/23_gene_figure.py`): `--gene ZNF512B --runs DATA/RUN=LABEL ...`; L40S, minutes | GPU node |
| `inspect_shapes.sbatch` | every shape of a trained per-position model on one test window (`scripts/inspect_shapes.py --per-position`); L40S, minutes | GPU node |
| `debug_export.sbatch` | a few small test genes and the GPU's probabilities for them, for the laptop debug script (`scripts/debug_export.py` -> `data/debug/<run>/`; `docs/DEBUG_WALKTHROUGH.md`); L40S, a minute | GPU node |
| `fetch_debug_example.sh` | copies a run's `head.pt` and `data/debug/<run>/` to the laptop (git ignores both) | laptop |
| `dataset_sizes.sbatch` | the exact size of the data, counted from the data files and the genome (`scripts/31_dataset_sizes.py`, `docs/DATASET.md`): genes, windows, letters, sites; no model, about one minute | CPU of a GPU-partition node |
| `gene_shares.sbatch` | the gene shares of the learning-curve test, counted on the train data (`scripts/32_gene_shares.py`): genes and windows of 25% and 50% of the train genes; no model, about a minute | CPU of a GPU-partition node |
| `stage1_gate.sbatch` | the gate between stage 1 and stage 2: fails if a stage-1 run collapsed (`scripts/check_collapse.py`, rule of 11 Dec), so stage-2 jobs that wait for it with `--dependency=afterok` do not start | CPU of a GPU-partition node |

`genome_nt2500m.py` is built from the notebook's code cells; the few changes are marked `# HPC:`.
Results go to `~/dna-splicing/results/genome_nt2500m_smoke/` (SMOKE) or `.../genome_nt2500m/`,
logs to `~/dna-splicing/logs/job-<job id>.out`. `split_head.sbatch` writes to `~/dna-splicing/results/split_80_20[_smoke]/`.

## The five SLURM commands

Run these on the cluster (`ssh jce-hpc`, then `cd ~/dna-splicing/02_dna-splicing-pipeline`):

```bash
hpc/submit.sh hpc/gpu_test.sbatch          # submit a job and get an email when it ends or fails (add -p l40s for another partition)
squeue --me                                # my jobs: R = running, PD = waiting (reason in the last column)
scancel 12345                              # cancel job 12345
tail -f ~/dna-splicing/logs/job-12345.out  # follow a job's log (Ctrl+C stops watching, not the job)
sinfo -O "Partition:10,StateCompact:8,Gres:24,GresUsed:34,NodeList:24"   # GPUs per partition, and how many are in use
```

`hpc/submit.sh` passes everything on to `sbatch`; plain `sbatch` works too, just without the email.

**If a job stops at once with `failed to map segment from shared object`:** the login node limits
virtual memory to 2 GB (since 23 Dec 2026), and SLURM passes the limits of the submitting shell
into the job, where torch then cannot load. Inside a job it is a soft limit only, so every job
file here starts with `ulimit -Sv unlimited`. A new job file needs that line too.

Partitions: `rtx1080` (GTX 1080 Ti, 11 GB, one per node), `rtx2080` and `rtx3070` (8 GB), `l40s`
(one node with 8 L40S 48 GB, shared), `main` (all of them). In `sinfo`, `idle` = free, `mix` = partly used,
`drain`/`down` = out of service.
