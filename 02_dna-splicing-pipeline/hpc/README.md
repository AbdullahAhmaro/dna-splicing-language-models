# Running the pipeline on the college HPC cluster (SLURM)

The cluster is reached through the college VPN. Its address and our username are not in this repo:
they live in `hpc/config.local` (git-ignored; copy `config.local.example`) and in a `jce-hpc` entry
in `~/.ssh/config` on the laptop. The same file holds the email address for job emails. On the
cluster everything sits in `~/dna-splicing/`.

| file | what it does | where it runs |
|---|---|---|
| `sync_to_hpc.sh` | copies `scripts/`, `kaggle/`, `hpc/` (with `config.local`), the genome Kaggle package and the ~80/20 split `data/genome/splice_sites_genome_80_20/` to `~/dna-splicing/` (`-n` = dry run) | laptop |
| `fetch_results.sh` | copies one folder of `~/dna-splicing/results/` back into the laptop's `results/` | laptop |
| `setup_env.sh` | builds the conda env `dna` (Python 3.11, torch 2.14.1 CUDA 12.6, `requirements-hpc.txt`) | cluster login node, once |
| `submit.sh` | `sbatch` plus an email when the job ends or fails (address: `HPC_MAIL` in `config.local`) | cluster |
| `gpu_test.sbatch` | 5-minute job: `nvidia-smi`, `torch.cuda.is_available()`, a GPU calculation, Hugging Face reachable? | GPU node |
| `genome_nt2500m.py` | `kaggle/genome_nt2500m.ipynb` as a plain script; `--smoke` or `--full` | GPU node |
| `genome_nt2500m.sbatch` | the SLURM job around it | GPU node |
| `split_head.sbatch` | `scripts/20_split_head.py`: frozen NT-v2-50M + MLP head on the ~80/20 chromosome split (`--smoke` for a quick test) | GPU node |

`genome_nt2500m.py` is built from the notebook's code cells; the few changes are marked `# HPC:`.
Results go to `~/dna-splicing/results/genome_nt2500m_smoke/` (SMOKE) or `.../genome_nt2500m/`,
logs to `~/dna-splicing/logs/job-<job id>.out`.

## The five SLURM commands

Run these on the cluster (`ssh jce-hpc`, then `cd ~/dna-splicing`):

```bash
hpc/submit.sh hpc/gpu_test.sbatch          # submit a job and get an email when it ends or fails (add -p l40s for another partition)
squeue --me                                # my jobs: R = running, PD = waiting (reason in the last column)
scancel 12345                              # cancel job 12345
tail -f logs/job-12345.out                 # follow a job's log (Ctrl+C stops watching, not the job)
sinfo -O "Partition:10,StateCompact:8,Gres:24,GresUsed:34,NodeList:24"   # GPUs per partition, and how many are in use
```

`hpc/submit.sh` passes everything on to `sbatch`; plain `sbatch` works too, just without the email.

Partitions: `rtx1080` (GTX 1080 Ti, 11 GB, one per node), `rtx2080` and `rtx3070` (8 GB), `l40s`
(one node with 8 L40S 48 GB, shared), `main` (all of them). In `sinfo`, `idle` = free, `mix` = partly used,
`drain`/`down` = out of service.
