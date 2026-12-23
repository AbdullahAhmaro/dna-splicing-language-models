#!/bin/bash
# The gate between stage 1 and stage 2 of a two-stage experiment: did a stage-1 run collapse?
# (scripts/check_collapse.py, the rule of 11 Dec 2026 in docs/EXPERIMENTS.md). No model, no GPU
# work, a second. It ends with an error if a run collapsed, is missing or is a smoke run, so
# jobs that wait for it with --dependency=afterok do not start.
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh --dependency=afterok:<stage-1 jobs> --kill-on-invalid-dep=yes \
#         hpc/stage1_gate.sbatch lc25_500m_unet6000 lc50_500m_unet6000
# Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=s1-gate
#SBATCH --partition=rtx3070
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date '+%Y-%m-%d %H:%M'), runs: $*"
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/check_collapse.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
