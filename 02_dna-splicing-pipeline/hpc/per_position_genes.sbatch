#!/bin/bash
# Score the trained per-position model (step 21's kept head, NOT retrained) on every MANE gene of
# the test chromosomes: scripts/22_per_position_genes.py. From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh -p l40s hpc/per_position_genes.sbatch --smoke     10 chr21 genes, a few minutes
#     hpc/submit.sh -p l40s hpc/per_position_genes.sbatch             all test genes
# (-p l40s if one is free, else leave it out: rtx1080. hpc/submit.sh = sbatch + an email.)
# Results: ~/dna-splicing/results/per_position_genes[_smoke]/   Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=pp-genes
#SBATCH --partition=rtx1080
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
python -u scripts/22_per_position_genes.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
