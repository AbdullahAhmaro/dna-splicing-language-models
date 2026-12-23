#!/bin/bash
# The exact size of the per-position data, counted from the data files and the genome
# (scripts/31_dataset_sizes.py; docs/DATASET.md). No model, no GPU work: it reads train.parquet
# and val.parquet, cuts the test chromosomes the way the dataset was cut (nothing is saved) and
# counts the genes step 22 scores. About one minute.
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/dataset_sizes.sbatch
#     hpc/submit.sh -p rtx3070 hpc/dataset_sizes.sbatch      if the rtx1080 nodes are full
# Results: ~/dna-splicing/results/dataset_sizes/{sizes.json,report.md}
# Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=data-sizes
#SBATCH --partition=rtx1080
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date '+%Y-%m-%d %H:%M'), arguments: $*"
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/31_dataset_sizes.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
