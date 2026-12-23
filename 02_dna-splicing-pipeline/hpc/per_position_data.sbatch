#!/bin/bash
# Builds the per-position ("where" model) windows on the cluster: scripts/16_genome_dataset.py
# --per-position, same ~80/20 chromosome split as split_80_20. No GPU needed. The first run also
# downloads the genome FASTA, MANE and GENCODE (~1 GB) into ~/dna-splicing/data/genome/source/.
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/per_position_data.sbatch
#     hpc/submit.sh hpc/per_position_data.sbatch --rebuild      rebuild the windows
# Data: ~/dna-splicing/data/genome/per_position_80_20/
# Report: ~/dna-splicing/results/genome_dataset_per_position_80_20.{md,json}
# Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=pp-data
#SBATCH --partition=rtx1080
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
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
python -u scripts/16_genome_dataset.py --per-position --name per_position_80_20 \
    --test-chroms chr1,chr3,chr20,chr21 --val-chroms chr2 "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
