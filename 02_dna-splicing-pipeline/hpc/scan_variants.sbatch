#!/bin/bash
# Improvements I1/I2: scripts/29_scan_variants.py (ensembles and shifted-window scans, no training).
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/scan_variants.sbatch scan --run v2_500m_lora6000 --split val [--smoke]
#     hpc/submit.sh -p rtx3070 hpc/scan_variants.sbatch combine --split val --runs A B C --labels s0 s1 s2
# scan needs the L40S (one trained run per job, saves data/variants/); combine needs only CPU.
# Log: ~/dna-splicing/logs/job-<id>.out
#SBATCH --job-name=i12-variants
#SBATCH --partition=l40s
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
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/29_scan_variants.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
